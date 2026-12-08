"""Pack an unlabeled audio request with the HF checkpoint tokenizer and mel resources."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys

import torch
from transformers import AutoTokenizer
from transformers.feature_extraction_utils import BatchFeature

from qwen_audio_jev.protocol import bundle_for, normalize_request
from .tokenization_jev import decision_token_id


AUDIO_MARKER = re.compile(r"<\|FUNAUDIO:([^|]+)\|>")


class JevProcessor:
    def __init__(self, tokenizer, mel_filters_path, max_length=2048, *, audio_downsample=8,
                 window_size=6000):
        self.tokenizer = tokenizer
        self.decision_token_id = decision_token_id(tokenizer)
        self.mel_filters_path = Path(mel_filters_path).resolve()
        self.max_length = max_length
        self.audio_downsample = audio_downsample
        self.window_size = window_size
        if not self.mel_filters_path.is_file():
            raise ValueError("HF Jev export is missing mel_filters.npz")
        self.frontend = None

    @classmethod
    def from_pretrained(cls, path, *, max_length=2048, local_files_only=True, **kwargs):
        root = Path(path).expanduser().resolve()
        config = json.loads((root / "config.json").read_bytes())
        audio = config.get("audio_config") or {}
        tiny = config.get("variant") in ("tiny", "qwen-audio-3.1-jev-tiny")
        downsample = 4 * audio.get("adaptor_downsample_rate", 4 if tiny else 2)
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=local_files_only, **kwargs)
        return cls(tokenizer, root / "mel_filters.npz", max_length, audio_downsample=downsample,
                   window_size=audio.get("window_size", 6000))

    def _prepare_frontend(self):
        if self.frontend is not None:
            return
        package = Path(__file__).resolve().parents[1]
        directory = package / "_vendor"
        if not (directory / "funasr").is_dir():
            # Direct source and editable installs use the original upstream layout.
            directory = package.parents[1] / "third_party" / "runtime" / "FunASR"
        if not (directory / "funasr").is_dir():
            raise RuntimeError("The SDK installation is missing its bundled FunASR frontend")
        installed = sys.modules.get("funasr")
        if installed is not None and not Path(installed.__file__).resolve().is_relative_to(directory):
            raise RuntimeError("A different FunASR implementation was already imported")
        sys.path.insert(0, str(directory))
        from funasr.frontends.whisper_frontend import WhisperFrontend
        self.frontend = WhisperFrontend(filters_path=str(self.mel_filters_path))

    def _audio_token_count(self, frames):
        rate = self.audio_downsample
        windows, tail = divmod(frames, self.window_size)
        return windows * ((self.window_size + rate - 1) // rate) + (tail + rate - 1) // rate

    def __call__(self, request, *, base_dir=None, return_tensors="pt"):
        if return_tensors != "pt":
            raise ValueError("JevProcessor returns PyTorch tensors")
        if isinstance(request, (str, Path)):
            path = Path(request).expanduser().resolve()
            request, base_dir = json.loads(path.read_bytes()), path.parent
        normalized = normalize_request(request, base_dir)
        if normalized.get("streaming"):
            raise ValueError("Use JevStreamingSession or streaming_inputs for a streaming request")
        system, user, _ = bundle_for(normalized)["example"]["messages"]
        self._prepare_frontend()
        from funasr.utils.load_utils import load_audio

        parts = AUDIO_MARKER.split(user["content"])
        references = user["audios"]

        def decode(key):
            audio = references[key]
            return load_audio(audio["path"], duration=audio["duration"])

        audio_keys = dict.fromkeys(key for marker in parts[1::2] for key in marker.split(","))
        with ThreadPoolExecutor(max_workers=2) as pool:
            waveforms = dict(zip(audio_keys, pool.map(decode, audio_keys), strict=True))

        encode = self.tokenizer.encode
        input_ids = encode(f"<|im_start|>system\n{system['content']}<|im_end|>\n")
        input_ids.extend(encode("<|im_start|>user\n"))
        speech, starts, counts = [], [], []
        with torch.no_grad():
            for index, part in enumerate(parts):
                if index % 2 == 0:
                    if part:
                        input_ids.extend(encode(part))
                    continue
                signals = [waveforms[key] for key in part.split(",")]
                waveform = signals[0] if len(signals) == 1 else torch.cat(signals)
                features, lengths = self.frontend(waveform[None, :], [waveform.numel()])
                features = features[0]
                if features.ndim != 2 or features.shape[0] != 128:
                    raise ValueError("The Whisper frontend must return [128 mel bins, frames]")
                if not torch.isfinite(features).all():
                    raise ValueError("Non-finite audio features")
                frames = int(lengths[0])
                count = self._audio_token_count(frames)
                starts.append(len(input_ids))
                counts.append(count)
                input_ids.extend([0] * count)
                speech.append(features.transpose(0, 1).contiguous())

        # The decoder stops at the User query, before User im_end or Assistant text.
        if len(input_ids) > self.max_length:
            audio_tokens = sum(counts)
            raise ValueError(
                f"Audio packing failed: request requires {len(input_ids)} tokens "
                f"({audio_tokens} audio, {len(input_ids) - audio_tokens} non-audio); "
                f"max_length is {self.max_length}. Shorten the audio or prompt."
            )
        if not input_ids or input_ids[-1] != self.decision_token_id or input_ids.count(self.decision_token_id) != 1:
            raise ValueError("Audio packing failed: expected exactly one decision token at the end")
        return BatchFeature({"input_ids": torch.tensor([input_ids], dtype=torch.long),
                             "speech": speech, "feature_beg": starts, "fake_token_len": counts,
                             "decision_position": len(input_ids) - 1})
