"""Qwen-Audio-3.1-Jev-Tiny streaming: independent 160 ms frontend/encoder chunks, causal decoder history."""
import torch
from transformers.feature_extraction_utils import BatchFeature

from qwen_audio_jev.protocol import (STREAMING_DECISION_TOKEN, bundle_for, normalize_request,
                                     _prompt_bundle, score_values_for, stream_step_for)
from .modeling_jev import JevForAudioDecision
from .tokenization_jev import decision_token_id

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 2560


def stream_prefix(processor, request=None, *, data=None):
    if processor.audio_downsample != 16:
        raise ValueError("Streaming supports the Qwen-Audio-3.1-Jev-Tiny 16-mel-frames-per-token configuration")
    data = bundle_for(request) if data is None else data
    system = data["example"]["messages"][0]["content"]
    text = ("<|im_start|>system\n" + system + "<|im_end|>\n"
            "<|im_start|>user\n<|audio_start|>")
    marker = decision_token_id(processor.tokenizer, STREAMING_DECISION_TOKEN)
    return processor.tokenizer(text, add_special_tokens=False)["input_ids"], marker


def chunk_features(processor, waveform):
    processor._prepare_frontend()
    frontend = processor.frontend
    if (frontend.hop_length, frontend.n_mels) != (160, 128):
        raise ValueError("Streaming requires the 16 kHz / 128 mel frontend")
    if waveform.ndim != 1 or waveform.numel() == 0 or waveform.numel() % CHUNK_SAMPLES:
        raise ValueError("Streaming audio must contain complete 2560-sample chunks")
    if not torch.isfinite(waveform).all():
        raise ValueError("Streaming audio contains non-finite samples")
    chunks = waveform.detach().to(device="cpu", dtype=torch.float32).reshape(-1, CHUNK_SAMPLES)
    with torch.no_grad():
        features, lengths = frontend.log_mel_spectrogram(
            chunks, torch.full((len(chunks),), CHUNK_SAMPLES, dtype=torch.int64))
    if features.shape != (len(chunks), 128, 16) or not bool((lengths == 16).all()):
        raise ValueError("Each streaming chunk must produce 16 mel frames")
    return list(features.transpose(1, 2).contiguous().unbind())


def packed_stream(prefix, marker, speech, max_length, *, all_positions=True):
    count = len(speech)
    if count == 0 or len(prefix) + 2 * count > max_length:
        raise ValueError("Streaming context exceeds sequence length or has no complete chunks")
    ids = prefix + [token for _ in speech for token in (0, marker)]
    starts = [len(prefix) + 2 * i for i in range(count)]
    result = dict(input_ids=torch.tensor([ids], dtype=torch.long), speech=speech,
                  feature_beg=starts, fake_token_len=[1] * count)
    if all_positions:
        result["decision_positions"] = [p + 1 for p in starts]
    else:
        result["decision_position"] = len(ids) - 1
    return BatchFeature(result)


def streaming_inputs(processor, request, *, pad_final_chunk=False):
    if type(pad_final_chunk) is not bool:
        raise ValueError("pad_final_chunk must be a boolean")
    request = normalize_request({**request, "streaming": True})
    prefix, marker = stream_prefix(processor, request)
    processor._prepare_frontend()
    from .._vendor.funasr.utils.load_utils import load_audio
    waveform = torch.as_tensor(load_audio(request["audio"][0], duration=-1)).squeeze()
    if waveform.ndim != 1 or waveform.numel() == 0 or not torch.isfinite(waveform).all():
        raise ValueError("Expected nonempty finite mono streaming audio")
    samples = waveform.numel()
    padding = (-samples) % CHUNK_SAMPLES
    if padding and not pad_final_chunk:
        raise ValueError("Streaming audio has a partial 160 ms chunk; enable pad_final_chunk explicitly")
    if len(prefix) + 2 * ((samples + padding) // CHUNK_SAMPLES) > processor.max_length:
        raise ValueError("Streaming context exceeds sequence length")
    waveform = torch.nn.functional.pad(waveform, (0, padding))
    speech = chunk_features(processor, waveform)
    return packed_stream(prefix, marker, speech, processor.max_length), samples


def probabilities_for(output, task, count, *, streaming=False):
    if task == "noul":
        values = output.noul_logits[0].float().sigmoid()
    else:
        logits = output.choice_logits if task == "choice" else output.score_logits
        values = logits[0, ..., :count].float().softmax(-1)
    return values.tolist() if streaming or task != "noul" else values.item()


def _packet_features(processor, complete):
    # Keep FFT scratch space bounded for a long packet. Each mel window is
    # still normalized independently, just as in the file streaming path.
    for batch in complete.split(16 * CHUNK_SAMPLES):
        yield from chunk_features(processor, batch)


class JevStreamingSession:
    """Resident Qwen-Audio-3.1-Jev-Tiny model accepting mono 16 kHz waveform chunks via push().

    The default recomputes the causal prefix. Set use_cache=True to carry
    decoder state across windows. Numerical outputs can differ between modes.
    """
    def __init__(self, model, processor, *, task, question, criteria=None,
                 question_id="q1", score_values=None, use_cache=False):
        if model.config.variant != "tiny" or model.training:
            raise ValueError("Streaming requires an eval-mode Qwen-Audio-3.1-Jev-Tiny checkpoint trained for streaming")
        if type(use_cache) is not bool:
            raise ValueError("use_cache must be a boolean")
        if use_cache and type(model) is not JevForAudioDecision:
            raise ValueError("Cached streaming requires a native Jev model with decoder-cache support")
        if criteria is None and task == "noul":
            criteria = [0, 1]
        self.request = dict(task=task, question_id=question_id)
        self.bundle = _prompt_bundle(task, question, criteria, question_id,
                                    [{"id": "audio_0", "role": "input"}], {}, [], streaming=True)
        self.bundle["streaming"] = True
        if score_values is not None:
            self.bundle["score_values"] = score_values_for(task, criteria, score_values)
        self.bundle["checkpoint"] = {"variant": "qwen-audio-3.1-jev-tiny"}
        self.prefix, self.marker = stream_prefix(processor, data=self.bundle)
        self.model, self.processor = model, processor
        self.buffer = torch.empty(0)
        self.speech = []
        self.closed = False
        self._use_cache = use_cache
        self._decoder_cache = None
        self._audio_groups = [] if type(model) is JevForAudioDecision and not use_cache else None
        self._audio_context = None

    def _encoder_context(self):
        config = self.model.config.audio_config
        size = config["max_windows_per_batch"]
        if type(size) is not int or size <= 0 or config["window_size"] < 16 or config["bin_threshold"] < 0:
            return None
        weight = self.model.audio_encoder.conv1.conv.weight
        device = weight.device
        amp_dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else None
        return size, config["window_size"], config["bin_threshold"], device, weight.dtype, amp_dtype

    def push(self, samples):
        if self.closed:
            raise ValueError("Streaming session is closed")
        samples = torch.as_tensor(samples).detach()
        if samples.dtype == torch.int16:
            samples = samples.to(device="cpu", dtype=torch.float32) / 32768
        elif samples.is_floating_point():
            samples = samples.to(device="cpu", dtype=torch.float32)
        else:
            raise ValueError("push expects floating-point waveform samples or signed PCM16")
        if samples.ndim != 1 or not torch.isfinite(samples).all():
            raise ValueError("push expects finite mono 16 kHz samples")
        pending = torch.cat((self.buffer, samples))
        total = len(self.speech) + pending.numel() // CHUNK_SAMPLES
        if len(self.prefix) + 2 * total > self.processor.max_length:
            raise ValueError("Streaming context exceeds sequence length; start a new session")
        if pending.numel() < CHUNK_SAMPLES:
            # torch.cat owns this packet. Partial packets need no history copy.
            self.buffer = pending
            return []
        results = []
        speech = list(self.speech)
        # Commit only after the entire push succeeds, including multi-window packets.
        groups = self._audio_groups.copy() if self._audio_groups is not None else None
        context = self._audio_context
        cache = self._decoder_cache
        if self._use_cache:
            text_weight = self.model.get_input_embeddings().weight
            device_type = text_weight.device.type
            amp = torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else None
            context = (self._encoder_context(), text_weight.device, text_weight.dtype, amp)
            if context != self._audio_context:
                cache = None
            # Decoder calls mutate their cache. If this push fails, replay only
            # previously committed features on the next attempt.
            self._decoder_cache = None
            if cache is None:
                with torch.inference_mode():
                    for feature in self.speech:
                        _, cache = self.model._cached_stream_step(feature, self.prefix, self.marker, cache)
        if groups is not None:
            context = self._encoder_context()
            if context is None or (self._audio_context is not None and context != self._audio_context):
                # Existing batches were computed with a different grouping or arithmetic.
                groups = None
        end = pending.numel() // CHUNK_SAMPLES * CHUNK_SAMPLES
        for feature in _packet_features(self.processor, pending[:end]):
            speech.append(feature)
            with torch.inference_mode():
                if self._use_cache:
                    output, cache = self.model._cached_stream_step(speech[-1], self.prefix, self.marker, cache)
                else:
                    inputs = packed_stream(self.prefix, self.marker, speech,
                                           self.processor.max_length, all_positions=False)
                    device = next(self.model.parameters()).device
                    if groups is None:
                        output = self.model(**inputs.to(device))
                    else:
                        # encode_audio transfers only the active group to its own device.
                        inputs["input_ids"] = inputs["input_ids"].to(device)
                        output = self.model(**inputs, _stream_audio_groups=groups)
            question = self.bundle["request"]["questions"][self.request["question_id"]]
            probability = probabilities_for(output, self.request["task"], len(question["criteria"]))
            step = len(speech)
            results.append(stream_step_for(self.bundle, probability, step, step * CHUNK_SAMPLES))
        self.buffer = pending[end:].clone()
        self.speech = speech
        self._audio_groups = groups
        self._audio_context = context
        self._decoder_cache = cache
        return results

    def finish(self, *, pad_final_chunk=False):
        if type(pad_final_chunk) is not bool:
            raise ValueError("pad_final_chunk must be a boolean")
        if self.closed:
            raise ValueError("Streaming session is closed")
        results = []
        if self.buffer.numel():
            if not pad_final_chunk:
                raise ValueError("Partial 160 ms chunk remains; explicitly enable pad_final_chunk")
            valid_samples = len(self.speech) * CHUNK_SAMPLES + self.buffer.numel()
            padding = CHUNK_SAMPLES - self.buffer.numel()
            results = self.push(torch.zeros(padding))
            results[-1].update(end_sample=valid_samples, time_seconds=valid_samples / SAMPLE_RATE,
                               padded_samples=padding)
        self.closed = True
        self._audio_groups = None
        self._decoder_cache = None
        return results
