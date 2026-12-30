"""HF-native frozen Qwen-Audio-3.1-Jev and Qwen-Audio-3.1-Jev-Tiny models."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextModel
from transformers.utils import ModelOutput

from .audio_jev import JevAudioAdaptor, JevAudioEncoder, JevTinyAudioEncoder
from .configuration_jev import JevConfig


class JevGatedRMSNorm(nn.Module):
    """FP32 norm/scale/gate before the final cast, matching the source GDN."""
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x, gate):
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return (value * self.weight.float() * F.silu(gate.float())).to(x.dtype)


class JevDecisionHeads(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.choice = nn.Linear(config.hidden_size, config.max_choice_options)
        self.noul = nn.Linear(config.hidden_size, 1)
        self.score = nn.Linear(config.hidden_size, config.max_score_levels)


@dataclass
class JevModelOutput(ModelOutput):
    choice_logits: torch.Tensor | None = None
    noul_logits: torch.Tensor | None = None
    score_logits: torch.Tensor | None = None
    decision_state: torch.Tensor | None = None


class JevForAudioDecision(PreTrainedModel):
    config_class = JevConfig
    base_model_prefix = "language_model"
    _no_split_modules = ["Qwen3_5MoeDecoderLayer", "Qwen3_5DecoderLayer", "Qwen3DecoderLayer",
                         "AudioEncoderLayer", "AudioAdaptorLayer"]
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        if config.variant == "tiny":
            self.language_model = Qwen3_5TextModel(config.text_config)
            self.audio_encoder = JevTinyAudioEncoder(config.audio_config)
        else:
            # Preserve the MoE checkpoint key prefix without constructing an AR head.
            self.language_model = nn.Module()
            self.language_model.model = Qwen3_5MoeTextModel(config.text_config)
            self.audio_encoder = JevAudioEncoder(config.audio_config)
        for layer in self._decoder.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.norm = JevGatedRMSNorm(config.text_config.linear_value_head_dim,
                                                       config.text_config.rms_norm_eps)
        self.audio_adaptor = JevAudioAdaptor(config.audio_config, config.hidden_size)
        self.jev_decision_head = JevDecisionHeads(config)
        self.post_init()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        wants_info = kwargs.pop("output_loading_info", False)
        mapping = kwargs.get("device_map")
        if mapping is not None:
            devices = set(mapping.values()) if isinstance(mapping, dict) else {mapping}
            if len(devices) != 1 or any(str(d) not in {"cpu", "cuda", "cuda:0", "0"} for d in devices):
                raise ValueError("Jev supports CPU inspection or one GPU; use CUDA_VISIBLE_DEVICES and cuda:0")
            if devices != {"cpu"} and torch.cuda.device_count() != 1:
                raise ValueError("Jev requires exactly one visible GPU")
        model, info = super().from_pretrained(*args, output_loading_info=True, **kwargs)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Incomplete or incompatible HF Jev weights: " + str(info))
        if model.config.variant == "base":
            # CPU grouped_mm requires 16-byte alignment; a safetensors view
            # need not start on that boundary. Keep already aligned storage.
            expert_weights = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")
            with torch.no_grad():
                for name, weight in model.language_model.named_parameters():
                    if (name.endswith(expert_weights) and weight.device.type == "cpu"
                            and weight.data_ptr() % 16):
                        weight.set_(weight.detach().clone())
        # Match the CPU allocator alignment of freshly constructed decision
        # heads: some CPU linear kernels reduce unaligned weights differently.
        with torch.no_grad():
            for weight in model.jev_decision_head.parameters():
                if weight.device.type == "cpu" and weight.data_ptr() % 64:
                    weight.set_(weight.detach().clone())
        model.eval().requires_grad_(False)
        return (model, info) if wants_info else model

    def get_input_embeddings(self):
        return self._decoder.embed_tokens

    @property
    def _decoder(self):
        return self.language_model if self.config.variant == "tiny" else self.language_model.model

    def encode_audio(self, speech):
        config = self.config.audio_config
        if not speech or any(value.ndim != 2 or value.shape[1] != config["input_size"] or not len(value)
                             for value in speech):
            raise ValueError("Expected audio features [frames, mel bins]")
        chunks = [(i, start, value[start:start + config["window_size"]])
                  for i, value in enumerate(speech)
                  for start in range(0, len(value), config["window_size"])]
        chunks.sort(key=lambda item: len(item[2]))
        bins, current = [], []
        for chunk in chunks:
            if current and (len(current) >= config["max_windows_per_batch"]
                            or len(chunk[2]) > len(current[-1][2]) + config["bin_threshold"]):
                bins.append(current)
                current = []
            current.append(chunk)
        bins.append(current)
        # A streaming file has one attachment per window. Reserve the original
        # positions before encoding length-sorted batches so reconstruction
        # does not have to rescan all windows for every attachment.
        window = config["window_size"]
        outputs = [[None] * ((len(value) + window - 1) // window) for value in speech]
        parameter = self.audio_encoder.conv1.conv.weight
        for group in bins:
            features = nn.utils.rnn.pad_sequence([item[2].to(parameter.device, parameter.dtype)
                                                  for item in group], batch_first=True)
            lengths = torch.tensor([len(item[2]) for item in group], device=parameter.device)
            encoded, lengths = self.audio_encoder(features, lengths)
            adapted, lengths = self.audio_adaptor(encoded, lengths)
            for (index, start, _), value, length in zip(group, adapted, lengths.tolist()):
                outputs[index][start // window] = value[:length]
        return [torch.cat(parts) for parts in outputs]

    def _cached_stream_step(self, feature, prefix, marker, cache):
        """Advance the Tiny decoder by one acoustic token and one decision token."""
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Jev inference requires eval() and disabled gradients")
        embedding = self.get_input_embeddings()
        device = embedding.weight.device
        ids = prefix + [marker] if cache is None else [marker]
        text = embedding(torch.tensor([ids], device=device))
        audio = self.encode_audio([feature])[0].unsqueeze(0).to(text)
        if audio.shape != text[:, -1:].shape:
            raise ValueError("Each cached streaming window must produce one acoustic token")
        if cache is None:
            inputs = torch.cat((text[:, :-1], audio, text[:, -1:]), dim=1)
            decoded = self._decoder(inputs_embeds=inputs, use_cache=True)
        else:
            # The pinned Qwen3.5 gated-delta layers consume existing recurrent
            # state only for single-token continuations.
            decoded = self._decoder(inputs_embeds=audio, past_key_values=cache, use_cache=True)
            decoded = self._decoder(inputs_embeds=text, past_key_values=decoded.past_key_values, use_cache=True)
        return self._head_output(decoded.last_hidden_state[:, -1]), decoded.past_key_values

    def forward(self, input_ids, speech, feature_beg, fake_token_len, decision_position=None,
                attention_mask=None, position_ids=None, decision_positions=None, _stream_audio_groups=None, **kwargs):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Jev inference requires eval() and disabled gradients")
        if kwargs or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Jev accepts one inference question, without target labels")
        if (decision_position is None) == (decision_positions is None):
            raise ValueError("Provide one decision_position or streaming decision_positions")
        positions = ([int(decision_position)] if decision_positions is None else
                     [int(p) for p in decision_positions])
        if not positions or any(not 0 <= p < input_ids.shape[1] for p in positions):
            raise ValueError("Decision position is outside the prefix")
        if decision_positions is not None and (self.config.variant != "tiny" or positions != sorted(set(positions))):
            raise ValueError("Streaming requires Qwen-Audio-3.1-Jev-Tiny and strictly increasing decision positions")
        mask_token = input_ids == -60
        embeds = self.get_input_embeddings()(input_ids.clamp(min=0)).masked_fill(mask_token[..., None], 0)
        if _stream_audio_groups is None:
            acoustic = self.encode_audio(speech)
            if not len(acoustic) == len(feature_beg) == len(fake_token_len):
                raise ValueError("Audio spans do not match the attachments")
            for value, begin, count in zip(acoustic, feature_beg, fake_token_len):
                begin, count = int(begin), int(count)
                if len(value) != count or begin < 0 or begin + count > input_ids.shape[1]:
                    raise ValueError("Audio embedding length does not match the token placeholders")
                embeds[0, begin:begin + count] = value
        else:
            # The resident session interleaves one acoustic vector and one marker per window.
            # Preserve the encoder's original batch shapes, including the changing last group.
            group_size = self.config.audio_config["max_windows_per_batch"]
            start = len(_stream_audio_groups) * group_size
            active = self.encode_audio(speech[start:])
            block = torch.cat(active)
            spans = embeds[0, feature_beg[0]::2]
            values = torch.cat([*_stream_audio_groups, block]) if _stream_audio_groups else block
            if spans.shape != values.shape or len(active) > group_size:
                raise ValueError("Unexpected streaming audio batch or embedding shape")
            spans.copy_(values)
            if len(active) == group_size:
                _stream_audio_groups.append(block)
        hidden = self._decoder(inputs_embeds=embeds, attention_mask=attention_mask,
                               position_ids=position_ids, use_cache=False).last_hidden_state
        state = hidden[:, positions] if decision_positions is not None else hidden[:, positions[0]]
        return self._head_output(state)

    def _head_output(self, state):
        heads = self.jev_decision_head
        return JevModelOutput(choice_logits=heads.choice(state), noul_logits=heads.noul(state).squeeze(-1),
                              score_logits=heads.score(state), decision_state=state)
