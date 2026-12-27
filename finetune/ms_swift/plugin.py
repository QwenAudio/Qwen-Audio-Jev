"""External ms-swift decision model, audio template and post-SFT RLCD loss for Jev."""
import json
from pathlib import Path
import tempfile
from types import MethodType

import torch
from transformers import AutoTokenizer
from swift.callbacks import TrainerCallback, callbacks_map
from swift.loss import BaseLoss, loss_map
from swift.model import Model, ModelGroup, ModelLoader, ModelMeta, register_model
from swift.model.decision_head import KIND_NAMES, QUESTION_TYPES, ScoringOutput, pad_option_logits
from swift.template import Template, TemplateMeta, register_template

from qwen_audio_jev.hf import JevConfig, JevForAudioDecision
from qwen_audio_jev.hf.processing_jev import JevProcessor
from qwen_audio_jev.training import calibration_loss, decision_states, rlcd_loss


def decision_forward(self, records, labels=None):
    """Read native decision heads while preserving the checkpoint's inference architecture."""
    values, kinds = [], []
    for request, features in records:
        task = request['task']
        states = decision_states(self, features)
        head = getattr(self.jev_decision_head, task)
        native = head(states)[0]
        if task == 'noul':
            # softmax([0, z])[1] == sigmoid(z) for the native one-logit head.
            options = torch.cat((native.new_zeros(1), native))
        else:
            options = native[:len(request['criteria'])]
        values.append(options)
        kinds.append(QUESTION_TYPES[task])
    logits, mask = pad_option_logits(values)
    return ScoringOutput(logits=logits, option_mask=mask, kinds=logits.new_tensor(kinds, dtype=torch.long),
                         counts=torch.ones(len(records), dtype=torch.long, device=logits.device))


class AudioDecisionLoader(ModelLoader):
    def get_config(self, model_dir):
        return JevConfig.from_pretrained(model_dir)

    def get_processor(self, model_dir, config):
        return AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    def get_model(self, model_dir, config, processor, model_kwargs):
        model = JevForAudioDecision.from_pretrained(model_dir, config=config, **model_kwargs)
        model.forward = MethodType(decision_forward, model)
        return model


class AudioDecisionTemplate(Template):
    def _decision_encode(self, inputs):
        request_json = inputs.chosen.chat_template_kwargs['jev_request']
        request = json.loads(request_json)
        if request.get('streaming'):
            raise ValueError('This ms-swift plugin supports offline audio decisions')
        if not hasattr(self, '_audio_processor'):
            self._audio_processor = JevProcessor.from_pretrained(self.model_info.model_dir,
                                                                 max_length=self.max_length)
        features = self._audio_processor(request)
        # The lazy and Arrow-backed datasets use the same layout.
        return {'request_json': request_json, 'features': dict(features),
                'target_probs': inputs.chosen.extra_kwargs['target_probs'],
                'length': features['input_ids'].shape[-1]}

    def data_collator(self, batch, *, padding_to=None):
        records, targets = [], []
        for row in batch:
            request = json.loads(row['request_json'])
            features = dict(row['features'])
            features['input_ids'] = torch.as_tensor(features['input_ids'], dtype=torch.long)
            features['speech'] = [torch.as_tensor(value, dtype=torch.float32) for value in features['speech']]
            records.append((request, features))
            targets.append(torch.as_tensor(row['target_probs'], dtype=torch.float32))
        return {'records': records, 'labels': torch.nn.utils.rnn.pad_sequence(targets, batch_first=True)}


def export_heads(heads, base, pin, tasks, output):
    """Export the trained tasks as SDK descriptors, each bound to the original Tiny export."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    from qwen_audio_jev.decision_head import read_descriptor, verified_tensors
    from qwen_audio_jev.hf_runner import digest_file

    if not tasks or not tasks <= {'choice', 'noul', 'score'}:
        raise ValueError('Expected at least one Jev decision task')
    index = base / 'model.safetensors.index.json'
    mapping = json.loads(index.read_bytes())['weight_map'] if index.exists() else None
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'heads'
        for task in sorted(tasks):
            folder = stage / task
            folder.mkdir(parents=True)
            layer = getattr(heads, task)
            tensors = {}
            for name in ('weight', 'bias'):
                key = f'jev_decision_head.{task}.{name}'
                shard = mapping[key] if mapping is not None else 'model.safetensors'
                with safe_open(base / shard, framework='pt', device='cpu') as archive:
                    dtype = archive.get_tensor(key).dtype
                tensors[name] = getattr(layer, name).detach().to(device='cpu', dtype=dtype)
            weights = folder / f'{task}.safetensors'
            save_file(tensors, weights)
            descriptor = folder / 'decision-head.json'
            spec = dict(task=task, weights=weights.name, sha256=digest_file(weights), base_receipt_sha256=pin)
            descriptor.write_text(json.dumps(spec, indent=2) + '\n', encoding='utf-8')
            verified_tensors(base, read_descriptor(descriptor))
        stage.rename(output)


class PortableHeads(TrainerCallback):
    """The launcher's inference-only alternative to full trainer checkpoints."""

    def on_train_begin(self, args, state, control, model, **kwargs):
        from qwen_audio_jev.hf_runner import digest_file

        if any(p.requires_grad and not name.startswith('jev_decision_head.')
               for name, p in model.named_parameters()):
            raise ValueError('Portable export requires a frozen backbone and adaptor')
        self.base = Path(model.model_dir)
        self.pin = digest_file(self.base / 'HF_EXPORT_COMPLETE.json')

    def on_train_end(self, args, state, control, model, **kwargs):
        if state.is_world_process_zero:
            work = Path(args.output_dir)
            with (work / 'train.jsonl').open(encoding='utf-8') as rows:
                requests = (json.loads(row)['chat_template_kwargs']['jev_request'] for row in rows)
                tasks = {json.loads(request)['task'] for request in requests}
            export_heads(model.jev_decision_head, self.base, self.pin, tasks, work / 'heads')


class AudioDecisionRLCD(BaseLoss):
    def __call__(self, outputs, labels, **kwargs):
        objective = rlcd_loss if self.trainer.model.training else calibration_loss
        losses = []
        # Mixed precision rebuilds ScoringOutput and drops extra attributes.
        # The converter already put the labels in each question's option order.
        widths = outputs.option_mask.sum(dim=1).tolist()
        for i, kind in enumerate(outputs.kinds.tolist()):
            task = KIND_NAMES[kind]
            width = widths[i]
            request = {'task': task, 'criteria': range(width)}
            if task == 'noul':
                logits = outputs.logits[i:i + 1, 1:2]
                target = labels[i, 1].item()
            else:
                logits = outputs.logits[i:i + 1, :width]
                reference = labels[i, :width]
                if task == 'choice':
                    target = reference.argmax().item()
                else:
                    levels = torch.arange(width, device=reference.device)
                    target = (reference * levels).sum().item()
            losses.append(objective(logits, request, target))
        loss = torch.stack(losses).mean()
        if not self.trainer.model.training:
            # ScoringTrainer divides even validation losses by the training accumulation count.
            accumulation = getattr(self.trainer, 'current_gradient_accumulation_steps',
                                   self.args.gradient_accumulation_steps)
            loss = loss * accumulation
        return loss


name = 'qwen_audio_jev'
register_template(TemplateMeta(name, prefix=[], prompt=['{{QUERY}}'], chat_sep=None,
                               template_cls=AudioDecisionTemplate))
register_model(ModelMeta(
    name, [ModelGroup([Model('FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny', 'FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny')])],
    loader=AudioDecisionLoader, template=name, task_type='decision', is_multimodal=True,
    additional_saved_files=['mel_filters.npz', 'configuration_jev.py', 'modeling_jev.py', 'audio_jev.py'],
))
loss_map['jev_rlcd'] = AudioDecisionRLCD
callbacks_map['jev_portable'] = PortableHeads
