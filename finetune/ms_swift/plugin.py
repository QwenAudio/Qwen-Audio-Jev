"""External ms-swift decision model, audio template and post-SFT RLCD loss for Jev."""
import json
from types import MethodType

import torch
from transformers import AutoTokenizer
from swift.loss import BaseLoss, loss_map
from swift.model import Model, ModelGroup, ModelLoader, ModelMeta, register_model
from swift.model.decision_head import QUESTION_TYPES, ScoringOutput, pad_option_logits
from swift.template import Template, TemplateMeta, register_template

from qwen_audio_jev.hf import JevConfig, JevForAudioDecision
from qwen_audio_jev.hf.processing_jev import JevProcessor
from qwen_audio_jev.training import calibration_loss, decision_states, rlcd_loss


def decision_forward(self, records, labels=None):
    """Read native decision heads while preserving the checkpoint's inference architecture."""
    values, kinds, requests = [], [], []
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
        requests.append(request)
    logits, mask = pad_option_logits(values)
    out = ScoringOutput(logits=logits, option_mask=mask, kinds=logits.new_tensor(kinds, dtype=torch.long),
                        counts=torch.ones(len(records), dtype=torch.long, device=logits.device))
    # Non-tensor metadata is for the loss only; it stays out of gathered prediction tensors.
    out.requests = requests
    return out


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


class AudioDecisionRLCD(BaseLoss):
    def __call__(self, outputs, labels, **kwargs):
        objective = rlcd_loss if self.trainer.model.training else calibration_loss
        losses = []
        for i, request in enumerate(outputs.requests):
            task = request['task']
            if task == 'noul':
                logits = outputs.logits[i:i + 1, 1:2]
                target = labels[i, 1].item()
            else:
                criteria = request['criteria']
                logits = outputs.logits[i:i + 1, :len(criteria)]
                reference = labels[i, :len(criteria)]
                if task == 'choice':
                    target = list(criteria)[reference.argmax().item()]
                else:
                    levels = torch.arange(len(criteria), device=reference.device)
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
