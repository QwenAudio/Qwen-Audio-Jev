"""Differentiable decision states and masked objectives for Jev fine-tuning."""


def decision_states(model, inputs):
    """Differentiable equivalent of the inference model's audio/prefix path.

    The public inference forward deliberately rejects gradients. Training uses
    this separate path, leaving that contract intact; no autoregressive labels.
    """
    ids = inputs['input_ids']
    embeds = model.get_input_embeddings()(ids.clamp(min=0)).masked_fill((ids == -60)[..., None], 0)
    acoustic = model.encode_audio(inputs['speech'])
    if len(acoustic) != len(inputs['feature_beg']) or len(acoustic) != len(inputs['fake_token_len']):
        raise ValueError('Audio spans and placeholders differ')
    for value,begin,count in zip(acoustic,inputs['feature_beg'],inputs['fake_token_len']):
        if len(value) != count or not 0 <= begin < begin+count <= ids.shape[1]:
            raise ValueError('Invalid audio embedding span')
        embeds[0,begin:begin+count] = value
    hidden = model._decoder(inputs_embeds=embeds, use_cache=False).last_hidden_state
    positions = inputs.get('decision_positions')
    return hidden[0,positions] if positions is not None else hidden[0,inputs['decision_position']][None,:]


def supervised_loss(logits, request, target, mask=None):
    import torch
    from torch.nn import functional as F
    if not request.get('streaming'):
        target = [target]
    active = torch.tensor(mask if mask is not None else [1]*len(target),device=logits.device,dtype=torch.bool)
    if len(logits) != len(target) or not active.any():
        raise ValueError('Decision count and active supervision do not align')
    logits = logits[active].float()
    target = [v for v,on in zip(target,active.tolist()) if on]
    if request['task'] == 'noul':
        return F.binary_cross_entropy_with_logits(logits.flatten(),torch.tensor(target,device=logits.device,dtype=torch.float32))
    if request['task'] == 'choice':
        keys = list(request['criteria'])
        labels = torch.tensor([keys.index(v) for v in target],device=logits.device)
        return F.cross_entropy(logits[:,:len(keys)],labels)
    # Preserve fractional native scores through adjacent-level interpolation.
    width = len(request['criteria'])
    values = torch.tensor(target,device=logits.device,dtype=torch.float32)
    lo,hi = values.floor().long(),values.ceil().long()
    distribution = torch.zeros((len(values),width),device=logits.device)
    fraction = values-lo
    distribution.scatter_add_(1,lo[:,None],(1-fraction)[:,None])
    distribution.scatter_add_(1,hi[:,None],fraction[:,None])
    return -(distribution*F.log_softmax(logits[:,:width],-1)).sum(-1).mean()
