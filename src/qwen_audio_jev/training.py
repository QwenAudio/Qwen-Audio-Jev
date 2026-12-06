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


def _calibration_inputs(logits, request, target, mask):
    """Return valid log probabilities and target distributions for supervised positions."""
    import torch
    from torch.nn import functional as F

    task = request["task"]
    targets = list(target) if request.get("streaming") else [target]
    observed = [True] * len(targets) if mask is None else list(mask)
    if logits.ndim != 2 or len(logits) != len(targets) or len(observed) != len(targets) or not any(observed):
        raise ValueError("Decision count and active supervision do not align")
    logits = logits[torch.as_tensor(observed, device=logits.device, dtype=torch.bool)].float()
    targets = [value for value, active in zip(targets, observed) if active]
    if task == "noul":
        if logits.shape[1] != 1:
            raise ValueError("Noul requires one logit per decision")
        log_policy = torch.cat((F.logsigmoid(-logits), F.logsigmoid(logits)), dim=1)
        values = logits.new_tensor(targets)
        if not ((values >= 0) & (values <= 1)).all():
            raise ValueError("Noul targets must be probabilities in [0, 1]")
        return log_policy, torch.stack((1 - values, values), dim=1)

    if task not in ("choice", "score"):
        raise ValueError(f"Unknown decision task {task!r}")
    criteria = list(request["criteria"])
    width = len(criteria)
    if not 2 <= width <= logits.shape[1]:
        raise ValueError("Valid criteria do not match the decision head")
    log_policy = F.log_softmax(logits[:, :width], dim=1)
    if task == "choice":
        indices = torch.tensor([criteria.index(label) for label in targets], device=logits.device)
        return log_policy, F.one_hot(indices, width).to(logits.dtype)

    values = logits.new_tensor(targets)
    if not ((values >= 0) & (values <= width - 1)).all():
        raise ValueError("Score targets must lie within the native level range")
    lower = values.floor()
    fraction = values - lower
    distribution = torch.zeros_like(log_policy)
    distribution.scatter_add_(1, lower.long()[:, None], (1 - fraction)[:, None])
    distribution.scatter_add_(1, values.ceil().long()[:, None], fraction[:, None])
    return log_policy, distribution


def calibration_loss(logits, request, target, mask=None):
    """Exact Brier discrepancy, plus one quarter of the normalized ordinal RPS for Score."""
    log_policy, distribution = _calibration_inputs(logits, request, target, mask)
    delta = log_policy.exp() - distribution
    loss = delta.square().sum(dim=1)
    if request["task"] == "score":
        loss = loss + 0.25 * delta.cumsum(dim=1)[:, :-1].square().mean(dim=1)
    return loss.mean()


def rlcd_loss(logits, request, target, mask=None, *, samples=32, epsilon=0.05, generator=None):
    """Sampled one-step policy-gradient loss, equations 22–31 of the Jev report.

    A group shares one model forward. Reward weights are detached; validation
    should use calibration_loss since the surrogate value is not a quality score.
    """
    import torch

    if type(samples) is not int or samples < 3:
        raise ValueError("The leave-one-out baseline needs at least three samples")
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be between zero and one")
    log_policy, distribution = _calibration_inputs(logits, request, target, mask)
    width = log_policy.shape[1]
    with torch.no_grad(), torch.autocast(device_type=logits.device.type, enabled=False):
        policy = log_policy.exp()
        behavior = (1 - epsilon) * policy + epsilon / width
        actions = torch.multinomial(behavior, samples, replacement=True, generator=generator)
        weights = policy.gather(1, actions) / behavior.gather(1, actions)

        kernel = torch.eye(width, device=logits.device, dtype=policy.dtype)
        if request["task"] == "score":
            levels = torch.arange(width, device=logits.device)
            # The two cumulative indicators overlap above the larger level.
            shared = width - 1 - torch.maximum(levels[:, None], levels[None, :])
            kernel = kernel + (0.25 / (width - 1)) * shared

        agreement = (distribution @ kernel).gather(1, actions)
        counts = torch.zeros_like(policy).scatter_add_(1, actions, weights)
        # Exclude this draw, even when a different draw sampled the same outcome.
        others = (counts @ kernel).gather(1, actions) - weights * kernel.diagonal()[actions]
        influence = 2 * agreement - 2 * others / (samples - 1)

        matched = weights * agreement
        ordered_pairs = (weights * others).sum(dim=1, keepdim=True)
        pairs_without_draw = ordered_pairs - 2 * weights * others
        baseline = 2 * (matched.sum(dim=1, keepdim=True) - matched) / (samples - 1)
        baseline -= 2 * pairs_without_draw / ((samples - 1) * (samples - 2))
        advantage = weights * (influence - baseline)

    return -(advantage * log_policy.gather(1, actions)).mean()
