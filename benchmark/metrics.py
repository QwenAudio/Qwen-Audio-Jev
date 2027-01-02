"""Metrics on exact IDs. No model dependencies; scores are fractions, not percent."""
from bisect import bisect_right
from collections import Counter
import math
from statistics import mean
import wave


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for index in order[i:j]:
            result[index] = (i + j - 1) / 2 + 1
        i = j
    return result


def correlation(x, y):
    mx, my = mean(x), mean(y)
    numerator = sum((a-mx)*(b-my) for a, b in zip(x, y, strict=True))
    denominator = math.sqrt(sum((a-mx)**2 for a in x)*sum((b-my)**2 for b in y))
    return numerator / denominator if denominator else None


def _f1_threshold(levels, grouped, positives):
    """Sweep distinct probabilities from high to low, retaining the highest tie."""
    tp = predicted = 0
    best_level = levels[0]
    best_numerator, best_denominator = 0, 1
    for level in levels:
        no, yes = grouped[level]
        tp += yes
        predicted += no + yes
        # F1 = 2*TP / (predicted positives + actual positives).
        # Include tied scores together to match the evaluator's >= decision.
        denominator = predicted + positives
        if tp * best_denominator > best_numerator * denominator:
            best_numerator, best_denominator = tp, denominator
            best_level = level
    return best_level


def binary_metrics(gold, probabilities, threshold=0.5):
    if any(y not in (0, 1) for y in gold):
        raise ValueError('Binary evaluation requires hard 0/1 gold labels')
    gold = [int(y) for y in gold]
    positives = sum(gold)
    negatives = len(gold) - positives
    if positives and negatives:
        # EER and validation F1 use the same descending threshold sweep.
        grouped = {}
        for p, y in zip(probabilities, gold, strict=True):
            group = grouped.setdefault(p, [0, 0])
            group[y] += 1
        levels = sorted(grouped, reverse=True)
    if threshold == 'validation-f1':
        if not positives or not negatives:
            raise ValueError('F1 threshold selection requires both positive and negative decisions')
        threshold = _f1_threshold(levels, grouped, positives)
    predictions = [int(p >= threshold) for p in probabilities]
    tp = sum(y == p == 1 for y, p in zip(gold, predictions, strict=True))
    fp = sum(y == 0 and p == 1 for y, p in zip(gold, predictions))
    fn = sum(y == 1 and p == 0 for y, p in zip(gold, predictions))
    result = {'accuracy': mean(y == p for y, p in zip(gold, predictions)),
              'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,
              'recall': tp/(tp+fn) if tp+fn else None,
              'brier': mean((p-y)**2 for y, p in zip(gold, probabilities)),
              'threshold': threshold, 'roc_auc': None, 'eer': None}
    if not positives or not negatives:
        return result
    rank = ranks(probabilities)
    result['roc_auc'] = (sum(r for r,y in zip(rank,gold) if y) - positives*(positives+1)/2)/(positives*negatives)
    tp = fp = 0
    previous = (0.0, 1.0)
    for p in levels:
        no, yes = grouped[p]; tp += yes; fp += no
        current = (fp/negatives, 1-tp/positives)
        if current[0] >= current[1]:
            a = previous[0]-previous[1]; b = current[0]-current[1]
            weight = -a/(b-a) if a != b else 0
            result['eer'] = previous[0]+weight*(current[0]-previous[0])
            break
        previous = current
    return result


def choice_reliability(gold, guesses, probabilities):
    """Top-label ECE in ten equal-width bins and the unscaled multiclass Brier score."""
    edges = [i / 10 for i in range(1, 10)]
    bins = [{'lower': i / 10, 'upper': (i + 1) / 10, 'count': 0, 'correct': 0}
            for i in range(10)]
    confidence_sums = [0.0] * 10
    brier_sum = 0.0
    for target, choice, scores in zip(gold, guesses, probabilities, strict=True):
        confidence = scores[choice]
        index = bisect_right(edges, confidence)
        bins[index]['count'] += 1
        bins[index]['correct'] += int(choice == target)
        confidence_sums[index] += confidence
        brier_sum += sum((p - int(label == target)) ** 2 for label, p in scores.items())

    absolute_gap = 0.0
    for bucket, total in zip(bins, confidence_sums):
        count = bucket['count']
        correct = bucket['correct']
        bucket['mean_confidence'] = total / count if count else None
        bucket['accuracy'] = correct / count if count else None
        absolute_gap += abs(correct - total)
    return {'top_label_ece': absolute_gap / len(gold),
            'multiclass_brier': brier_sum / len(gold), 'bins': bins}


def vote_fraction_metrics(rows, probabilities, training):
    """Compare each observed vote fraction with its prediction and a training-only constant."""
    from itertools import chain
    from qwen_audio_jev.data import validate_target

    if not training or any(row.get('split') != 'train' for row in training):
        raise ValueError('The vote baseline requires a nonempty split=train manifest')
    train_ids = {row['id'] for row in training}
    test_ids = {row['id'] for row in rows}
    if len(train_ids) != len(training) or len(test_ids) != len(rows) or train_ids & test_ids:
        raise ValueError('Training and evaluation IDs must be unique and disjoint')
    question = rows[0]['request']
    for row in chain(rows, training):
        request = row['request']
        if request['task'] != 'noul' or request.get('streaming'):
            raise ValueError('Vote fractions require non-streaming Noul requests')
        if any(request[key] != question[key] for key in ('question', 'question_id', 'criteria', 'audio_roles')):
            raise ValueError('Training and evaluation must use the same Noul question, ID, criteria and audio roles')
        validate_target(request, row['target'])
    train_mean = mean(row['target'] for row in training)
    return {'vote_fraction_mse': mean((p - row['target']) ** 2 for row, p in zip(rows, probabilities, strict=True)),
            'training_mean_baseline_mse': mean((train_mean - row['target']) ** 2 for row in rows),
            'training_target_mean': train_mean, 'baseline_train_records': len(training)}


def _check_stream_length(row, response):
    """A matching step count can still hide a different final audio boundary."""
    request = row['request']
    if not request.get('pad_final_chunk'):
        if response['padded_samples']:
            raise ValueError(f"{row['id']}: unexpected padding in streaming prediction")
        return
    try:
        with wave.open(request['audio'][0]) as audio:
            samples = audio.getnframes()
    except wave.Error:
        # As in load_examples, leave non-WAV duration checks to the frontend.
        return
    if response['audio_samples'] != samples:
        raise ValueError(f"{row['id']}: streaming prediction has {response['audio_samples']} "
                         f"samples but the WAV has {samples}")


def _validated_decisions(rows, predictions, streaming):
    by_id = {}
    for prediction in predictions:
        key = prediction['id']
        if key in by_id:
            raise ValueError('Prediction IDs must match gold exactly: no missing, duplicate or extra IDs')
        by_id[key] = prediction['response']
    if len(by_id) != len(rows) or by_id.keys() != {r['id'] for r in rows}:
        raise ValueError('Prediction IDs must match gold exactly: no missing, duplicate or extra IDs')
    from qwen_audio_jev.protocol import bundle_for, validate_response, validate_stream_response
    from qwen_audio_jev.variants import JEV_TINY, VARIANTS
    # Validate the whole run against one model. Legacy predictions use the generic
    # protocol name, and streaming predictions carry the name on each step.
    first = next(iter(by_id.values()))
    if streaming:
        try:
            first = first['steps'][0]['response']
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError('Expected a streaming response with at least one step') from exc
    model = first.get('model') if isinstance(first, dict) else None
    supported = (JEV_TINY,) if streaming else VARIANTS
    for row in rows:
        request = row['request']; qid = request['question_id']; response = by_id[row['id']]
        bundle = bundle_for(request)
        if model in supported:
            bundle['checkpoint'] = {'variant': model}
        if request.get('streaming'):
            validate_stream_response(bundle, response)
            steps = response['steps']
            if len(steps) != len(row['target']):
                raise ValueError('Streaming prediction and target counts differ')
            _check_stream_length(row, response)
            selected = []
            for index, step in enumerate(steps):
                selected.append((row['target'][index], step['response'], row['supervision_mask'][index]))
        else:
            selected = [(row['target'], response, 1)]
        for step_index, (target, answer, active) in enumerate(selected):
            validate_response(bundle, answer)
            if not active:
                continue
            answer = answer['answers'][qid]
            yield row, step_index, target, answer


def _compare_choices(rows, predictions, guesses, streaming):
    """Align two independently validated runs by manifest ID and supervised step."""
    counts = dict(both_correct=0, both_wrong=0, fixed=0, regressed=0)
    changed = []
    baseline = _validated_decisions(rows, predictions, streaming)
    for (row, step, target, answer), current in zip(baseline, guesses, strict=True):
        previous = answer['choice']
        before, after = previous == target, current == target
        if before == after:
            counts['both_correct' if before else 'both_wrong'] += 1
            continue
        outcome = 'fixed' if after else 'regressed'
        counts[outcome] += 1
        change = dict(id=row['id'], outcome=outcome, target=target,
                      baseline=previous, current=current)
        if streaming:
            change['step_index'] = step
        changed.append(change)
    return {
        **counts,
        'baseline_accuracy': (counts['both_correct'] + counts['regressed']) / len(guesses),
        'accuracy_delta': (counts['fixed'] - counts['regressed']) / len(guesses),
        'changes': changed,
    }


def evaluate(rows, predictions, *, threshold=0.5, choice_calibration=False,
             choice_breakdown=False, noul_vote_baseline=None, choice_baseline=None):
    if threshold == 'validation-f1':
        if not rows or any(row.get('split') != 'validation' for row in rows):
            raise ValueError('Select an F1 threshold only on split=validation')
        if noul_vote_baseline is not None or any(row['request']['task'] != 'noul' for row in rows):
            raise ValueError('F1 threshold selection requires binary Noul predictions')
    elif not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('threshold must be in [0,1]')
    tasks = {r['request']['task'] for r in rows}
    streaming = {r['request'].get('streaming', False) for r in rows}
    if len(tasks) != 1 or len(streaming) != 1:
        raise ValueError('Evaluate one primitive and streaming mode at a time')
    task = next(iter(tasks))
    if choice_baseline is not None and task != 'choice':
        raise ValueError('Choice comparison requires Choice predictions')
    if choice_breakdown and task != 'choice':
        raise ValueError('Choice breakdown requires Choice predictions')
    if choice_calibration and task != 'choice':
        raise ValueError('Choice calibration requires Choice predictions')
    if noul_vote_baseline is not None and (task != 'noul' or True in streaming):
        raise ValueError('Vote fractions require non-streaming Noul requests')
    gold, values, guesses = [], [], []
    for row, _, target, answer in _validated_decisions(rows, predictions, True in streaming):
        gold.append(target)
        if task == 'choice':
            guesses.append(answer['choice'])
            if choice_calibration:
                values.append(answer['probabilities'])
        elif task == 'noul':
            values.append(answer['noul'])
        else:
            # Native level expectations and targets share the same [0,K-1] scale.
            width = len(row['request']['criteria'])-1
            values.append(answer['score']/width)
            gold[-1] = target/width
            levels = answer['probabilities']
            guesses.append((answer['score'],target,max(range(len(levels)),key=lambda i: levels[str(i)])))
    if task == 'choice':
        classes = sorted({label for row in rows for label in row['request']['criteria']})
        gold_counts = Counter(gold)
        first_classes = set(rows[0]['request']['criteria'])
        fixed_classes = all(set(r['request']['criteria']) == first_classes for r in rows)
        if choice_breakdown and not fixed_classes:
            raise ValueError('Choice breakdown requires a fixed candidate label set')
        macro_f1 = None
        if fixed_classes:
            predicted_counts = Counter(guesses)
            correct = Counter(y for y, p in zip(gold, guesses) if y == p)
            scores = []
            for label in classes:
                # 2 TP + FP + FN is the sum of predicted and gold counts.
                total = predicted_counts[label] + gold_counts[label]
                scores.append(2 * correct[label] / total if total else 0.0)
            macro_f1 = mean(scores)
        result = {'accuracy':mean(y==p for y,p in zip(gold,guesses)), 'macro_f1':macro_f1,
                  'macro_f1_classes':classes, 'gold_class_counts':dict(gold_counts)}
        if choice_baseline is not None:
            result['choice_comparison'] = _compare_choices(rows, choice_baseline, guesses, True in streaming)
        if choice_breakdown:
            per_class = {}
            for label, f1 in zip(classes, scores, strict=True):
                tp, support, predicted = correct[label], gold_counts[label], predicted_counts[label]
                per_class[label] = {
                    'support': support, 'predicted': predicted, 'correct': tp, 'f1': f1,
                    'precision': tp / predicted if predicted else None,
                    'recall': tp / support if support else None,
                }
            # Keep the report sparse even for large vocabularies of commands.
            errors = Counter((y, p) for y, p in zip(gold, guesses, strict=True) if y != p)
            result['choice_breakdown'] = {
                'per_class': per_class,
                'confusions': [
                    {'target': y, 'predicted': p, 'count': count}
                    for (y, p), count in sorted(errors.items(), key=lambda item: (-item[1], item[0]))
                ],
            }
        if choice_calibration:
            result['choice_calibration'] = choice_reliability(gold, guesses, values)
    elif noul_vote_baseline is not None:
        result = vote_fraction_metrics(rows, values, noul_vote_baseline)
    elif task == 'noul':
        result = binary_metrics(gold,values,threshold)
        if threshold == 'validation-f1':
            result['threshold_selection'] = threshold
    else:
        result = {'mae_normalized':mean(abs(y-p) for y,p in zip(gold,values)),
                  'rmse_normalized':math.sqrt(mean((y-p)**2 for y,p in zip(gold,values))),
                  'pearson':correlation(gold,values), 'spearman':correlation(ranks(gold),ranks(values))}
        if next(iter(streaming)):
            result.update(ordinal_mae=mean(abs(y-p) for p,y,_ in guesses),
                          exact_level_accuracy=mean(level==y for _,y,level in guesses),
                          within_one_level=mean(abs(level-y)<=1 for _,y,level in guesses))
    result.update(records=len(rows), decisions=len(gold), primitive=task,
                  streaming=next(iter(streaming)), units='fractions; normalized Score errors in [0,1]')
    return result
