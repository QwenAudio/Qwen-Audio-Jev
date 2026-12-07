"""Audit recording order and Choice candidate order in a two-voice preference test."""
import argparse
import json
from pathlib import Path
from statistics import mean

from qwen_audio_jev import JevModel

QUESTION = "Which recording has the more natural-sounding speaking voice?"
QUESTION_ID = "voice_preference"
CRITERIA = {"audio_0": "The first recording.", "audio_1": "The second recording."}


def make_trials(a, b, question=QUESTION):
    trials = []
    for order, audio in (("AB", [a, b]), ("BA", [b, a])):
        for keys in (list(CRITERIA), list(reversed(CRITERIA))):
            request = {"task": "choice", "question": question, "question_id": QUESTION_ID,
                       "criteria": {k: CRITERIA[k] for k in keys},
                       "audio": audio, "audio_roles": ["input", "input"]}
            trials.append({"audio_order": order, "request": request})
    return trials


def winner(p_a, p_b):
    if p_a == p_b:
        return "tie"
    return "A" if p_a > p_b else "B"


def score_pair(pair_id, trials, responses):
    rows = []
    for trial, response in zip(trials, responses, strict=True):
        order = trial["audio_order"]
        answer = response["answers"][QUESTION_ID]
        probs = answer["probabilities"]
        p_a, p_b = probs["audio_0"], probs["audio_1"]
        if order == "BA":
            p_a, p_b = p_b, p_a
        rows.append({"audio_order": order, "criteria_order": list(trial["request"]["criteria"]),
                     "choice": answer["choice"], "probabilities": probs, "p_a": p_a, "p_b": p_b, "winner": winner(p_a, p_b)})
    if len(rows) != 4:
        raise ValueError("Each pair needs all four recording and candidate orders")
    p_a = mean(r["p_a"] for r in rows)
    p_b = mean(r["p_b"] for r in rows)
    choices = {r["winner"] for r in rows}
    return {"id": pair_id, "trials": rows, "mean_p_a": p_a, "mean_p_b": p_b,
            "mean_winner": winner(p_a, p_b), "unanimous": len(choices) == 1 and "tie" not in choices}


def summarize(pairs):
    """Count strict winner reversals; report comparisons containing a tie separately."""
    order_keys = {("audio_0", "audio_1"): "01", ("audio_1", "audio_0"): "10"}
    by_order = {key: {"trials": 0, "second_slot_wins": 0, "slot_ties": 0}
                for key in order_keys.values()}
    result = {"pairs": len(pairs), "trials": 4 * len(pairs), "second_slot_wins": 0, "slot_ties": 0,
              "second_slot_by_criteria_order": by_order,
              "comparisons_per_factor": 2 * len(pairs), "audio_swap_flips": 0, "audio_swap_tied": 0,
              "criteria_swap_flips": 0, "criteria_swap_tied": 0}
    for pair in pairs:
        rows = pair["trials"]
        for row in rows:
            p = row["probabilities"]
            cell = by_order[order_keys[tuple(row["criteria_order"])]]
            cell["trials"] += 1
            cell["second_slot_wins"] += int(p["audio_1"] > p["audio_0"])
            cell["slot_ties"] += int(p["audio_1"] == p["audio_0"])
        for factor, indices in (("audio", ((0, 2), (1, 3))), ("criteria", ((0, 1), (2, 3)))):
            for left, right in indices:
                a, b = rows[left]["winner"], rows[right]["winner"]
                if "tie" in (a, b):
                    result[factor + "_swap_tied"] += 1
                elif a != b:
                    result[factor + "_swap_flips"] += 1
    for field in ("second_slot_wins", "slot_ties"):
        result[field] = sum(cell[field] for cell in by_order.values())
    return result


def read_pairs(path):
    pairs, ids = [], set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError(f"{path}:{n}: expected a nonempty string id")
        if row["id"] in ids:
            raise ValueError(f"{path}:{n}: duplicate pair id {row['id']!r}")
        audio = row.get("audio")
        if not isinstance(audio, list) or len(audio) != 2 or not all(isinstance(v, str) and v.strip() for v in audio):
            raise ValueError(f"{path}:{n}: expected two local recording paths in audio")
        ids.add(row["id"])
        pairs.append((row["id"], *(str((path.parent / Path(v).expanduser()).resolve()) for v in audio)))
    if not pairs:
        raise ValueError("The manifest contains no pairs")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True, help='JSONL rows with "id" and "audio": ["a.wav", "b.wav"]')
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--checkpoint", type=Path, help="Local checkpoint or set JEV_CHECKPOINT")
    parser.add_argument("--gpus", type=int, choices=(0, 1), default=1, help="Use 0 for native Tiny on CPU")
    args = parser.parse_args()
    pairs = read_pairs(args.pairs)
    groups = [make_trials(a, b, args.question) for _, a, b in pairs]
    model = JevModel(args.checkpoint, gpus=args.gpus)
    responses = model.infer_batch([t["request"] for group in groups for t in group])
    results = [score_pair(pair[0], group, responses[i * 4:(i + 1) * 4])
               for i, (pair, group) in enumerate(zip(pairs, groups, strict=True))]
    print(json.dumps({"model": responses[0]["model"], "question": args.question, "question_id": QUESTION_ID,
                      "criteria": CRITERIA, "summary": summarize(results), "pairs": results},
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
