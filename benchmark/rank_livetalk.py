"""Compare the original MOS scale (1 to 5) and the lowest-scoring LIVETALK recordings."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here.parent / "src"), str(here)]

from qwen_audio_jev.data import load_examples

if __package__:
    from .evaluate import read_predictions
    from .metrics import correlation, evaluate, ranks
else:
    from evaluate import read_predictions
    from metrics import correlation, evaluate, ranks


def bottom_tenth(records, column):
    k = math.ceil(len(records) / 10)
    cutoff = sorted(row[column] for row in records)[k - 1]
    return cutoff, {row["id"] for row in records if row[column] <= cutoff}


def rank_livetalk(rows, predictions):
    # Validation consumes a prediction reader. Keep the same records for ranking.
    predictions = list(predictions)
    evaluate(rows, predictions)  # Check exact IDs and the full protocol response before scoring.
    answers = {p["id"]: p["response"]["answers"] for p in predictions}
    records = []
    conditions = defaultdict(list)
    for row in rows:
        req = row["request"]
        if req["task"] != "score" or req.get("score_values") != [1, 2, 3, 4, 5]:
            raise ValueError("Expected the LIVETALK 1–5 quality task.")
        clip = row["id"]
        answer = answers[clip][req["question_id"]]
        # Recover the exact 24-vote grid from the publisher’s rounded CSV values.
        human_mos = round(24 * (row["target"] + 1)) / 24
        record = {"id": clip, "human_mos": human_mos, "tiny_mos": answer["mapped_score"]}
        for i in range(5):
            record[f"p{i + 1}"] = answer["probabilities"][str(i)]
        records.append(record)
        conditions[clip.split("_")[0]].append(record)
    if len(conditions) != 58 or any(len(group) != 4 for group in conditions.values()):
        raise ValueError("Expected the complete 58 conditions with four recordings each.")

    human = [r["human_mos"] for r in records]
    predicted = [r["tiny_mos"] for r in records]
    human_ranks, model_ranks = ranks(human), ranks(predicted)
    for record, h, m in zip(records, human_ranks, model_ranks):
        record.update(human_rank=h, tiny_rank=m)
    human_cut, human_bottom = bottom_tenth(records, "human_mos")
    model_cut, model_bottom = bottom_tenth(records, "tiny_mos")
    human_conditions = [sum(round(24 * r["human_mos"]) for r in group) / 96
                        for group in conditions.values()]
    model_conditions = [mean(r["tiny_mos"] for r in group) for group in conditions.values()]
    result = {
        "recordings": len(records), "conditions": len(conditions),
        "mae_mos": mean(abs(h - m) for h, m in zip(human, predicted)),
        "rmse_mos": math.sqrt(mean((h - m)**2 for h, m in zip(human, predicted))),
        "spearman": correlation(human_ranks, model_ranks),
        "condition_spearman": correlation(ranks(human_conditions), ranks(model_conditions)),
        "bottom_tenth": {"human_cutoff": human_cut, "model_cutoff": model_cut,
                         "human_count": len(human_bottom), "model_count": len(model_bottom),
                         "overlap": len(human_bottom & model_bottom)},
    }
    return sorted(records, key=lambda r: (r["tiny_mos"], r["id"])), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True, help="New file, sorted by predicted MOS")
    args = parser.parse_args()
    rows = load_examples(args.data)
    records, result = rank_livetalk(rows, read_predictions(args.predictions))
    with args.csv.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "human_mos", "tiny_mos", "human_rank", "tiny_rank",
                                               "p1", "p2", "p3", "p4", "p5"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
