"""Summarize window CSVs from measure_streaming_latency.py and the published replays."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import sys

import numpy as np


def summarize(rows, deadline_ms=160):
    """Pool individual windows, keeping first recordings separate from subsequent runs."""
    if not math.isfinite(deadline_ms) or deadline_ms <= 0:
        raise ValueError("deadline must be positive and finite")
    groups = defaultdict(list)
    seen = defaultdict(set)
    for row in rows:
        settings = (row.get("host", ""), row.get("mode", ""), row.get("warmup_windows", ""))
        run, window = int(row["run"]), int(row["window"])
        recording = (*settings, row.get("process", ""), run)
        if run < 1 or window < 1 or window in seen[recording]:
            raise ValueError(f"Invalid or duplicate window {window} for {recording}")
        seen[recording].add(window)
        end, arrival, start, ready, lag = (
            float(row[key]) for key in ("audio_end_ms", "last_packet_arrival_ms",
                                        "last_push_start_ms", "result_ready_ms", "result_lag_ms")
        )
        if not (end == window * 160 and end <= arrival <= start <= ready
                and math.isfinite(ready) and math.isclose(ready - end, lag, abs_tol=1e-6)):
            raise ValueError(f"Inconsistent times for {recording}, window {window}")
        groups[(*settings, "first" if run == 1 else "later")].append((arrival - end, start - end, lag))

    if not groups:
        raise ValueError("No measured windows")
    for recording, windows in seen.items():
        if len(windows) != max(windows):
            raise ValueError(f"Missing window for {recording}")

    result = []
    for (host, mode, warmup, phase), measurements in groups.items():
        arrival, start, lag = np.asarray(measurements).T
        median, p95 = np.percentile(lag, [50, 95])
        missed = lag > deadline_ms
        result.append(dict(
            host=host, mode=mode, warmup_windows=warmup, recording=phase,
            windows=len(lag), deadline_ms=deadline_ms, within=int(np.count_nonzero(lag <= deadline_ms)),
            median_ms=round(median, 3), p95_ms=round(p95, 3),
            late_at_arrival=int(np.count_nonzero(missed & (arrival > deadline_ms))),
            late_in_queue=int(np.count_nonzero(missed & (arrival <= deadline_ms) & (start > deadline_ms))),
            late_in_push=int(np.count_nonzero(missed & (start <= deadline_ms))),
        ))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--deadline-ms", type=float, default=160)
    args = parser.parse_args()
    try:
        with args.csv.open(newline="", encoding="utf-8") as stream:
            result = summarize(csv.DictReader(stream), args.deadline_ms)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    writer = csv.DictWriter(sys.stdout, fieldnames=result[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)


if __name__ == "__main__":
    main()
