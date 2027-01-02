import csv
from pathlib import Path
import unittest

from benchmark.summarize_streaming_latency import summarize


def window(number, arrival, start, lag, run=1):
    end = number * 160
    return dict(run=run, window=number, audio_end_ms=end, last_packet_arrival_ms=end + arrival,
                last_push_start_ms=end + start, result_ready_ms=end + lag, result_lag_ms=lag)


class LatencySummaryTest(unittest.TestCase):
    def test_each_window_counted_once_including_deadline(self):
        rows = [window(1, 1, 5, 20), window(2, 21, 22, 23), window(3, 1, 21, 24),
                window(4, 2, 20, 25), window(1, 1, 5, 18, run=2)]
        first, later = summarize(rows, deadline_ms=20)
        self.assertEqual(first["median_ms"], 23.5)
        self.assertAlmostEqual(first["p95_ms"], 24.85)
        for key in ("within", "late_at_arrival", "late_in_queue", "late_in_push"):
            self.assertEqual(first[key], 1)
        self.assertEqual((later["windows"], later["within"]), (1, 1))

    def test_invalid_or_incomplete_windows(self):
        row = window(1, 1, 4, 9)
        for rows in ([], [row, row], [window(2, 1, 2, 3)], [window(1, 6, 4, 9)],
                     [dict(row, result_lag_ms="nan")], [dict(row, result_ready_ms=500)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                summarize(rows)

    def test_published_traces(self):
        root = Path(__file__).resolve().parents[1] / "benchmark" / "streaming_vad" / "latency"
        for name, count in (("windows.csv", 1200), ("decoder-cache.csv", 480)):
            with (root / name).open(newline="", encoding="utf-8") as stream:
                groups = summarize(csv.DictReader(stream))
            self.assertEqual(len(groups), 8)
            self.assertEqual(sum(g["windows"] for g in groups), count)
            for g in groups:
                self.assertEqual(g["within"] + g["late_at_arrival"] + g["late_in_queue"] + g["late_in_push"],
                                 g["windows"])
            if name == "windows.csv":
                warmed = next(g for g in groups if g["host"] == "L20Z" and
                              g["warmup_windows"] == "40" and g["recording"] == "first")
                self.assertEqual((warmed["within"], warmed["windows"]), (72, 80))
