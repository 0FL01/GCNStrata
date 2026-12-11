#!/usr/bin/env python3
"""CPU guards for counting, overlapping times and fail-closed probe analysis."""
import copy
import struct
import unittest
from roofline_analyze import analyze, qwen4_subset_work, union_length


def fixture(gpus=4, clock=True, mode="hpa"):
    rows = [{"kind": "config", "schema": 1, "mode": mode, "source_commit": "a" * 40,
             "gpu_count": gpus, "reps": 3, "batch": 1, "copy_mib": 256,
             "threads_per_block": 256, "blocks_per_cu": 8, "accumulators": 16, "iterations": 65536}]
    ops = 480 * 256 * 16 * 65536 * (2 if mode == "hpa" else 8)
    if mode == "hbm":
        ops = 256 * 1024**2 * 2
    for d in range(gpus):
        rows += [{"kind": "device", "device": d, "bdf": f"0000:{d+3:02x}:00.0", "cu": 60,
                  "wave": 64, "arch": "gfx906:sramecc+:xnack-", "blocks": 480,
                  "memory_bus_bits": 4096, "work_units_per_sample": ops,
                  "reported_clock_rate_khz_NOT_sampled": 999999999},
                 {"kind": "oracle", "device": d, "words": 64, "different_words": 0}]
    for r in range(3):
        t = r * 100000000
        rows.append({"kind": "group", "rep": r, "begin_ns": t, "queued_ns": t+1000, "end_ns": t+10000000})
        for d in range(gpus):
            rows.append({"kind": "sample", "device": d, "rep": r, "submit_ns": t+100,
                         "queued_ns": t+500, "observed_done_ns": t+10000000, "event_ms": 10.0})
            if clock:
                rows.append({"kind": "clock", "device": d, "begin_ns": t+2000, "end_ns": t+3000,
                             "sclk_hz": 1000000000, "mclk_hz": 1000000000,
                             "power_uw": 100000000, "temperature_mc": 50000})
    rows.append({"kind": "complete", "exact": True})
    return rows


class RooflineTest(unittest.TestCase):
    def test_instruction_oracles(self):
        a = struct.unpack("4b", struct.pack("<I", 0x0102fffe))
        b = struct.unpack("4b", struct.pack("<I", 0xfa05fc03))
        self.assertEqual(sum(x*y for x, y in zip(a, b)), 2)
        self.assertEqual(struct.unpack("<2e", struct.pack("<I", 0x40003c00)), (1., 2.))
        self.assertEqual(struct.unpack("<2e", struct.pack("<I", 0x44004200)), (3., 4.))
        for seed in range(1024):
            for increment in (3, 6, 4, 8):
                value = seed + increment * 1048576
                self.assertLess(value, 2**24)
                self.assertEqual(struct.unpack("<f", struct.pack("<f", value))[0], value)

    def test_geometric_counts(self):
        self.assertEqual(qwen4_subset_work(), {"native_dense_flop_per_token": 2558525440,
                                              "hc_flop_per_token": 676331520,
                                              "routed_useful_mac_ops_per_token": 2013265920})

    def test_overlap_is_not_sum(self):
        self.assertEqual(union_length([(0, 10), (2, 4), (7, 12), (15, 19)]), 16)
        self.assertEqual(union_length([]), 0)
        with self.assertRaises(ValueError):
            union_length([(3, 2)])
        r = analyze(fixture())
        self.assertEqual(r["sum_device_event_ms_NOT_wall"], 120)
        self.assertEqual(r["measured_host_span_sum_ms"], 30)
        self.assertAlmostEqual(r["system_work_over_host_span_rate"]["median"], r["devices"][0]["rate"]["median"] * 4)

    def test_clock_units_and_counting(self):
        for mode, value in (("hpa", 7.68), ("sdot4", 30.72), ("hbm", 1024)):
            d = analyze(fixture(gpus=1, mode=mode))["devices"][0]
            self.assertAlmostEqual(d["conditional_issue_or_HBM_wire_model_at_sampled_clocks"]["median"], value)

    def test_no_marketing_clock_fallback(self):
        r = analyze(fixture(clock=False))
        self.assertTrue(r["missing_same_window_clock_samples"])
        self.assertIsNone(r["devices"][0]["conditional_issue_or_HBM_wire_model_at_sampled_clocks"])

    def test_incomplete_bad_identity_oracle_and_counts(self):
        good = fixture()
        for mutate in (
            lambda x: x.pop(),
            lambda x: x.append({"kind": "complete", "exact": False}),
            lambda x: x[1].update(work_units_per_sample=1),
            lambda x: x[2].update(different_words=1),
            lambda x: x[3].update(bdf=x[1]["bdf"]),
            lambda x: x.append(copy.deepcopy(x[-2])),
        ):
            rows = copy.deepcopy(good)
            mutate(rows)
            with self.assertRaises(ValueError):
                analyze(rows)


if __name__ == "__main__":
    unittest.main()
