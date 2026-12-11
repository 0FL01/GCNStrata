#!/usr/bin/env python3
"""Meaningful CPU graph/ownership checks; no inference or device access."""
import unittest
import mtp_schedule_model as m


def example(n=4):
    rows = 4096
    return {"top": {"rows": n*rows},
            "chunks": [[{"pos": j*rows, "rows": rows} for j in range(n)] for _ in range(4)],
            "service": [[100.0]*n for _ in range(4)], "returns": [[0.0]*n for _ in range(4)],
            "prejoin": [[0.0]*n for _ in range(3)], "get_delay": [[0.0]*n for _ in range(3)],
            "end_delay": [[0.0]*n for _ in range(3)], "launch": [[0.0]*n for _ in range(3)],
            "callback": [20.0]*n, "before_callback": [0.0]*n, "after_callback": [0.0]*n,
            "first": 0.0, "root_gap": [0.0]*n, "tail": 0.0}


class Contract(unittest.TestCase):
    def test_known_pipeline_critical_path(self):
        p = example()
        self.assertEqual(m.replay(p, "sync")["wall_ms"], .780)
        self.assertEqual(m.replay(p, "erase")["wall_ms"], .700)
        independent = m.replay(p, "independent")
        self.assertEqual(independent["wall_ms"], .720)
        self.assertEqual(independent["final_mtp_drain_ms"], .020)
        self.assertEqual(m.replay(p, "owner3")["wall_ms"], .780)

    def test_same_device_cannot_overlap(self):
        p = example(8)
        p["callback"] = [170.0]*8
        r = m.replay(p, "owner3", slots=2)["internal"]
        intervals = [(r["start"][key], end) for key, end in r["end"].items()
                     if key.startswith("work:3:") or key.startswith("mtp:")]
        intervals.sort()
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])))

    def test_credit_lifetime_and_final_drain(self):
        p = example(8)
        p["callback"] = [170.0]*8
        for slots in (1, 2):
            result = m.replay(p, "independent", slots)
            r = result["internal"]
            for j in range(slots, 8):
                self.assertGreaterEqual(r["start"][f"snapshot:{j:03}"], r["end"][f"mtp:{j-slots:03}"])
            self.assertGreaterEqual(result["wall_ms"] * 1000, r["end"]["mtp:007"])

    def test_exact_skip_boundary(self):
        self.assertEqual(m.kept_suffix(4096, 0, 65536), (4096, 0))
        self.assertEqual(m.kept_suffix(4096, 28672, 65536), (4032, 64))
        self.assertEqual(m.kept_suffix(4095, 61440, 65536), (0, 4095))
        self.assertEqual(m.kept_suffix(2560, 0, 32768), (0, 2560))
        self.assertEqual(m.kept_suffix(7, 32702, 65536), (0, 7))

    def test_copy_accounting_includes_both_hbm_directions(self):
        p = example(4)
        result = m.replay(p, "independent", 2, local_logical_gb_s=758)
        r = result["internal"]
        expected = 2 * 4096 * 8192 * 4 / (758e9) * 1e6
        self.assertAlmostEqual(r["end"]["snapshot:000"]-r["start"]["snapshot:000"], expected)
        self.assertEqual(result["copied_bytes"], 4*4096*8192*4)
        self.assertEqual(m.replay(p)["device_snapshot_bytes"], 0)

    def test_ready_tie_and_zero_dependency_closure(self):
        tasks = [m.Task("origin", 0, ()), m.Task("bridge", 0, (("origin", 0),)),
                 m.Task("main", 5, (("bridge", 0),), "gpu:0", 0),
                 m.Task("mtp", 5, (("origin", 0),), "gpu:0", 1)]
        r = m.schedule(tasks)
        self.assertEqual(r["start"]["main"], 0)
        self.assertEqual(r["start"]["mtp"], 5)

    def test_invalid_graphs_and_scope_fail(self):
        for tasks in ([m.Task("a", 1, (("a", 0),))],
                      [m.Task("a", 1, (("absent", 0),))],
                      [m.Task("a", -1, ())],
                      [m.Task("a", 0, ()), m.Task("a", 0, ())]):
            with self.assertRaises(ValueError):
                m.schedule(tasks)
        for options in ({"slots": 3}, {"mode": "fifth_gpu_claim"}, {"transfer_gib_s": -1},
                        {"transfer_gib_s": 5.7, "local_logical_gb_s": 758}):
            with self.assertRaises(ValueError):
                m.replay(example(), **options)


if __name__ == "__main__":
    unittest.main()
