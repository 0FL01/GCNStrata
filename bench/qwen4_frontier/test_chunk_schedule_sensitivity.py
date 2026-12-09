#!/usr/bin/env python3
"""CPU arithmetic/DAG checks; actual-trace calibration is a separate invocation."""
import argparse
import copy
import itertools
from pathlib import Path
import unittest

import chunk_schedule_sensitivity as c

MODEL = None


def sample(sizes=(4,4,3), callback=0):
    chunks, pos = [], 0
    for t in sizes:
        chunks.append({"pos":pos,"rows":t});pos+=t
    n=len(sizes)
    return {"top":{"rows":pos},"chunks":[copy.deepcopy(chunks) for _ in range(4)],
            "service":[list(sizes) for _ in range(4)],"returns":[[0]*n for _ in range(4)],
            "prejoin":[[0]*n for _ in range(3)],"get_delay":[[0]*n for _ in range(3)],
            "end_delay":[[0]*n for _ in range(3)],"launch":[[0]*n for _ in range(3)],
            "callback":[callback]*n,"before_callback":[0]*n,"after_callback":[0]*n,
            "first":0,"root_gap":[0]*n,"tail":0}


class Checks(unittest.TestCase):
    def test_homogeneous_max_chunk_lower_bound_and_unblocked_equality(self):
        for sizes in itertools.permutations((1,2,4)):
            p=sample(sizes)
            ideal=sum(sizes)+3*max(sizes)
            self.assertAlmostEqual(c.replay(MODEL,p,len(sizes))["wall_ms"]*1000,ideal)
            for credit in (1,2):
                # Runtime backpressure may retain a whole owner job until its
                # successor returns; finite capacity can add blocking.
                self.assertGreaterEqual(c.replay(MODEL,p,credit)["wall_ms"]*1000,ideal)

    def test_prefix_split_cannot_remove_bulk_penalty(self):
        for sizes in ((4,4,4,3),(2,2,4,4,3),(1,1,2,4,4,3)):
            self.assertEqual(c.replay(MODEL,sample(sizes))["wall_ms"],.027)

    def test_same_owner_waits_for_callback_even_with_unbounded_credit(self):
        p=sample((4,4,4,3),callback=20)
        result=c.replay(MODEL,p,100)
        for j in range(1,4):
            self.assertGreaterEqual(result["start"][f"work:3:{j:03}"],result["end"][f"end:3:{j-1:03}"])
        self.assertGreaterEqual(result["wall_ms"]*1000,sum(p["callback"])+sum(p["service"][3]))

    def test_zero_fixed_cost_preserves_position_integrals(self):
        p=sample((4,4,3),callback=2)
        p["service"][0]=[8,20,21]
        q,fixed=c.resegment(p,[1,3,2,2,3],0)
        self.assertEqual(fixed,[0]*4)
        self.assertEqual(q["service"][0],[2,6,10,10,21])
        for owner in range(4):self.assertAlmostEqual(sum(q["service"][owner]),sum(p["service"][owner]))
        self.assertAlmostEqual(sum(q["callback"]),sum(p["callback"]))

    def test_fixed_cost_charges_each_added_chunk(self):
        p=sample((4,4,3),callback=2)
        q,fixed=c.resegment(p,[1,3,2,2,3],1)
        for owner in range(4):
            self.assertAlmostEqual(sum(q["service"][owner])-sum(p["service"][owner]),2*fixed[owner]*1000)

    def test_original_partition_exact_for_all_sensitivities(self):
        p=sample((4096,4096,4095),callback=100)
        for ratio in (0,128,256,512,1024):
            q,_=c.resegment(p,[4096,4096,4095],ratio)
            self.assertAlmostEqual(c.replay(MODEL,q)["wall_ms"],c.replay(MODEL,p)["wall_ms"])

    def test_exact_64k_uniform_tail_and_prefix(self):
        sizes=c.intervals(65535,[],2560)
        self.assertEqual(sizes,[2560]*25+[1535])
        self.assertEqual(c.intervals(65535,[2560]*8,4096),[2560]*8+[4096]*10+[4095])

    def test_invalid_inputs_fail(self):
        for args in ((0,[],1),(1,[0],1),(3,[4],1),(3,[],0)):
            with self.assertRaises(ValueError):c.intervals(*args)
        for sizes in ([4,4,4],[4,7,0]):
            with self.assertRaises(ValueError):c.resegment(sample(),sizes,0)
        for ratio in (-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):c.resegment(sample(),[4,4,3],ratio)
        with self.assertRaises(ValueError):c.replay(MODEL,sample(),0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",required=True,type=Path)
    args,rest=parser.parse_known_args()
    MODEL=c.load_model(args.model)
    unittest.main(argv=[__file__]+rest)
