#!/usr/bin/env python3
"""Pinned transforms and real guarded host flow; GPU arithmetic remains untested."""
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import prepare_q5down_tile_headers as build
from test_mmq_oracle import CUDA, BACKEND

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class Q5DownTiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = os.environ.get("QWEN4_MMQ_HEADER_SOURCE")
        if not source:
            raise unittest.SkipTest("set QWEN4_MMQ_HEADER_SOURCE to the pinned native MMQ headers")
        cls.data = {n: (Path(source)/n).read_bytes() for n in build.PINS}
        cls.bench = {n: (HERE/n).read_bytes() for n in build.BENCH_PINS}
        cls.tmp = tempfile.TemporaryDirectory(prefix="qwen4-q5down-cpu-")
        cls.p = Path(cls.tmp.name)
        # A failed early admission must not reach even this fake device query.
        cuda = CUDA.replace('std::strcpy(p->name,"CPU mock, not a GPU");return 0;',
            'std::fputs("MOCK_DEVICE_QUERY\\n",stderr);std::strcpy(p->name,"CPU mock, not a GPU");return 0;')
        (cls.p/"cuda_runtime.h").write_text(cuda)
        # The generic fault backend dereferences Product.tab for weight damage.
        # A bucket request carries its table separately; bind that first actual
        # pointer for the fault, without pretending to emulate a device kernel.
        backend = BACKEND.replace(
            "  Context c;c.run(r.product,nullptr);",
            "  auto p=r.product;WeightTab tab{};tab.p[0]=r.weights[0];p.tab=&tab;\n"
            "  Context c;c.run(p,nullptr);")
        if backend == BACKEND:
            raise AssertionError("bucket mock binding anchor changed")
        (cls.p/"backend.cpp").write_text(backend)
        cls.binaries = {}
        for variant in build.VARIANTS:
            generated, _ = build.transform(cls.data, cls.bench, variant)
            host = cls.p/(variant+".cpp")
            host.write_bytes(generated["q5down_probe.cpp"])
            binary = cls.p/variant
            dependency = cls.p/(variant+".d")
            command = ["g++", "-std=c++20", "-O0", "-Wall", "-Wextra", "-Werror",
                "-MMD", "-MF", str(dependency),
                "-DSTRATA_QWEN4_MMQ_BUCKET_PROBE=1", "-I", str(cls.p), "-I", str(ROOT/"include"),
                "-I", str(HERE), str(host), str(cls.p/"backend.cpp"), "-o", str(binary)]
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                raise AssertionError(result.stderr)
            # g++ processes both translation units; request the host dependency
            # closure separately so a generated relative include cannot silently
            # resolve against another checkout.
            dep = subprocess.run(command[:command.index(str(host))] + ["-MM", str(host)], text=True, capture_output=True)
            if dep.returncode:
                raise AssertionError(dep.stderr)
            resolved = {str(Path(n).resolve()) for n in dependency.read_text().replace("\\\n", " ").split()[1:]}
            expected = str(ROOT/"src/prefill/mmq_resident_sort.hpp")
            if expected not in resolved:
                raise AssertionError("generated host did not bind the intended resident-sort header")
            cls.binaries[variant] = binary
        cls.weights = cls.p/"weights.mock"
        cls.weights.write_bytes(bytes(65536))
        for tokens in (1, 3):
            (cls.p/f"capture{tokens}.mock").write_bytes(struct.pack("<3q", tokens, 2048, 8)
                + struct.pack("<"+"f"*(tokens*2048), *([1.]*(tokens*2048)))
                + struct.pack("<"+"i"*(tokens*8), *range(tokens*8)))

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def run_probe(self, variant="control", pair=(12, 13), tokens=3, fault="none", env_delta=None):
        meta = self.p/"meta.txt"
        meta.write_text(f"QWEN4_MMQ_META_V1\n{pair[0]} {pair[1]} 2048 512 256\n{self.weights}\n0 16384 32768\n")
        env = {k:v for k,v in os.environ.items() if not k.startswith(("STRATA_", "MMQ_MOCK_"))}
        env.update(STRATA_MMQ_QWEN4_RESIDENT="1", STRATA_MMQ_QWEN4_COMPACT="0",
            STRATA_MMQ_PROBE_DEFAULT_ONLY="1", STRATA_MMQ_PROBE_SCHEDULES="bucketed",
            STRATA_MMQ_PROBE_ORDERS="full", MMQ_MOCK_FAULT=fault)
        env.update(env_delta or {})
        r = subprocess.run([str(self.binaries[variant]), str(meta), str(self.p/f"capture{tokens}.mock"), "1"],
            text=True, capture_output=True, env=env)
        return r, [json.loads(line) for line in r.stdout.splitlines()]

    def test_only_one_config_changes_and_all_numeric_headers_exact(self):
        for variant, (height, threads) in build.VARIANTS.items():
            with self.subTest(variant=variant):
                generated, receipt = build.transform(self.data, self.bench, variant)
                for n in build.PINS:
                    if n != "mmq-config-gcn.cuh":
                        self.assertEqual(generated[n], self.data[n])
                original = self.data["mmq-config-gcn.cuh"].splitlines()
                candidate = generated["mmq-config-gcn.cuh"].splitlines()
                self.assertEqual(len(original), len(candidate))
                self.assertEqual(sum(a != b for a,b in zip(original, candidate)), int(variant != "control"))
                self.assertEqual(receipt["I"], height)
                self.assertEqual(receipt["threads"], threads)
                self.assertIn(b"if(type == GGML_TYPE_Q5_K && j == 64) { c.I = 128; c.nthreads = 512; }",
                    generated["q5down_bucketed.cu"])
                self.assertIn(b"p.w_rows == 2048 && p.w_cols == 512", generated["q5down_bucketed.cu"])

    def test_modified_or_incomplete_input_closure_rejected(self):
        for group in ("data", "bench"):
            original = getattr(self, group)
            for name in original:
                changed = dict(original)
                changed[name] += b"\n"
                with self.assertRaises(ValueError):
                    build.transform(changed if group == "data" else self.data,
                        changed if group == "bench" else self.bench, "i64w8")
            with self.assertRaises(ValueError):
                build.transform({} if group == "data" else self.data,
                    {} if group == "bench" else self.bench, "control")
        with self.assertRaises(ValueError):
            build.transform(self.data, self.bench, "unknown")
        with self.assertRaises(ValueError):
            build.once(b"xx", b"x", b"y")

    def test_three_real_host_flows_keep_guarded_reference_and_tail(self):
        for variant in build.VARIANTS:
            for pair in ((12, 13), (23, 13)):
                for tokens in (1, 3):
                    with self.subTest(variant=variant, pair=pair, tokens=tokens):
                        r, rows = self.run_probe(variant, pair, tokens)
                        self.assertEqual(r.returncode, 0, r.stderr)
                        self.assertEqual(len(rows), 1)
                        self.assertEqual(rows[0]["schedule"], "bucketed")
                        self.assertTrue(rows[0]["exact"])
                        self.assertEqual(rows[0]["oracle"], "poisoned_replay_gu_down_v1")
                        self.assertEqual(rows[0]["timed_integrity"]["guard_allocations"], 13)
                        self.assertEqual(rows[0]["timed_integrity"]["guard_words_checked"], 1664)
                        self.assertEqual(rows[0]["replay_integrity"]["q8_guard_bytes_checked"], 36864)
                        self.assertIn("Q5DOWN_TILE variant="+variant, r.stderr)
                        self.assertIn("timed_memsets=0", r.stderr)

    def test_wrong_pair_and_execution_policy_stop_before_device(self):
        cases = [((13, 14), {}), ((12, 13), {"STRATA_MMQ_PROBE_SCHEDULES":"grouped"}),
            ((12, 13), {"STRATA_MMQ_PROBE_SCHEDULES":"grouped,bucketed"}),
            ((12, 13), {"STRATA_MMQ_PROBE_SCHEDULES":""}),
            ((12, 13), {"STRATA_MMQ_QWEN4_RESIDENT":"0"}),
            ((12, 13), {"STRATA_MMQ_QWEN4_COMPACT":"1"}),
            ((12, 13), {"STRATA_MMQ_PROBE_Q4K_I64":"1"}),
            ((12, 13), {"STRATA_MMQ_PROBE_Q4K_WAVE8":"1"})]
        for variant in build.VARIANTS:
            for pair, env in cases:
                with self.subTest(variant=variant, pair=pair, env=env):
                    r, rows = self.run_probe(variant, pair=pair, env_delta=env)
                    self.assertEqual(r.returncode, 1, r.stderr)
                    self.assertFalse(rows)
                    self.assertNotIn("MOCK_DEVICE_QUERY", r.stderr)

    def test_actual_host_oracle_keeps_failures_visible(self):
        for fault in ("skip_down", "skip_gu", "perturb_gu", "guard_after_gu", "guard_before_down",
                      "mutate_weights", "mutate_x", "q8_guard_timed_only"):
            r, rows = self.run_probe("i64w8", fault=fault)
            self.assertEqual(r.returncode, 2, (fault, r.stderr))
            self.assertFalse(rows[0]["exact"])
        for fault in ("bad_reference", "mutate_reference_x"):
            r, rows = self.run_probe("i64w4", fault=fault)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertFalse(rows)


if __name__ == "__main__":
    unittest.main()
