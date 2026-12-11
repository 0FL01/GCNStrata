#!/usr/bin/env python3
"""CPU source/mapping/bounds evidence for one Q4_K I128/J64 thread partition.

Set QWEN4_MMQ_SOURCE to the retained, pinned ggml-cuda header directory to run
the real generator tests. No HIP compiler, GPU, runtime service or model is used.
The symbolic traces prove operand/order mapping, not compiled FP32 bit parity.
"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import prepare_wave8_headers as shadow

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
I, J, WARP, K, QK = 128, 64, 64, 2048, 256
Y_WORDS, Q8_BYTES, GUARD_BLOCKS = 36, 144, 128


def pad(n, unit):
    return (n + unit - 1) // unit * unit


def writeback(nwarps, left=J):
    """Output coordinates to (thread, accumulator slot), with the actual mask."""
    outputs = {}
    for ty in range(nwarps):
        for tx in range(WARP):
            for j0 in range(0, J, nwarps):
                j = j0 + ty
                if j >= left:
                    break
                for i0 in range(0, I, WARP):
                    coord = (i0 + tx, j)
                    if coord in outputs:
                        raise AssertionError("duplicate output owner")
                    outputs[coord] = (ty * WARP + tx, j0 // nwarps * 2 + i0 // WARP)
    return outputs


def arithmetic_trace(nwarps):
    """Ordered source addresses of every unchanged low-level dot call.

    Coordinates are local to the current quant tile. kb0 and the Y plane are
    explicit so comparing an unordered multiset cannot hide a K-order change.
    The original vec_dot_q4_K_q8_1_impl_mmq body itself is byte-pinned.
    """
    per_slot = defaultdict(list)
    for kb0 in range(K // QK):
        for half, k00 in enumerate((0, 32)):
            for k01 in (0, 16):  # QR4_K * VDR_Q4_K_Q8_1_MMQ = 2 * 8
                for ty in range(nwarps):
                    for tx in range(WARP):
                        for j0 in range(0, J, nwarps):
                            j = j0 + ty
                            for i0 in range(0, I, WARP):
                                i = i0 + tx
                                slot = (ty * WARP + tx, j0 // nwarps * 2 + i0 // WARP)
                                k0 = k00 + k01
                                sc = 4 * (i * 4 + i // 8 + k0 // 32) + 2 * (k01 // 16)
                                per_slot[slot].append((kb0, half, k01,
                                    i * 33 + k0 // 2, j * Y_WORDS + 4 + k01,
                                    sc, sc + 8, i, j * Y_WORDS + k01 // 8))
    return {coord: tuple(per_slot[slot]) for coord, slot in writeback(nwarps).items()}


def loader_writes(nwarps):
    """Destination -> original source-coordinate multiset for the DP4A loader."""
    writes = {name: defaultdict(list) for name in ("qs", "dm", "sc")}
    for ty in range(nwarps):
        for tx in range(WARP):
            for i0 in range(0, I, 2 * nwarps):
                i, txi = i0 + ty * 2 + tx // 32, tx % 32
                writes["qs"][i * 33 + txi].append((i, txi))
            for i0 in range(0, I, nwarps * WARP):
                i = (i0 + ty * WARP + tx) % I
                writes["dm"][i].append((i,))
            for i0 in range(0, I, nwarps * 16):
                i, ksc = (i0 + ty * 16 + tx // 4) % I, tx % 4
                # QI4_K=32: ksc/(QI4_K/8) is always zero.
                writes["sc"][i * 4 + i // 8 + ksc].append((i, ksc))
    return writes


def contract_report():
    weight_ints = I * 32 + I + I + I * 4 + I // 8
    shared = {n: J * 4 + weight_ints * 4 + pad(J * Y_WORDS, n) * 4 for n in (256, 512)}
    return {"kind": "SYMBOLIC_Q4_K_I128_J64_WAVE8", "I": I, "J": J, "K": K,
        "outputs_per_CTA": I * J, "quant_blocks_per_output": K // QK,
        "ordered_low_level_calls_per_output": (K // QK) * 2 * 2,
        "accumulator_floats_per_thread": {"256": 32, "512": 16},
        "unique_qs_writes": I * 32, "unique_sc_writes": I * 4,
        "dm_identical_duplicate_writers": {"256": 2, "512": 4},
        "dynamic_LDS_bytes": {str(k): v for k, v in shared.items()},
        "padded_Y_words": {str(n): pad(J * Y_WORDS, n) for n in (256, 512)},
        "max_Y_overread_bytes": pad(J * Y_WORDS, 512) * 4 - Q8_BYTES,
        "existing_guard_bytes": GUARD_BLOCKS * Q8_BYTES,
        "device_parity": False, "HIP_compile": False, "performance_measurement": False}


class MappingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock, cls.wave8 = arithmetic_trace(4), arithmetic_trace(8)

    def test_output_order_and_operand_mapping(self):
        self.assertEqual(len(self.stock), 8192)
        self.assertEqual(self.stock, self.wave8)
        self.assertTrue(all(len(trace) == 32 for trace in self.stock.values()))
        for nwarps, expected in ((4, 32), (8, 16)):
            ownership = Counter(t for t, _ in writeback(nwarps).values())
            self.assertEqual(len(ownership), nwarps * WARP)
            self.assertEqual(set(ownership.values()), {expected})

    def test_partial_writeback_all_64_tails(self):
        for left in range(1, J + 1):
            a, b = writeback(4, left), writeback(8, left)
            expected = {(i, j) for i in range(I) for j in range(left)}
            self.assertEqual(set(a), expected)
            self.assertEqual(set(b), expected)
            self.assertEqual(len(set(b.values())), I * left)

    def test_proof_distinguishes_order_or_address_mutation(self):
        mutated = dict(self.wave8)
        coordinate = (0, 0)
        mutated[coordinate] = tuple(reversed(mutated[coordinate]))
        self.assertNotEqual(mutated, self.stock)
        mutated = dict(self.wave8)
        trace = list(mutated[coordinate])
        first = list(trace[0])
        first[3] += 1
        trace[0] = tuple(first)
        mutated[coordinate] = tuple(trace)
        self.assertNotEqual(mutated, self.stock)

    def test_weight_loader_sources_and_destinations(self):
        a, b = loader_writes(4), loader_writes(8)
        for name, count in (("qs", 4096), ("sc", 512)):
            self.assertEqual(dict(a[name]), dict(b[name]))
            self.assertEqual(len(b[name]), count)
            self.assertTrue(all(len(v) == 1 for v in b[name].values()))
        self.assertEqual(set(a["dm"]), set(range(I)))
        self.assertEqual(set(a["dm"]), set(b["dm"]))
        for row in range(I):
            self.assertEqual(a["dm"][row], [(row,)] * 2)
            self.assertEqual(b["dm"][row], [(row,)] * 4)

    def test_padded_y_loads_consumption_and_allocation_bound(self):
        # Every real Y word is read; the extra 256 padding words are not used
        # by the dot routine. Q8 data = words4..35; DS = words0..3 per row.
        consumed = {j * Y_WORDS + 4 + k01 + u
            for j in range(J) for k01 in (0, 16) for u in range(16)}
        consumed |= {j * Y_WORDS + k01 // 8 + h
            for j in range(J) for k01 in (0, 16) for h in (0, 1)}
        self.assertEqual(consumed, set(range(J * Y_WORDS)))
        for threads in (256, 512):
            loaded = [l0 + lane for l0 in range(0, J * Y_WORDS, threads) for lane in range(threads)]
            self.assertEqual(loaded, list(range(pad(J * Y_WORDS, threads))))
            self.assertLess(max(consumed), len(loaded))
        maximum = 0
        for rows in (1, 8, 24, 264, 2056, 20480, 65536):
            matrix_bytes = rows * (K // 128) * Q8_BYTES
            for left in range(1, min(rows, J) + 1):
                start = rows - left
                for kb0 in range(K // QK):
                    for half in (0, 1):
                        end = ((2 * kb0 + half) * rows + start) * Q8_BYTES + pad(J * Y_WORDS, 512) * 4
                        excess = max(0, end - matrix_bytes)
                        self.assertLessEqual(excess, GUARD_BLOCKS * Q8_BYTES)
                        maximum = max(maximum, excess)
        self.assertEqual(maximum, 10096)
        allocator = (ROOT / "src/prefill/moe_mmq.cu").read_text()
        self.assertIn("+ 128 * sizeof(block_q8_1_mmq)", allocator)
        probe = (HERE / "mmq_real_probe.cpp").read_text()
        self.assertIn("xq=alloc<uint8_t>(mmq::q8_bytes(rows,d.n))", probe)

    def test_dynamic_shared_layout(self):
        report = contract_report()
        self.assertEqual(report["dynamic_LDS_bytes"], {"256": 28992, "512": 30016})
        self.assertEqual(report["padded_Y_words"], {"256": 2304, "512": 2560})
        self.assertLessEqual(2 * report["dynamic_LDS_bytes"]["512"], 65536)


class RealPinnedHeadersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        location = os.environ.get("QWEN4_MMQ_SOURCE")
        if not location:
            raise unittest.SkipTest("QWEN4_MMQ_SOURCE is required for actual pinned-header checks")
        cls.source = Path(location).resolve()
        cls.data = {name: (cls.source / name).read_bytes() for name in shadow.PINS}
        if {name: shadow.sha(blob) for name, blob in cls.data.items()} != shadow.PINS:
            raise AssertionError("Test source is not the real pinned MMQ bundle")

    def generate(self, source, output):
        return subprocess.run([sys.executable, str(HERE / "prepare_wave8_headers.py"),
            "--source", str(source), "--output", str(output)], text=True, capture_output=True)

    def test_real_headers_single_edit_and_source_immutable(self):
        with tempfile.TemporaryDirectory(prefix="qwen4-wave8-pins-") as folder:
            output = Path(folder) / "shadow"
            result = self.generate(self.source, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = json.loads(result.stdout)
            self.assertEqual(receipt["source_sha256"], shadow.PINS)
            for name, before in self.data.items():
                candidate = (output / name).read_bytes()
                if name == "mmq-config-gcn.cuh":
                    self.assertEqual(candidate.count(shadow.NEW), 1)
                    self.assertEqual(candidate.replace(shadow.NEW, shadow.OLD, 1), before)
                else:
                    self.assertEqual(candidate, before)
                self.assertEqual((self.source / name).read_bytes(), before)

    def test_each_pinned_header_drift_rejected_before_output(self):
        for corrupt in shadow.PINS:
            with self.subTest(header=corrupt), tempfile.TemporaryDirectory(prefix="qwen4-wave8-drift-") as folder:
                source, output = Path(folder) / "source", Path(folder) / "shadow"
                source.mkdir()
                for name, blob in self.data.items():
                    (source / name).write_bytes(blob + (b"\n// drift\n" if name == corrupt else b""))
                result = self.generate(source, output)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Pinned MMQ source mismatch", result.stderr)
                self.assertFalse(output.exists())

    def test_source_overlap_rejected_without_mutation(self):
        for output in (self.source, self.source / "shadow", self.source.parent):
            with self.subTest(output=str(output)):
                result = self.generate(self.source, output)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("must be separate", result.stderr)
        self.assertEqual({name: (self.source / name).read_bytes() for name in self.data}, self.data)


if __name__ == "__main__":
    unittest.main()
