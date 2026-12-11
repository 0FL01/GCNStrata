#!/usr/bin/env python3
"""CPU-only packet/validator tests; no benchmark ELF or device is executed."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import wave8_trial as w


def synthetic_routes():
    # Parser/plan fixture only, never a hardware performance fixture.
    return [((t // 64) * 8 + k) % 256 for t in range(2560) for k in range(8)]


def valid_row(job):
    plan = copy.deepcopy(job["plan"])
    sizes = plan.pop("input_bytes")
    integrity = {"exact": True, "guard_allocations": 13, "guard_words_checked": 1664,
        "guard_different_words": 0, "q8_guard_bytes_checked": 36864, "q8_guard_different_bytes": 0,
        "input_bytes_checked": sum(sizes.values()), "input_different_bytes": 0, "input_hash": "fnv1a64",
        "inputs": [{"name": n, "bytes": sizes[n], "different_bytes": 0,
            "expected_hash": "1" * 16, "device_hash": "1" * 16} for n in w.INPUT_NAMES]}
    row = dict(plan, kind="MICRO", pair=[12, 13], oracle="poisoned_replay_gu_down_v1",
        integrity_oracle="device_canary_inputs_v1", reference_integrity_pass=True, exact=True,
        hint=plan["gu_hint"] if plan["gu_hint"] == plan["down_hint"] else -1,
        grid="bucketed_compact" if plan["schedule"] == "bucketed" else "group_rectangular",
        q4k_i64_requested=0, q4k_i64_applied_gu_groups=0, q4k_wave8_requested=job["wave8"],
        q4k_wave8_applied_gu_groups=plan["gu_selected_j_groups"].get("64", 0) if job["wave8"] else 0,
        different=0, nonfinite=0, timed_different=0, timed_nonfinite=0, down_poison_words=0,
        gu_different=0, gu_nonfinite=0, gu_poison_words=0, max_abs=0.0, gu_max_abs=0.0,
        chain_ms=1.0, samples_ms=[1.0] * job["samples"], iterations=job["samples"],
        timed_integrity=copy.deepcopy(integrity), replay_integrity=copy.deepcopy(integrity))
    return row


class TrialValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = w.arms(synthetic_routes())
        cls.candidate = next(j for j in cls.jobs if j["family"] == "primary_full" and j["wave8"])

    def test_bounded_matrix_and_fallback(self):
        self.assertEqual(len(self.jobs), 14)
        for order in ("full", "id"):
            self.assertEqual([j["wave8"] for j in self.jobs if j["family"] == "primary_" + order], [0, 1, 1, 0])
        for job in self.jobs:
            self.assertIs(w.validate_row(valid_row(job), job).__class__, dict)
        fallback = next(j for j in self.jobs if j["tag"] == "fallback16")
        self.assertEqual(valid_row(fallback)["q4k_wave8_applied_gu_groups"], 0)
        self.assertEqual(fallback["wave8"], 1)

    def test_unbound_paths_and_malformed_results_fail_descriptively(self):
        with self.assertRaisesRegex(w.Rejected, "explicit path"):
            w.checked_ref({"path": None, "sha256": "0" * 64})
        with self.assertRaisesRegex(w.Rejected, "must be an object"):
            w.validate_row([], self.candidate)
        row = valid_row(self.candidate)
        row["timed_integrity"]["inputs"][0] = "malformed input"
        with self.assertRaisesRegex(w.Rejected, "input readback set"):
            w.validate_row(row, self.candidate)

    def test_missing_or_old_oracles_and_word_faults_fail(self):
        for field in ("oracle", "integrity_oracle", "reference_integrity_pass", "gu_values", "values", "samples_ms"):
            row = valid_row(self.candidate)
            del row[field]
            with self.subTest(field=field), self.assertRaises(w.Rejected):
                w.validate_row(row, self.candidate)
        for field in ("different", "timed_different", "gu_different", "gu_nonfinite", "down_poison_words", "gu_poison_words"):
            row = valid_row(self.candidate)
            row[field] = 1
            with self.subTest(field=field), self.assertRaises(w.Rejected):
                w.validate_row(row, self.candidate)

    def test_integrity_coverage_and_damage_are_independent_gates(self):
        mutations = (("guard_words_checked", 0), ("guard_different_words", 1),
            ("q8_guard_bytes_checked", 0), ("q8_guard_different_bytes", 1),
            ("input_bytes_checked", 0), ("input_different_bytes", 1))
        for phase in ("timed_integrity", "replay_integrity"):
            for field, value in mutations:
                row = valid_row(self.candidate)
                row[phase][field] = value
                with self.subTest(phase=phase, field=field), self.assertRaises(w.Rejected):
                    w.validate_row(row, self.candidate)
        row = valid_row(self.candidate)
        row["timed_integrity"]["inputs"][0]["device_hash"] = "2" * 16
        with self.assertRaisesRegex(w.Rejected, "digest differs"):
            w.validate_row(row, self.candidate)

    def test_dispatch_must_match_actual_route_not_only_requested_flag(self):
        for field in ("q4k_wave8_applied_gu_groups", "gu_ctas", "gu_launches", "down_ctas"):
            row = valid_row(self.candidate)
            row[field] += 1
            with self.subTest(field=field), self.assertRaises(w.Rejected):
                w.validate_row(row, self.candidate)
        row = valid_row(self.candidate)
        row["q4k_wave8_applied_gu_groups"] = 0
        with self.assertRaises(w.Rejected):
            w.validate_row(row, self.candidate)
        fallback = next(j for j in self.jobs if j["tag"] == "fallback16")
        row = valid_row(fallback)
        row["q4k_wave8_applied_gu_groups"] = 1
        with self.assertRaises(w.Rejected):
            w.validate_row(row, fallback)

    def test_bucket_grid_and_launch_reduction_are_verified(self):
        job = next(j for j in self.jobs if j["binary_role"] == "bucket")
        row = valid_row(job)
        self.assertLessEqual(row["gu_ctas"], row["gu_rectangular_ctas"])
        row["gu_launches"] += 1
        with self.assertRaises(w.Rejected):
            w.validate_row(row, job)

    def test_raw_samples_and_strict_numeric_types(self):
        for sample in (float("nan"), float("inf"), 0.0, True):
            row = valid_row(self.candidate)
            row["samples_ms"][0] = sample
            with self.subTest(sample=sample), self.assertRaises(w.Rejected):
                w.validate_row(row, self.candidate)
        row = valid_row(self.candidate)
        row["chain_ms"] = 2.0
        with self.assertRaisesRegex(w.Rejected, "median"):
            w.validate_row(row, self.candidate)
        row = valid_row(self.candidate)
        row["gu_different"] = False
        with self.assertRaises(w.Rejected):
            w.validate_row(row, self.candidate)
        with self.assertRaises(w.Rejected):
            w.parse_json('{"exact":true,"exact":false}')
        with self.assertRaises(w.Rejected):
            w.parse_json('{"chain_ms":NaN}')

    def test_clean_environment_blocks_profiler_and_nested_visibility(self):
        resolved = w.clean_environment(3, {"PATH": "/usr/bin", "STRATA_MMQ_PROBE_Q4K_I64": "1"})
        self.assertEqual(resolved["STRATA_MMQ_PROBE_Q4K_I64"], "0")
        self.assertEqual(resolved["HIP_VISIBLE_DEVICES"], "3")
        for name in ("STRATA_MTP_PREFILL_PROFILE", "STRATA_NEW_CAPTURE", "ROCBLAS_LAYER",
                     "HIP_LAUNCH_BLOCKING", "HSA_TOOLS_LIB", "LD_PRELOAD", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            with self.subTest(name=name), self.assertRaises(w.Rejected):
                w.clean_environment(3, {name: "0"})


class BuildBindingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="wave8-bind-cpu-")
        self.folder = Path(self.temp.name)
        self.seed = {"required_source_files_sha256": {n: "a" * 64 for n in w.REQUIRED_SOURCE_FILES},
            "shadow_source_sha256": {"CPU fixture": "b" * 64}, "shadow_generated_sha256": {"CPU fixture": "c" * 64},
            "reference_wave8_code_object_sha256": "d" * 64}
        binary = self.folder / "probe.cpu_fixture"
        binary.write_bytes(b"\x7fELFCPU-only identity fixture, never executed")
        binary.chmod(0o700)
        self.ref = {"source_commit": "1" * 40, "elf": {"path": str(binary), "sha256": w.sha_file(binary)}}
        self.ref["source_manifest"] = self.document("source.json", {"source_commit": "1" * 40,
            "files": self.seed["required_source_files_sha256"]})
        self.resources = {"binary_sha256": self.ref["elf"]["sha256"], "kernels": [{"name": "q4k_j64_wave8",
            "symbol": "CPU_symbol", "wavefront_size": 64, "max_flat_workgroup_size": 512, "code_object_sha256": "d" * 64}]}
        self.ref["resources"] = self.document("resources.json", self.resources)
        self.ref["shadow_manifest"] = self.document("shadow.json", {"source_sha256": self.seed["shadow_source_sha256"],
            "generated_sha256": self.seed["shadow_generated_sha256"]})

    def tearDown(self):
        self.temp.cleanup()

    def document(self, name, value):
        path = self.folder / name
        path.write_text(json.dumps(value))
        return {"path": str(path), "sha256": w.sha_file(path)}

    def test_explicit_build_binding_and_binary_mutation(self):
        self.assertEqual(w.verify_build(self.seed, self.ref, "wave8")["source_commit"], "1" * 40)
        Path(self.ref["elf"]["path"]).write_bytes(b"\x7fELF changed CPU fixture")
        with self.assertRaisesRegex(w.Rejected, "identity mismatch"):
            w.verify_build(self.seed, self.ref, "wave8")

    def test_source_and_resource_binding_cannot_be_partial(self):
        for missing in ("source_commit", "source_manifest", "elf", "resources", "shadow_manifest"):
            ref = dict(self.ref)
            del ref[missing]
            with self.subTest(missing=missing), self.assertRaises(w.Rejected):
                w.verify_build(self.seed, ref, "wave8")
        ref = dict(self.ref, source_commit="2" * 40)
        with self.assertRaisesRegex(w.Rejected, "commit/manifest"):
            w.verify_build(self.seed, ref, "wave8")
        self.resources["binary_sha256"] = "e" * 64
        self.ref["resources"] = self.document("resources-bad.json", self.resources)
        with self.assertRaisesRegex(w.Rejected, "resource report/ELF"):
            w.verify_build(self.seed, self.ref, "wave8")

    def test_kernel_object_change_needs_bound_actual_body_evidence(self):
        self.resources["kernels"][0]["code_object_sha256"] = "e" * 64
        self.ref["resources"] = self.document("new-resources.json", self.resources)
        with self.assertRaisesRegex(w.Rejected, "body-equivalence"):
            w.verify_build(self.seed, self.ref, "wave8")
        proof = {"old_code_object_sha256": "d" * 64, "new_code_object_sha256": "e" * 64,
            "instruction_bytes_equal": True, "old_instruction_bytes_sha256": "f" * 64,
            "new_instruction_bytes_sha256": "f" * 64, "symbol": "CPU_symbol"}
        self.ref["body_equivalence"] = self.document("body.json", proof)
        w.verify_build(self.seed, self.ref, "wave8")
        proof["new_instruction_bytes_sha256"] = "a" * 64
        self.ref["body_equivalence"] = self.document("body-bad.json", proof)
        with self.assertRaisesRegex(w.Rejected, "instruction bytes"):
            w.verify_build(self.seed, self.ref, "wave8")


class FixtureValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="wave8-fixture-parser-cpu-")
        cls.folder = Path(cls.temp.name)
        cls.model = cls.folder / "weights.cpu_fixture"
        cls.model.write_bytes(b"GGUF CPU parser fixture; tensor-range hashes are mocked")
        cls.meta = cls.folder / "layer8.meta"
        cls.meta_text = "QWEN4_MMQ_META_V1\n12 13 2048 512 256\n" + str(cls.model) + "\n4453506176 4604501120 15425805440\n"
        cls.capture = cls.folder / "capture.cpu_fixture"
        cls.original_capture = struct.pack("<3q", 2560, 2048, 8) + struct.pack("<f", 1.0) * (2560 * 2048) + \
            struct.pack("<20480i", *synthetic_routes())
        cls.real_sha = staticmethod(w.sha_file)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.meta.write_text(self.meta_text)
        self.capture.write_bytes(self.original_capture)
        self.seed = {"manifest": {"path": str(self.meta), "sha256": self.real_sha(self.meta)},
            "capture": {"path": str(self.capture), "sha256": self.real_sha(self.capture)},
            "weights": {"path": str(self.model), "ranges": [
                {"name": "gate", "offset": 4453506176, "bytes": 150994944},
                {"name": "up", "offset": 4604501120, "bytes": 150994944},
                {"name": "down", "offset": 15425805440, "bytes": 184549376}]}}

    def read(self, expected=None, changed_range=False):
        def fake_ranges(path, offset=0, size=None):
            if size is None:
                return self.real_sha(path)
            return w.sha_bytes((str(offset) + ":" + str(size) + (":changed" if changed_range else "")).encode())
        with mock.patch.object(w, "file_stat", return_value={"size": 20_000_000_000, "mtime_ns": 0}), \
             mock.patch.object(w, "sha_file", side_effect=fake_ranges):
            return w.read_fixtures(self.seed, expected)

    def test_exact_parser_and_changed_native_range_are_checked(self):
        snapshot, routes = self.read()
        self.assertEqual(snapshot["capture_bytes"], 21053464)
        self.assertEqual(len(routes), 20480)
        with self.assertRaisesRegex(w.Rejected, "payload changed"):
            self.read(snapshot, changed_range=True)

    def test_capture_identity_and_trailing_payload_rejected(self):
        self.capture.write_bytes(self.original_capture + b"x")
        with self.assertRaisesRegex(w.Rejected, "identity mismatch"):
            self.read()
        self.seed["capture"]["sha256"] = self.real_sha(self.capture)
        with self.assertRaisesRegex(w.Rejected, "extent/trailing"):
            self.read()

    def test_nonfinite_activation_and_out_of_range_route_rejected(self):
        bad = bytearray(self.original_capture)
        bad[24:28] = struct.pack("<I", 0x7fc00000)
        self.capture.write_bytes(bad)
        self.seed["capture"]["sha256"] = self.real_sha(self.capture)
        with self.assertRaisesRegex(w.Rejected, "nonfinite"):
            self.read()
        bad = bytearray(self.original_capture)
        bad[-4:] = struct.pack("<i", 256)
        self.capture.write_bytes(bad)
        self.seed["capture"]["sha256"] = self.real_sha(self.capture)
        with self.assertRaisesRegex(w.Rejected, "route outside"):
            self.read()

    def test_native_offsets_and_bounded_hash_reader(self):
        self.meta.write_text(self.meta_text.replace("4453506176", "4453506177"))
        self.seed["manifest"]["sha256"] = self.real_sha(self.meta)
        with self.assertRaisesRegex(w.Rejected, "offsets changed"):
            self.read()
        small = self.folder / "small.range"
        small.write_bytes(b"0123456789")
        self.assertEqual(self.real_sha(small, 2, 4), w.sha_bytes(b"2345"))
        with self.assertRaisesRegex(w.Rejected, "truncated pinned range"):
            self.real_sha(small, 8, 3)


class DriverFlowTest(unittest.TestCase):
    def packet(self):
        return {"device": 0, "jobs": w.arms(synthetic_routes()),
            "seed": {"manifest": {"path": "/CPU-only/manifest"}, "capture": {"path": "/CPU-only/capture"}},
            "build_refs": {r: {"elf": {"path": "/CPU-only/never-executed"}} for r in ("wave8", "bucket")}}

    def exercise(self, fail_at=None, post_mutation=False):
        packet, calls = self.packet(), []
        def fake_process(command, **kwargs):
            job = packet["jobs"][len(calls)]
            calls.append(command)
            row = valid_row(job)
            if len(calls) - 1 == fail_at:
                row["timed_integrity"]["inputs"][0]["different_bytes"] = 1
            kwargs["stdout"].write(json.dumps(row) + "\n")
            return SimpleNamespace(returncode=0)
        with tempfile.TemporaryDirectory(prefix="wave8-driver-cpu-") as folder:
            output = Path(folder) / "result"
            with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(w, "checked_ref", return_value=Path("/CPU-only/never-executed")), \
                 mock.patch.object(w, "verify_packet") as verify, mock.patch.object(w.subprocess, "run", side_effect=fake_process), \
                 contextlib.redirect_stdout(io.StringIO()):
                if post_mutation:
                    verify.side_effect = [({}, {}), w.Rejected("fixture mutated"), w.Rejected("fixture mutated")]
                else:
                    verify.return_value = ({}, {})
                if fail_at is None and not post_mutation:
                    result = w.run(packet, output)
                    self.assertEqual(result["status"], "PASS")
                else:
                    with self.assertRaises(w.Rejected):
                        w.run(packet, output)
                summary = json.loads((output / "summary.json").read_text())
                return calls, summary

    def test_all_fourteen_fake_processes_and_abba_accounting(self):
        calls, summary = self.exercise()
        self.assertEqual(len(calls), 14)
        self.assertEqual(summary["completed_jobs"], 14)
        self.assertFalse(summary["E2E_claim"])

    def test_first_failed_oracle_stops_further_processes(self):
        calls, summary = self.exercise(fail_at=2)
        self.assertEqual(len(calls), 3)
        self.assertEqual(summary["completed_jobs"], 2)
        self.assertEqual(summary["status"], "FAIL")

    def test_postflight_input_mutation_prevents_acceptance(self):
        calls, summary = self.exercise(post_mutation=True)
        self.assertEqual(len(calls), 14)
        self.assertEqual(summary["status"], "FAIL")
        self.assertIn("fixture mutated", summary["postflight_failure"])


class RetainedActualRoutingTest(unittest.TestCase):
    def test_actual_layer8_route_plan_matches_retained_receipt(self):
        path = os.environ.get("QWEN4_WAVE8_ROUTE_FILE")
        if not path:
            self.skipTest("set QWEN4_WAVE8_ROUTE_FILE to the retained 80-KiB actual routing tail")
        blob = Path(path).read_bytes()
        self.assertEqual(w.sha_bytes(blob), "e28e9e636e6dbfe13ddfc170c315fa0c39d8b9cc79855d8e88a9b7ceec0956c7")
        routes = list(struct.unpack("<20480i", blob))
        expected = {"id": (14, 16288, 33088), "full": (6, 5920, 12608)}
        for order, (j64, gu_ctas, down_ctas) in expected.items():
            plan = w.dispatch_plan(routes, 2560, order)
            self.assertEqual(plan["active_experts"], 230)
            self.assertEqual(plan["gu_selected_j_groups"]["64"], j64)
            self.assertEqual((plan["gu_ctas"], plan["down_ctas"]), (gu_ctas, down_ctas))
        bucket = w.dispatch_plan(routes, 2560, "full", schedule="bucketed")
        self.assertEqual((bucket["gu_ctas"], bucket["down_ctas"]), (4312, 9392))
        self.assertEqual((bucket["gu_launches"], bucket["down_launches"]), (6, 6))
        self.assertEqual(len(w.arms(routes)), 14)


if __name__ == "__main__":
    unittest.main()
