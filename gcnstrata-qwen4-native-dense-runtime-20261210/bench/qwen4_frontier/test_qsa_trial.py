#!/usr/bin/env python3
"""CPU glue/admission/lifecycle tests. All Docker/native/probe execution is mocked."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location("qsa_trial_test", Path(__file__).with_name("qsa_trial.py"))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def config():
    return {"env": {"STRATA_PATTN_GFX906": "1", "STRATA_QWEN4_MTP_PREFILL8": "1"},
            "args": ["--prefill-pipe", "512", "--prompt-cache", "0", "--kv", "int8", "--kv-resident", "0"]}


def make_header(n=32768):
    t, pos = (2560, 28160) if n == 32768 else (4096, 57344)
    b = p.budget.experiment(t, 4096)
    count = b["replay_queries"]
    pages = (pos+count+3)//4
    pooled = (pos+count)//4+1
    payload = (count*16 + pages*4 + count*4096*4 + count*2051*4 +
               2*pages*8*256 + 2*pages*8*8 + count*512*4 + pooled*128*4 + 128*4 + count*4096*4)
    arena = p.budget.arena(4096)
    h = dict.fromkeys(p.FIELDS, 0)
    h.update(magic=0x314E545441503451, version=1, header_bytes=216, layer=39, device=3,
             source_tokens=t, queries=count, position=pos, capacity=350000,
             logical_pages=pages, physical_pages=pages, max_blocks=87502, pooled_rows=pooled,
             source_scratch_floats=p.budget.STOCK_FLOATS, available_scratch_floats=arena["available_tail_bytes"]//4,
             region_bytes=arena["region_bytes"], scratch_offset=arena["scratch_offset"], source_batch=b["stock_batch"],
             payload_bytes=payload, payload_fnv64=1234, n_head=16, n_kv_head=2, head_dim=256,
             page_size=4, cap=2051, step_count=4, allocation_tokens=4096)
    return h


def fixture_row(h):
    return {"kind": "fixture", "version": 1, "payload_fnv64": f"{h['payload_fnv64']:016x}",
            "layer": h["layer"], "captured_device": h["device"], "position": h["position"],
            "source_tokens": h["source_tokens"], "allocation_tokens": h["allocation_tokens"],
            "queries": h["queries"], "stock_batch": h["source_batch"],
            "stock_scratch_bytes": 4*h["source_scratch_floats"], "wide_scratch_bytes": h["queries"]*p.budget.PER_QUERY*4,
            "region_bytes": h["region_bytes"], "scratch_offset": h["scratch_offset"],
            "available_tail_bytes": 4*h["available_scratch_floats"], "wide_fits_tail": True, "host_fixture_pass": True}


def micro_rows(h, reps=6, rounds=2):
    result = [fixture_row(h), {"kind": "device", "ordinal": 3, "arch": "gfx906:sramecc+:xnack-",
                              "cu": 60, "wave": 64, "reps": reps, "rounds": rounds}]
    def oracle(arm, phase):
        return {"kind": "oracle", "arm": arm, "phase": phase, "words": h["queries"]*4096,
                "different": 0, "nonfinite": 0, "guards_pass": True}
    for arm in ("stock", "wide4"):
        result.append(oracle(arm, "pre"))
    for r in range(rounds):
        for order, arm in enumerate(("stock", "wide4") if r%2 == 0 else ("wide4", "stock")):
            batch, batches = (h["source_batch"], 4) if arm == "stock" else (h["queries"], 1)
            result.append({"kind": "clean_attention", "arm": arm, "round": r, "order": order,
                           "queries": h["queries"], "batch": batch, "batches": batches,
                           "kernel_launches": 2*batches, "gpu_stream_ms": 10. if arm == "stock" else 8.,
                           "host_span_ms": 11. if arm == "stock" else 9., "reps": reps})
            result += [oracle(arm, "timed"), oracle(arm, "post")]
    for arm in ("stock", "wide4"):
        batch, events = (h["source_batch"], 12) if arm == "stock" else (h["queries"], 3)
        result.append({"kind": "diagnostic_parts", "arm": arm, "score_stream_ms": 3., "value_stream_ms": 5.,
                       "batch": batch, "score_cta_per_full_batch": batch*66,
                       "value_cta_per_full_batch": batch*2, "observer_events": events})
        result.append(oracle(arm, "diagnostic_parts"))
    result.append({"kind": "result", "pass": True, "fullword_capture_oracle": True, "poisoned_replays": True,
                   "input_bytes_unchanged": True, "guards_pass": True, "runtime_arena_modified": False})
    return result


def write_sparse_fixture(directory, h):
    # Header/extent fixture only. The real C++ content validator is mocked in
    # these orchestration tests; test_pattn_probe.py exercises that validator.
    path = directory / f"qsa_l39_p{h['position']}_t{h['source_tokens']}_q{h['queries']}.bin"
    with path.open("xb") as out:
        out.write(struct.pack("<27Q", *(h[k] for k in p.FIELDS)))
        out.truncate(216+h["payload_bytes"])
    path.chmod(0o644)
    return path


def capture_marker(path, h):
    mapping = {"layer": "layer", "device": "device", "pos": "position", "source_T": "source_tokens",
               "allocation_T": "allocation_tokens", "queries": "queries", "batch": "source_batch",
               "region_bytes": "region_bytes", "scratch_offset": "scratch_offset", "payload_bytes": "payload_bytes"}
    values = {k: h[v] for k, v in mapping.items()}
    values.update(scratch_bytes=h["source_scratch_floats"]*4,
                  available_tail_bytes=h["available_scratch_floats"]*4, file=p.CAPTURE_ROOT+"/"+path.name)
    return "QSA_CAPTURE "+" ".join(f"{k}={v}" for k, v in values.items())+"\n"


def row(n):
    states = []
    for i in range(4):
        owner = dict(owner=str(i), device=str(i), layers=f"{i*10}:{i*10+10}",
                     qsa=str((2, 3, 2, 3)[i]), gdn_rows=str((8, 7, 8, 7)[i]), block_pos="a", residual="b")
        state = {k: "a"*16 for k in p.q.COMMITTED+p.q.RAW_STATE}
        state.update(L=str(n+1), mtp="b"*16 if i == 3 else p.mtp.FNV_EMPTY)
        states.append(dict(owner=owner, state=state))
    return dict(case="cold/"+str(n), n=n, cap=32, prompt=n, generated=2, tokens=[1, 2], finish="eos", reused=0,
                read_n=n, accept=1, offered=2, input_sha256=p.q.ids_sha([7]*n), output_sha256="e"*64,
                states=states, pp_ms=1., progress=[], done="", stderr_summary=f"strata serve: prompt {n} tokens = fixture\n")


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="qsa-trial-host-")
        self.d = Path(self.tmp.name)
        self.model = self.d/"model"; self.model.mkdir()
        self.files = {}
        for key, source in (("control", "a"), ("candidate", "b"), ("probe", "b")):
            binary = self.d/key
            binary.write_bytes(("not executed "+key).encode())
            self.files[key] = {"binary": str(binary), "source_commit": source*40, "elf_sha256": p.q.sha(binary)}
        self.plan = {"schema": 1, "layer": 39, "cap": 32, **self.files,
                     "cases": [{"tokens": 32768, "position_min": 28000, "source_tokens": 2560},
                               {"tokens": 65536, "position_min": 57344, "source_tokens": 4096}]}
        self.config = self.d/"config.json"; self.config.write_text(json.dumps(config()))
        self.plan_path = self.d/"plan.json"; self.plan_path.write_text(json.dumps(self.plan))
        self.inputs = self.d/"inputs.json"
        self.inputs.write_text(json.dumps({str(n): {"ids": [7]*n, "sha256": p.q.ids_sha([7]*n)} for n in (32768, 65536)}))
        self.args = SimpleNamespace(config=str(self.config), config_sha256=p.q.sha(self.config), fixtures=str(self.inputs),
                                    plan=str(self.plan_path), out=str(self.d/"acquired"), mount=[str(self.model)])
        self.name = "qwen4-prefill-frontier-123"
        self.environment = mock.patch.dict(os.environ, {"QWEN4_LAB_NAME": self.name})
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.tmp.cleanup()

    def test_configuration_and_plan_admission(self):
        env, args = p.resolve_config(config())
        self.assertEqual(p.arg(args, "--prompt-cache"), "4")
        self.assertEqual(p.arg(args, "--prefill-pipe"), "512")
        self.assertTrue(all(env[k] == v for k, v in p.q.STATE_ENV.items()))
        p.validate_plan(self.plan)
        for changes in ({"STRATA_Q4_QSA_CAPTURE_DIR": "/elsewhere"}, {"STRATA_STATE_HASH": "1"},
                        {"STRATA_PF_PAD": "1"}, {"STRATA_PATTN_GFX906": "0"}):
            c = config(); c["env"].update(changes)
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                p.resolve_config(c)
        for field, value in (("layer", 7), ("cap", 4096)):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                p.validate_plan(dict(self.plan, **{field: value}))
        changed = copy.deepcopy(self.plan); changed["probe"]["source_commit"] = "c"*40
        with self.assertRaisesRegex(RuntimeError, "source differs"):
            p.validate_plan(changed)

    def test_actual_liveness_bounds_are_numeric_and_nonoverlapping(self):
        for n in (32768, 65536):
            h = make_header(n)
            bounds = p.live_ranges(h)
            self.assertEqual(bounds["safe_begin"], 452461056)
            self.assertEqual(bounds["safe_end_exclusive"], 623829760)
            self.assertLess(bounds["required_wide_end_exclusive"], bounds["safe_end_exclusive"])
            self.assertTrue(all(x["payload_end"] <= bounds["safe_begin"]-256 for x in bounds["live_qsa_prefix"]))
        for key, value in (("region_bytes", 623830017), ("scratch_offset", 452461312),
                           ("available_scratch_floats", 0), ("queries", 100000)):
            h = make_header(); h[key] = value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                p.live_ranges(h)

    def test_header_native_marker_and_ownership(self):
        directory = self.d/"capture"; directory.mkdir(mode=0o700)
        h = make_header()
        path = write_sparse_fixture(directory, h)
        log = self.d/"native.log"; log.write_text(capture_marker(path, h))
        self.assertEqual(p.check_capture(path, self.plan["cases"][0], 39, log)[0], h)
        log.write_text(capture_marker(path, h)*2)
        with self.assertRaisesRegex(RuntimeError, "unique"):
            p.check_capture(path, self.plan["cases"][0], 39, log)
        path.chmod(0o600)
        with self.assertRaisesRegex(RuntimeError, "mode0644"):
            p.header(path)
        path.chmod(0o644)
        link = directory/"link"; link.symlink_to(path)
        with self.assertRaises(RuntimeError):
            p.header(link)
        hard = directory/"hard"; os.link(path, hard)
        with self.assertRaises(RuntimeError):
            p.header(path)

    def inspection(self, native, binary, capture):
        mounts = [{"Type": "bind", "Source": str(binary), "Destination": "/qualified-strata", "RW": False}]
        env = []
        if capture:
            mounts.append({"Type": "bind", "Source": str(capture), "Destination": p.CAPTURE_ROOT, "RW": True})
            env = [p.CAPTURE_ENV+"="+p.CAPTURE_ROOT]
        return [{"Id": "d"*64, "Name": "/"+native.name, "Image": p.q.IMAGE, "State": {"Running": True},
                 "Config": {"Image": p.q.IMAGE, "Entrypoint": ["/qualified-strata"], "Env": env,
                            "Labels": {"qwen4.qualification.owner": native.owner, "qwen4.prefill.frontier": "owned"}},
                 "Mounts": mounts}]

    def test_container_identity_and_single_writable_bind(self):
        native = SimpleNamespace(name=self.name, owner="e"*32)
        binary = Path(self.files["candidate"]["binary"])
        capture = self.d/"private"
        good = self.inspection(native, binary, capture)
        with mock.patch.object(p.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=json.dumps(good))):
            self.assertEqual(p.inspect_native(native, binary, capture)["container_id"], "d"*64)
        for fault in ("owner", "image", "rw", "capture", "paused"):
            bad = copy.deepcopy(good)
            if fault == "owner": bad[0]["Config"]["Labels"]["qwen4.qualification.owner"] = "foreign"
            elif fault == "image": bad[0]["Image"] = "foreign"
            elif fault == "rw": bad[0]["Mounts"][0]["RW"] = True
            elif fault == "capture": bad[0]["Mounts"][1]["Source"] = "/elsewhere"
            else: bad[0]["State"]["Paused"] = True
            with self.subTest(fault=fault), mock.patch.object(p.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=json.dumps(bad))):
                with self.assertRaises(RuntimeError):
                    p.inspect_native(native, binary, capture)

    def test_owned_timeout_targets_verified_container_id_only(self):
        owner = "e"*32
        native = SimpleNamespace(name=self.name, owner=owner)
        inspection = self.inspection(native, Path(self.files["probe"]["binary"]), None)
        timeout = subprocess.TimeoutExpired(["docker"], 1, output=b"partial", stderr=b"partial")
        with mock.patch.object(p.subprocess, "run", side_effect=[timeout,
             SimpleNamespace(returncode=0, stdout=json.dumps(inspection)),
             SimpleNamespace(returncode=0)]) as call:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                p.owned_tool(["docker"], self.name, owner, self.d/"timeout", timeout=1)
            self.assertEqual(call.call_args_list[-1].args[0], ["docker", "stop", "--time", "10", "d"*64])
        inspection[0]["Config"]["Labels"]["qwen4.qualification.owner"] = "foreign"
        with mock.patch.object(p.subprocess, "run", side_effect=[timeout,
             SimpleNamespace(returncode=0, stdout=json.dumps(inspection))]) as call:
            with self.assertRaisesRegex(RuntimeError, "owner mismatch"):
                p.owned_tool(["docker"], self.name, owner, self.d/"foreign", timeout=1)
            self.assertEqual(call.call_count, 2)

    def test_probe_skip_is_failure(self):
        with mock.patch.object(p.subprocess, "run", return_value=SimpleNamespace(returncode=77, stdout="", stderr="skip")):
            with self.assertRaisesRegex(RuntimeError, "failed or skipped"):
                p.owned_tool(["docker"], self.name, "e"*32, self.d/"skip")

    def test_micro_requires_exact_oracle_dispatch_and_abba(self):
        h = make_header()
        rows = micro_rows(h)
        value = p.validate_micro(rows, h, 6, 2)
        self.assertEqual(value["clean"]["gpu_stream_ms"]["component_speedup"], 1.25)
        for fault in ("bit", "nan", "missing", "arm", "dispatch", "order", "result", "input", "parts", "extra"):
            bad = copy.deepcopy(rows)
            oracle = next(r for r in bad if r["kind"] == "oracle")
            clean = next(r for r in bad if r["kind"] == "clean_attention")
            if fault == "bit": oracle["different"] = 1
            elif fault == "nan": oracle["nonfinite"] = 1
            elif fault == "missing": bad.remove(oracle)
            elif fault == "arm": oracle["arm"] = "wrong"
            elif fault == "dispatch": clean["kernel_launches"] = 1
            elif fault == "order": clean["order"] = 1
            elif fault == "result": bad[-1]["pass"] = False
            elif fault == "input": bad[-1]["input_bytes_unchanged"] = False
            elif fault == "parts": next(r for r in bad if r["kind"] == "diagnostic_parts")["value_stream_ms"] = float("nan")
            else: bad.insert(-1, {"kind": "unexpected"})
            with self.subTest(fault=fault), self.assertRaises(RuntimeError):
                p.validate_micro(bad, h, 6, 2)

    def run_acquisition_mock(self, bad_state=False, bad_mtp=False):
        parent = self
        lifecycle = []
        class Native:
            def __init__(self, cmd, name, owner, log, timeout):
                self.name, self.owner, self.log, self.cmd = name, owner, Path(log), cmd
                self.capture = any(x == p.CAPTURE_ENV+"="+p.CAPTURE_ROOT for x in cmd)
                self.info = {"context": "350000", "kv": "int8", "expert_slots": "10240",
                             "prefill_stages": "4", "prefill_pipe": "512"}
                self.log.write_text("")
                self.requests = 0
                lifecycle.append(("open", self.capture))
            def ready(self, timeout): pass
            def request(self, ids, cap, ckpt, pipe, case, state, timeout):
                parent.assertEqual((cap, ckpt, pipe, state), (32, 0, None, True))
                parent.assertEqual(ids, [7]*len(ids))
                result = row(len(ids))
                self.requests += 1
                # Model raw drafter state outside the current live frontier.
                # A second cold request has a different process history even
                # when output tokens and committed target state are identical.
                if self.requests > 1:
                    result["states"][3]["state"]["mtp"] = "c"*16
                if self.capture:
                    target = next(x for x in self.cmd if x.endswith(":"+p.CAPTURE_ROOT+":rw"))
                    directory = Path(target.split(":")[0])
                    h = make_header(len(ids))
                    path = write_sparse_fixture(directory, h)
                    self.log.write_text(capture_marker(path, h))
                    if bad_state: result["states"][3]["state"]["kv"] = "changed"
                    if bad_mtp: result["states"][3]["state"]["mtp"] = "changed"
                return result
            def close(self, successful):
                parent.assertEqual(self.requests, 1, "fresh process per matched request")
                lifecycle.append(("close", self.capture, successful))
        def cpu_tool(cmd, name, owner, out, timeout=240):
            parent.assertIn("--check-only", cmd)
            parent.assertNotIn("--device=/dev/kfd", cmd)
            path = Path(next(x for x in cmd if x.endswith(":/capture.bin:ro")).split(":")[0])
            rows = [fixture_row(p.header(path))]
            out.with_suffix(".stdout.private.log").write_text(json.dumps(rows[0])+"\n")
            out.with_suffix(".stderr.private.log").write_text("")
            return rows
        with mock.patch.object(p.q, "Native", Native), mock.patch.object(p, "inspect_native",
             side_effect=lambda n, b, c: {"container_id": "d"*64, "owner": n.owner, "image": p.q.IMAGE}), \
             mock.patch.object(p, "owned_tool", side_effect=cpu_tool):
            p.acquire(self.args)
        return lifecycle

    def test_acquisition_control_state_and_host_check_precede_pass(self):
        lifecycle = self.run_acquisition_mock()
        self.assertEqual(lifecycle, [("open", False), ("close", False, True), ("open", True),
                                    ("close", True, True)]*2)
        out = Path(self.args.out)
        packet = json.loads((out/"acquisition.private.json").read_text())
        self.assertEqual(packet["status"], "QSA_CAPTURE_STATE_PARITY_PASS")
        self.assertEqual(packet["identity"]["process_history"], p.PROCESS_HISTORY)
        self.assertEqual([a["name"] for a in packet["arms"]],
                         ["CONTROL_32768", "CAPTURE_32768", "CONTROL_65536", "CAPTURE_65536"])
        self.assertEqual([x["tokens"] for x in packet["captures"]], [32768, 65536])
        self.assertTrue(all(x["state_comparisons"][0]["committed_state_compared"] for x in packet["captures"]))
        self.assertEqual(stat_mode(out), 0o700)

    def test_owner_state_or_raw_mtp_difference_blocks_capture_pass(self):
        for fault in ("owner", "mtp"):
            self.args.out = str(self.d/("failed-"+fault))
            with self.subTest(fault=fault), self.assertRaises(RuntimeError):
                self.run_acquisition_mock(bad_state=fault == "owner", bad_mtp=fault == "mtp")
            self.assertFalse((Path(self.args.out)/"acquisition.private.json").exists())

    def test_complete_micro_and_changed_control_proof(self):
        self.run_acquisition_mock()
        acq = Path(self.args.out)/"acquisition.private.json"
        args = SimpleNamespace(acquisition=str(acq), acquisition_sha256=p.q.sha(acq),
                               out=str(self.d/"micro"), reps=6, rounds=2)
        def gpu_tool(cmd, name, owner, out, timeout=240):
            self.assertIn("--device=/dev/kfd", cmd)
            self.assertEqual(cmd[cmd.index("--device")+1], "3")
            path = Path(next(x for x in cmd if x.endswith(":/capture.bin:ro")).split(":")[0])
            rows = micro_rows(p.header(path))
            out.with_suffix(".stdout.private.log").write_text("".join(json.dumps(r)+"\n" for r in rows))
            out.with_suffix(".stderr.private.log").write_text("")
            return rows
        with mock.patch.object(p, "owned_tool", side_effect=gpu_tool) as calls:
            p.micro(args)
            self.assertEqual(calls.call_count, 2)
        result = json.loads((Path(args.out)/"micro.private.json").read_text())
        self.assertFalse(result["e2e_qualification"])
        for relative in ("CONTROL_32768/requests.private.json", "CONTROL_65536/requests.private.json",
                         "CAPTURE_32768/host-check.stdout.private.log"):
            proof = acq.parent/relative
            original = proof.read_bytes()
            proof.write_text("changed")
            args.out = str(self.d/"bad-micro")
            with self.subTest(proof=relative), mock.patch.object(p, "owned_tool") as calls:
                with self.assertRaisesRegex(RuntimeError, "proof changed"):
                    p.micro(args)
                calls.assert_not_called()
            proof.write_bytes(original)

    def test_micro_rejects_unmatched_process_history(self):
        self.run_acquisition_mock()
        acq = Path(self.args.out)/"acquisition.private.json"
        original = json.loads(acq.read_text())
        args = SimpleNamespace(acquisition=str(acq), acquisition_sha256="", out=str(self.d/"micro"), reps=6, rounds=2)
        for fault in ("missing", "second_request"):
            packet = copy.deepcopy(original)
            if fault == "missing":
                del packet["identity"]["process_history"]
            else:
                packet["arms"][2]["requests"].insert(0, copy.deepcopy(packet["arms"][0]["requests"][0]))
            acq.write_text(json.dumps(packet))
            args.acquisition_sha256 = p.q.sha(acq)
            with self.subTest(fault=fault), mock.patch.object(p, "owned_tool") as call:
                with self.assertRaisesRegex(RuntimeError, "history"):
                    p.micro(args)
                call.assert_not_called()


def stat_mode(path):
    return path.stat().st_mode & 0o777


if __name__ == "__main__":
    unittest.main(verbosity=2)
