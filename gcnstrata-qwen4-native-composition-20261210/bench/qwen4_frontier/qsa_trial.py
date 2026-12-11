#!/usr/bin/env python3
"""Private QSA acquisition and exact component replay inside an existing lease.

No service, lock, build, config-selection or publication actions. The owner
provides frozen native/probe binaries, actual native configuration and IDs.
Acquisition timings are diagnostic; micro timings are not E2E PP.
"""
from __future__ import annotations
import argparse
from collections import Counter
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import stat
import statistics
import struct
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


q = module("qsa_native_qualification", ROOT / "bench/results/2026-12-08-qwen4-prefill-frontier/qualify.py")
mtp = module("qsa_mtp_comparator", ROOT / "bench/qwen4_mtp_prefill_compare.py")
budget = module("qsa_scratch_budget", ROOT / "bench/qwen4_frontier/pattn_budget.py")
CAPTURE_ENV = "STRATA_Q4_QSA_CAPTURE_DIR"
CAPTURE_ROOT = "/strata-qsa-capture"
PROCESS_HISTORY = "fresh_process_one_cold_request_per_arm"
FIELDS = ("magic version header_bytes layer device source_tokens queries position capacity "
          "logical_pages physical_pages max_blocks pooled_rows source_scratch_floats "
          "available_scratch_floats region_bytes scratch_offset source_batch payload_bytes "
          "payload_fnv64 n_head n_kv_head head_dim page_size cap step_count allocation_tokens").split()
TOOLS = (__file__, q.__file__, mtp.__file__, budget.__file__)
need = q.need


def fresh(path):
    path.mkdir(mode=0o700)
    path.chmod(0o700)
    return path


def lease_name():
    value = os.environ.get("QWEN4_LAB_NAME", "")
    need(re.fullmatch(r"qwen4-prefill-frontier-[0-9]+", value), "admitted outer lease required")
    return value


def tool_hashes():
    return {str(Path(p).relative_to(ROOT)): q.sha(p) for p in TOOLS}


def pin_binary(binding):
    need(set(binding) == {"binary", "source_commit", "elf_sha256"}, "incomplete executable identity")
    need(re.fullmatch("[0-9a-f]{40}", binding["source_commit"]), "full source identity required")
    need(re.fullmatch("[0-9a-f]{64}", binding["elf_sha256"]), "full ELF identity required")
    path = Path(binding["binary"]).resolve()
    need(path.is_file() and ":" not in str(path), "invalid binary path")
    need(q.sha(path) == binding["elf_sha256"], "frozen ELF mismatch")
    return path


def arg(args, key):
    need(args.count(key) == 1, "expected exactly one argument " + key)
    i = args.index(key)
    need(i+1 < len(args), "missing argument value " + key)
    return args[i+1]


def resolve_config(cfg):
    need(set(cfg) >= {"env", "args"} and isinstance(cfg["env"], dict) and isinstance(cfg["args"], list),
         "native configuration shape")
    env = dict(cfg["env"])
    need(not (set(q.STATE_ENV) & env.keys()), "base config contains ambient state observers")
    need(not any(k.startswith("STRATA_Q4_QSA_CAPTURE") or k == "STRATA_MTP_HIDDEN_CAPTURE" for k in env),
         "capture settings must come only from the owned acquisition arm")
    need(all(re.fullmatch("[A-Za-z_][A-Za-z_0-9]*", k) for k in env), "invalid environment key")
    need(str(env.get("STRATA_PATTN_GFX906")) == "1", "qualified PATTN path must be enabled")
    need(str(env.get("STRATA_QWEN4_MTP_PREFILL8")) == "1", "retain qualified MTP8 policy")
    need(str(env.get("STRATA_PF_PAD", "0")) == "0", "source liveness envelope requires no row padding")
    need(arg(cfg["args"], "--prefill-pipe") == "512", "retain startup pipe512")
    need(arg(cfg["args"], "--prompt-cache") == "0", "bind the production cache0 configuration explicitly")
    need(arg(cfg["args"], "--kv-resident") == "0", "mode0 local KV is required")
    need(arg(cfg["args"], "--kv") == "int8", "INT8 KV is required")
    env.update(q.STATE_ENV)
    env["ROCR_VISIBLE_DEVICES"] = "0,1,2,3"
    return env, q.set_args(cfg["args"], q.CACHE_ARGS)


def validate_plan(plan):
    need(set(plan) == {"schema", "layer", "cap", "control", "candidate", "probe", "cases"}, "plan schema")
    need(plan["schema"] == 1 and plan["layer"] in (3, 39), "first matrix supports layers3/39")
    need(type(plan["cap"]) is int and 1 <= plan["cap"] <= 128, "bounded generation cap required")
    for key in ("control", "candidate", "probe"):
        pin_binary(plan[key])
    need(plan["probe"]["source_commit"] == plan["candidate"]["source_commit"], "probe/native build source differs")
    need(len(plan["cases"]) == 2 and [x["tokens"] for x in plan["cases"]] == [32768, 65536],
         "first matrix is exactly cold32K/64K")
    for case, t in zip(plan["cases"], (2560, 4096)):
        need(set(case) == {"tokens", "position_min", "source_tokens"}, "case schema")
        need(type(case["position_min"]) is int and case["tokens"]//2 <= case["position_min"] <= case["tokens"]-t,
             "capture must be a late full chunk")
        need(case["source_tokens"] == t, "first matrix requires the measured T2560/T4096 chunks")


def docker_prefix(name, owner, binary, target, gpu=True):
    cmd = ["docker", "run", "--rm", "--init", "-i", "--name", name,
           "--label", "qwen4.prefill.frontier=owned", "--label", "qwen4.qualification.owner="+owner,
           "--pull", "never", "--network", "none"]
    if gpu:
        cmd += ["--device=/dev/kfd", "--device=/dev/dri", "--group-add=video",
                "--ipc=host", "--ulimit", "memlock=-1:-1"]
    cmd += ["-v", str(binary)+":"+target+":ro"]
    return cmd


def inspect_native(native, binary, capture_dir):
    result = subprocess.run(["docker", "inspect", native.name], capture_output=True, text=True, timeout=15)
    need(result.returncode == 0, "cannot inspect owned native process")
    values = json.loads(result.stdout)
    need(isinstance(values, list) and len(values) == 1, "native inspect count")
    c = values[0]
    cfg, state = c.get("Config", {}), c.get("State", {})
    labels = cfg.get("Labels") or {}
    need(re.fullmatch("[0-9a-f]{64}", c.get("Id", "")) and c.get("Name") == "/"+native.name and
         labels.get("qwen4.qualification.owner") == native.owner and
         labels.get("qwen4.prefill.frontier") == "owned", "native owner identity changed")
    need(c.get("Image") == q.IMAGE and cfg.get("Image") == q.IMAGE and
         cfg.get("Entrypoint") == ["/qualified-strata"], "native image/entrypoint mismatch")
    need(state.get("Running") is True and not state.get("Paused") and not state.get("Restarting"),
         "native is not running normally")
    mounts = c.get("Mounts", [])
    executable = [m for m in mounts if m.get("Destination") == "/qualified-strata"]
    need(len(executable) == 1 and executable[0].get("Source") == str(binary) and
         executable[0].get("Type") == "bind" and executable[0].get("RW") is False, "native ELF binding changed")
    writable = [m for m in mounts if m.get("Type") == "bind" and m.get("RW")]
    if capture_dir is None:
        need(not writable, "control has a writable host bind")
        need(not any(x.startswith(CAPTURE_ENV+"=") for x in cfg.get("Env", [])), "control inherited capture")
    else:
        need(len(writable) == 1 and writable[0].get("Source") == str(capture_dir) and
             writable[0].get("Destination") == CAPTURE_ROOT, "capture bind changed")
        need(not any(m.get("Destination", "").startswith(CAPTURE_ROOT+"/") for m in mounts), "nested capture mount")
        need([x for x in cfg.get("Env", []) if x.startswith(CAPTURE_ENV+"=")] == [CAPTURE_ENV+"="+CAPTURE_ROOT],
             "native capture destination changed")
    return {"container_id": c["Id"], "owner": native.owner, "image": q.IMAGE}


def owned_tool(cmd, name, owner, out, timeout=240):
    """Run one bounded tool; on timeout stop only the UUID-verified container ID."""
    q.dump(out.with_suffix(".command.private.json"), {"cmd": cmd, "owner": owner})
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        for kind, data in (("stdout", error.stdout), ("stderr", error.stderr)):
            out.with_suffix("."+kind+".private.log").write_bytes(data.encode() if isinstance(data, str) else data or b"")
        check = subprocess.run(["docker", "inspect", name], capture_output=True, text=True, timeout=15)
        if check.returncode == 0:
            values = json.loads(check.stdout)
            need(isinstance(values, list) and len(values) == 1, "timeout inspect count")
            c = values[0]
            cid = c.get("Id", "")
            labels = c.get("Config", {}).get("Labels") or {}
            need(re.fullmatch("[0-9a-f]{64}", cid) and c.get("Name") == "/"+name and
                 labels.get("qwen4.qualification.owner") == owner and
                 labels.get("qwen4.prefill.frontier") == "owned", "timeout owner mismatch; outer lease must recover")
            stopped = subprocess.run(["docker", "stop", "--time", "10", cid], capture_output=True, text=True, timeout=25)
            need(stopped.returncode == 0, "owned tool did not stop; outer lease must recover")
        raise RuntimeError("owned QSA tool timed out") from error
    out.with_suffix(".stdout.private.log").write_text(result.stdout)
    out.with_suffix(".stderr.private.log").write_text(result.stderr)
    need(result.returncode == 0, "probe failed or skipped; see private logs")
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    need(rows, "empty probe output")
    return rows


def header(path):
    st = path.lstat()
    need(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and stat.S_IMODE(st.st_mode) == 0o644,
         "capture must be one completed regular singly-linked mode0644 file")
    need(216 < st.st_size <= (512 << 20)+216, "capture file extent")
    with path.open("rb") as source:
        values = struct.unpack("<27Q", source.read(216))
    h = dict(zip(FIELDS, values))
    need(h["magic"] == 0x314E545441503451 and h["version"] == 1 and h["header_bytes"] == 216,
         "capture format identity")
    need(st.st_size == 216+h["payload_bytes"], "capture payload extent")
    return h


def live_ranges(h):
    """Relative addresses from the verified ordinary owned carve, never raw pointers."""
    t = h["allocation_tokens"]
    need(512 <= h["source_tokens"] <= t <= 4096, "logical/allocation chunk bound")
    b = budget.arena(t)
    for key in ("region_bytes", "scratch_offset"):
        need(h[key] == b[key], "actual arena differs from the qualified source envelope: "+key)
    need(4*h["available_scratch_floats"] == b["available_tail_bytes"], "actual tail extent differs")
    shapes = [("Kc", t*512, 4), ("Vc", t*512, 4), ("Qf", t*8192, 4), ("q", t*4096, 4),
              ("idx_raw", t*128, 4), ("q_idx", t*512, 4), ("attn", t*4096, 4), ("attn_h", t*4096, 2),
              ("sel_ids", t*2051, 4), ("sel_scores", 256*87502, 4)]
    spans, cursor = [], 0
    for name, count, size in shapes:
        end = cursor+count*size
        spans.append({"name": name, "begin": cursor, "payload_end": end, "allocation_end": cursor+budget.take(count, size)})
        cursor += budget.take(count, size)
    need(cursor == h["scratch_offset"] and all(s["payload_end"] <= cursor-256 for s in spans),
         "live QSA prefix overlaps proposed scratch")
    required = h["queries"]*budget.PER_QUERY*4
    end = h["region_bytes"]-256
    need(cursor+required <= end, "wide scratch does not fit the actual region")
    return {"units": "bytes relative to this owner's region", "live_qsa_prefix": spans,
            "safe_begin": cursor, "safe_end_exclusive": end, "required_wide_end_exclusive": cursor+required,
            "retained_final_guard_bytes": 256, "runtime_resize": False,
            "scope": "source-conditional ordinary owned layout; standalone probe does not mutate it"}


def check_capture(path, case, layer, log):
    h = header(path)
    need(h["layer"] == layer and h["device"] == layer//10, "capture layer/owner binding")
    need(h["source_tokens"] == case["source_tokens"] and h["allocation_tokens"] == 4096, "unexpected capture chunk")
    need(case["position_min"] <= h["position"] and h["position"]+h["source_tokens"] <= case["tokens"],
         "capture does not belong to the late full prompt chunk")
    need((h["capacity"], h["max_blocks"], h["n_head"], h["n_kv_head"], h["head_dim"], h["page_size"], h["cap"], h["step_count"]) ==
         (350000, 87502, 16, 2, 256, 4, 2051, 4), "capture geometry changed")
    need(h["source_scratch_floats"] == budget.STOCK_FLOATS, "stock scratch budget changed")
    batch = budget.experiment(h["source_tokens"], h["allocation_tokens"])
    need(h["source_batch"] == batch["stock_batch"] and h["queries"] == batch["replay_queries"], "balanced batches changed")
    expected = f"qsa_l{layer}_p{h['position']}_t{h['source_tokens']}_q{h['queries']}.bin"
    need(path.name == expected, "capture basename/header mismatch")
    markers = [q.fields(line) for line in log.read_text().splitlines() if line.startswith("QSA_CAPTURE ")]
    need(len(markers) == 1, "capture has no unique native completion witness")
    m = markers[0]
    for a, b in (("layer", "layer"), ("device", "device"), ("pos", "position"), ("source_T", "source_tokens"),
                 ("allocation_T", "allocation_tokens"), ("queries", "queries"), ("batch", "source_batch"),
                 ("region_bytes", "region_bytes"), ("scratch_offset", "scratch_offset"), ("payload_bytes", "payload_bytes")):
        need(m.get(a) == str(h[b]), "capture native completion/header mismatch: "+a)
    need(m.get("scratch_bytes") == str(4*h["source_scratch_floats"]) and
         m.get("available_tail_bytes") == str(4*h["available_scratch_floats"]) and
         m.get("file") == CAPTURE_ROOT+"/"+path.name, "capture completion span/path mismatch")
    return h, live_ranges(h)


def probe_command(binding, capture, owner, cpu=False, reps=6, rounds=2):
    binary = pin_binary(binding)
    cmd = docker_prefix(lease_name(), owner, binary, "/qualified-qsa-probe", gpu=not cpu)
    cmd += ["-v", str(capture)+":/capture.bin:ro", "-e", "ROCR_VISIBLE_DEVICES=0,1,2,3",
            "--entrypoint", "/qualified-qsa-probe", q.IMAGE, "--fixture", "/capture.bin"]
    if cpu:
        cmd += ["--check-only", "1"]
    else:
        cmd += ["--device", str(header(capture)["device"]), "--reps", str(reps), "--rounds", str(rounds)]
    return cmd


def bind_probe_fixture(row, h):
    need(row.get("kind") == "fixture" and row.get("host_fixture_pass") is True and row.get("wide_fits_tail") is True,
         "probe host parser/tail gate did not pass")
    for a, b in (("layer", "layer"), ("captured_device", "device"), ("position", "position"),
                 ("source_tokens", "source_tokens"), ("allocation_tokens", "allocation_tokens"),
                 ("queries", "queries"), ("stock_batch", "source_batch"),
                 ("region_bytes", "region_bytes"), ("scratch_offset", "scratch_offset")):
        need(row.get(a) == h[b], "probe fixture/header mismatch: "+a)
    need(row.get("payload_fnv64") == f"{h['payload_fnv64']:016x}" and
         row.get("stock_scratch_bytes") == h["source_scratch_floats"]*4 and
         row.get("wide_scratch_bytes") == h["queries"]*budget.PER_QUERY*4 and
         row.get("available_tail_bytes") == h["available_scratch_floats"]*4, "probe fixture byte/hash mismatch")


def acquire(a):
    out = Path(a.out).resolve()
    need(not out.exists() and q.sha(a.config) == a.config_sha256, "fresh output and pinned native config required")
    cfg = json.loads(Path(a.config).read_text())
    plan = json.loads(Path(a.plan).read_text())
    fixtures = json.loads(Path(a.fixtures).read_text())
    validate_plan(plan)
    env0, args = resolve_config(cfg)
    for case in plan["cases"]:
        n = case["tokens"]
        need(len(fixtures[str(n)]["ids"]) == n and q.ids_sha(fixtures[str(n)]["ids"]) == fixtures[str(n)]["sha256"],
             "frozen input token IDs changed")
    mounts = [Path(p).resolve() for p in a.mount]
    need(mounts and all(p.is_dir() and ":" not in str(p) and not str(p).startswith(CAPTURE_ROOT) and
                       str(p) != "/qualified-strata" for p in mounts), "invalid explicit read-only model mount")
    name = lease_name()
    fresh(out)
    identity = {"schema": 1, "scope": "diagnostic acquisition, not clean PP", "image": q.IMAGE, "plan": plan,
                "config_sha256": a.config_sha256, "plan_sha256": q.sha(a.plan), "fixtures_sha256": q.sha(a.fixtures),
                "tools_sha256": tool_hashes(), "state_cache_overrides": q.CACHE_ARGS, "per_request_pipe": None,
                "process_history": PROCESS_HISTORY}
    q.dump(out/"identity.private.json", identity)
    reference, captured, arms = {}, [], []
    # Raw drafter state can retain earlier request history.
    # Match process/request history as well as cold prompt IDs. A control that
    # first processes 32K is not the raw-state oracle for a fresh 64K capture.
    specifications = []
    for case in plan["cases"]:
        specifications += [("CONTROL_"+str(case["tokens"]), plan["control"], [case], False),
                           ("CAPTURE_"+str(case["tokens"]), plan["candidate"], [case], True)]
    for label, executable, cases, enabled in specifications:
        need(len(cases) == 1, "each control/capture process must receive exactly one cold request")
        armout = fresh(out/label)
        capture_dir = fresh(armout/"capture") if enabled else None
        binary = pin_binary(executable)
        owner = uuid.uuid4().hex
        cmd = docker_prefix(name, owner, binary, "/qualified-strata")
        for p in mounts:
            cmd += ["-v", str(p)+":"+str(p)+":ro"]
        env = dict(env0)
        if enabled:
            cmd += ["-v", str(capture_dir)+":"+CAPTURE_ROOT+":rw"]
            env.update({CAPTURE_ENV: CAPTURE_ROOT, "STRATA_Q4_QSA_CAPTURE_LAYER": str(plan["layer"]),
                        "STRATA_Q4_QSA_CAPTURE_POS_MIN": str(cases[0]["position_min"])})
        for key, value in sorted(env.items()):
            cmd += ["-e", key+"="+str(value)]
        cmd += ["--entrypoint", "/qualified-strata", q.IMAGE, "--serve", *args]
        q.dump(armout/"resolved.private.json", {"env": env, "args": args, "cmd": cmd, "executable": executable})
        native = q.Native(cmd, name, owner, armout/"native.private.log", 1800)
        rows, ok = [], False
        try:
            native.ready(300)
            need(float(native.info.get("prefill_pipe", -1)) == 512, "resolved startup pipe changed")
            container = inspect_native(native, binary, capture_dir)
            for case in cases:
                n = case["tokens"]
                row = native.request(fixtures[str(n)]["ids"], plan["cap"], 0, None, "cold/"+str(n), True, 480)
                need(row["reused"] == 0 and row["prompt"] == n, "acquisition must use the full cold prompt")
                q.check_states(row, True)
                rows.append(row)
            ok = True
        finally:
            native.close(ok)
        q.dump(armout/"requests.private.json", rows)
        current = {row["case"]: row for row in rows}
        if not enabled:
            reference = current
            comparisons = []
        else:
            comparisons = [q.compare(reference[key], current[key]) for key in current]
            need(all(x["committed_state_compared"] for x in comparisons), "committed owner gate was not exercised")
            exact = mtp.compare({key: reference[key] for key in current}, current, min_cold=cases[0]["tokens"])
            q.dump(armout/"mtp-exact.private.json", exact)
            files = list(capture_dir.iterdir())
            need(len(files) == 1, "expected exactly one QSA fixture per capture process")
            path = files[0]
            h, ranges = check_capture(path, cases[0], plan["layer"], armout/"native.private.log")
            digest = q.sha(path)
            tool_owner = uuid.uuid4().hex
            result = owned_tool(probe_command(plan["probe"], path, tool_owner, cpu=True), name, tool_owner, armout/"host-check")
            need(len(result) == 1, "CPU check unexpectedly ran device trials")
            bind_probe_fixture(result[0], h)
            need(q.sha(path) == digest, "capture changed during validation")
            entry = {"tokens": cases[0]["tokens"], "capture_file": str(path.relative_to(out)), "sha256": digest,
                     "header": h, "liveness": ranges, "container": container,
                     "input_sha256": rows[0]["input_sha256"], "state_comparisons": comparisons,
                     "raw_mtp_sha256": q.sha(armout/"mtp-exact.private.json"),
                     "requests_sha256": q.sha(armout/"requests.private.json"),
                     "native_log_sha256": q.sha(armout/"native.private.log"),
                     "resolved_sha256": q.sha(armout/"resolved.private.json"),
                     "host_check_stdout_sha256": q.sha(armout/"host-check.stdout.private.log"),
                     "host_check_stderr_sha256": q.sha(armout/"host-check.stderr.private.log")}
            captured.append(entry)
        arms.append({"name": label, "executable": executable, "info": native.info, "container": container,
                     "requests": [q.compact(row) for row in rows], "state_comparisons": comparisons,
                     "requests_sha256": q.sha(armout/"requests.private.json"),
                     "native_log_sha256": q.sha(armout/"native.private.log"),
                     "resolved_sha256": q.sha(armout/"resolved.private.json")})
        pin_binary(executable)
    pin_binary(plan["probe"])
    need(q.sha(a.config) == identity["config_sha256"] and q.sha(a.plan) == identity["plan_sha256"] and
         q.sha(a.fixtures) == identity["fixtures_sha256"] and tool_hashes() == identity["tools_sha256"],
         "acquisition bindings changed")
    need(len(captured) == 2, "both late captures are required")
    receipt = {"schema": 1, "status": "QSA_CAPTURE_STATE_PARITY_PASS", "identity": identity,
               "identity_sha256": q.sha(out/"identity.private.json"), "arms": arms, "captures": captured}
    q.dump(out/"acquisition.private.json", receipt)
    print(json.dumps({"status": receipt["status"], "captures": len(captured), "clean_performance_claim": False}))


def validate_micro(rows, h, reps, rounds):
    need(Counter(r.get("kind") for r in rows) == Counter(
         {"fixture": 1, "device": 1, "oracle": 4+4*rounds, "clean_attention": 2*rounds,
          "diagnostic_parts": 2, "result": 1}), "micro record kind/count coverage differs")
    bind_probe_fixture(rows[0], h)
    device = [r for r in rows if r.get("kind") == "device"]
    need(len(device) == 1 and device[0]["ordinal"] == h["device"] and device[0]["wave"] == 64 and
         device[0]["cu"] == 60 and re.fullmatch(r"gfx906(?::[A-Za-z0-9_+:-]+)?", device[0]["arch"]) and
         device[0]["reps"] == reps and device[0]["rounds"] == rounds, "micro device/config binding changed")
    oracles = [r for r in rows if r.get("kind") == "oracle"]
    need(len(oracles) == 4+4*rounds and all(r["words"] == h["queries"]*4096 and r["different"] == 0 and
         r["nonfinite"] == 0 and r["guards_pass"] is True for r in oracles), "complete poisoned fullword oracle missing")
    for arm in ("stock", "wide4"):
        phases = [r["phase"] for r in oracles if r["arm"] == arm]
        need(phases.count("pre") == phases.count("diagnostic_parts") == 1 and
             phases.count("timed") == phases.count("post") == rounds, "oracle arm/phase coverage differs")
    clean = [r for r in rows if r.get("kind") == "clean_attention"]
    need(len(clean) == 2*rounds, "clean pair coverage differs")
    for i, row in enumerate(clean):
        round_, order = divmod(i, 2)
        arm = ("stock", "wide4")[order if round_%2 == 0 else 1-order]
        batch, batches = (h["source_batch"], 4) if arm == "stock" else (h["queries"], 1)
        need((row["arm"], row["round"], row["order"], row["queries"], row["batch"], row["batches"],
              row["kernel_launches"], row["reps"]) == (arm, round_, order, h["queries"], batch, batches, 2*batches, reps),
             "clean replay order/dispatch counts differ")
        need(all(type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] > 0 for k in ("gpu_stream_ms", "host_span_ms")),
             "invalid clean micro interval")
    parts = [r for r in rows if r.get("kind") == "diagnostic_parts"]
    need(len(parts) == 2 and [r["arm"] for r in parts] == ["stock", "wide4"], "diagnostic score/value coverage")
    for row in parts:
        batch, events = (h["source_batch"], 12) if row["arm"] == "stock" else (h["queries"], 3)
        need((row["batch"], row["score_cta_per_full_batch"], row["value_cta_per_full_batch"], row["observer_events"]) ==
             (batch, 66*batch, 2*batch, events), "diagnostic launch extent changed")
        need(all(type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] > 0 for k in
                 ("score_stream_ms", "value_stream_ms")), "invalid diagnostic interval")
    final = rows[-1]
    need(final.get("kind") == "result" and all(final.get(k) is True for k in
         ("pass", "fullword_capture_oracle", "poisoned_replays", "input_bytes_unchanged", "guards_pass")) and
         final.get("runtime_arena_modified") is False, "micro completion gate failed")
    result = {}
    for clock in ("gpu_stream_ms", "host_span_ms"):
        med = {arm: statistics.median(r[clock] for r in clean if r["arm"] == arm) for arm in ("stock", "wide4")}
        result[clock] = {**med, "component_speedup": med["stock"]/med["wide4"],
                        "latency_reduction_percent": 100*(1-med["wide4"]/med["stock"])}
    return {"scope": "one-device attention component; no E2E PP or measured occupancy claim",
            "same_queries": h["queries"], "clean": result, "diagnostic_parts": parts, "oracle_pass": True}


def micro(a):
    receipt_path = Path(a.acquisition).resolve()
    need(q.sha(receipt_path) == a.acquisition_sha256, "frozen acquisition receipt changed")
    packet = json.loads(receipt_path.read_text())
    need(packet.get("schema") == 1 and packet.get("status") == "QSA_CAPTURE_STATE_PARITY_PASS", "acquisition gate missing")
    need(packet["identity"].get("process_history") == PROCESS_HISTORY, "matched fresh-process history missing")
    need(packet["identity"]["tools_sha256"] == tool_hashes(), "micro/acquisition tool source differs")
    source = receipt_path.parent
    need(q.sha(source/"identity.private.json") == packet["identity_sha256"], "acquisition identity changed")
    plan = packet["identity"]["plan"]
    validate_plan(plan)
    need([arm["name"] for arm in packet["arms"]] ==
         ["CONTROL_32768", "CAPTURE_32768", "CONTROL_65536", "CAPTURE_65536"],
         "independent control/capture coverage differs")
    for arm in packet["arms"]:
        n = int(arm["name"].rsplit("_", 1)[1])
        need(len(arm["requests"]) == 1 and arm["requests"][0]["case"] == "cold/"+str(n) and
             arm["requests"][0]["n"] == n and arm["requests"][0]["reused"] == 0,
             "control/capture process request history differs")
        for key, file in (("requests_sha256", "requests.private.json"), ("native_log_sha256", "native.private.log"),
                          ("resolved_sha256", "resolved.private.json")):
            need(q.sha(source/arm["name"]/file) == arm[key], "state-control/capture proof changed: "+key)
    need(type(a.reps) is int and 1 <= a.reps <= 32 and 2 <= a.rounds <= 4, "bounded micro repeats required")
    need(len(packet["captures"]) == 2 and [c["tokens"] for c in packet["captures"]] == [32768, 65536], "capture coverage changed")
    fixtures = []
    for capture in packet["captures"]:
        relative = Path(capture["capture_file"])
        need(not relative.is_absolute() and ".." not in relative.parts, "capture path escapes acquisition")
        path = source/relative
        need(path.resolve().is_relative_to(source) and q.sha(path) == capture["sha256"], "capture bytes/binding changed")
        h = header(path)
        need(h == capture["header"] and live_ranges(h) == capture["liveness"], "capture header/liveness binding changed")
        arm = path.parent.parent
        for key, file in (("raw_mtp_sha256", "mtp-exact.private.json"), ("requests_sha256", "requests.private.json"),
                          ("native_log_sha256", "native.private.log"), ("resolved_sha256", "resolved.private.json"),
                          ("host_check_stdout_sha256", "host-check.stdout.private.log"),
                          ("host_check_stderr_sha256", "host-check.stderr.private.log")):
            need(q.sha(arm/file) == capture[key], "acquisition proof changed: "+key)
        fixtures.append((capture, path, h))
    name = lease_name()
    out = fresh(Path(a.out).resolve())
    identity = {"schema": 1, "acquisition_sha256": a.acquisition_sha256, "probe": plan["probe"],
                "image": q.IMAGE, "reps": a.reps, "rounds": a.rounds, "tools_sha256": tool_hashes()}
    q.dump(out/"identity.private.json", identity)
    results = []
    for capture, path, h in fixtures:
        owner = uuid.uuid4().hex
        log = out/("cold"+str(capture["tokens"]))
        rows = owned_tool(probe_command(plan["probe"], path, owner, reps=a.reps, rounds=a.rounds), name, owner, log)
        result = validate_micro(rows, h, a.reps, a.rounds)
        need(q.sha(path) == capture["sha256"], "input fixture changed during micro")
        result.update(tokens=capture["tokens"], input_sha256=capture["input_sha256"], fixture_sha256=capture["sha256"],
                      stdout_sha256=q.sha(log.with_suffix(".stdout.private.log")),
                      stderr_sha256=q.sha(log.with_suffix(".stderr.private.log")))
        results.append(result)
        pin_binary(plan["probe"])
    need(q.sha(receipt_path) == a.acquisition_sha256 and tool_hashes() == identity["tools_sha256"], "micro inputs/tools changed")
    q.dump(out/"micro.private.json", {"schema": 1, "status": "QSA_COMPONENT_MICRO_PASS", "identity": identity, "results": results,
                                    "runtime_resize": False, "e2e_qualification": False})
    print(json.dumps({"status": "QSA_COMPONENT_MICRO_PASS", "cases": len(results), "e2e_gain_claim": False}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    acq = sub.add_parser("acquire")
    for name in ("config", "config-sha256", "fixtures", "plan", "out"):
        acq.add_argument("--"+name, required=True)
    acq.add_argument("--mount", action="append", required=True)
    acq.set_defaults(run=acquire)
    mm = sub.add_parser("micro")
    for name in ("acquisition", "acquisition-sha256", "out"):
        mm.add_argument("--"+name, required=True)
    mm.add_argument("--reps", type=int, default=6)
    mm.add_argument("--rounds", type=int, default=2)
    mm.set_defaults(run=micro)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
