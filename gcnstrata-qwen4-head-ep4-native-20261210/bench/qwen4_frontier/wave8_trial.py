#!/usr/bin/env python3
"""Bounded actual-route Q4 GU hardware trial; lease/recovery belong to the caller.

bind and verify perform CPU/file checks only. run executes only the two explicitly
pinned benchmark ELFs. It neither builds nor controls the production service.
"""
import argparse
import array
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import time

SCHEMA = "QWEN4_WAVE8_TRIAL_V1"
WIDTHS = (8, 16, 24, 32, 40, 48, 64)
Q4_I = {8: 64, 16: 128, 24: 64, 32: 128, 40: 128, 48: 128, 64: 128}
Q5_I = {8: 64, 16: 64, 24: 64, 32: 64, 40: 128, 48: 64, 64: 128}
INPUT_NAMES = ("weights", "activations", "slot", "source_rows", "bounds", "identity")
REQUIRED_SOURCE_FILES = ("CMakeLists.txt", "bench/qwen4_frontier/mmq_real_probe.cpp",
    "bench/qwen4_frontier/mmq_wave8_probe.cu", "bench/qwen4_frontier/mmq_bucketed_probe.cu",
    "bench/qwen4_frontier/prepare_wave8_headers.py", "src/prefill/moe_mmq.cu",
    "src/prefill/mmq_resident_sort.hpp", "include/strata/prefill/moe_mmq.hpp")


class Rejected(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise Rejected(message)


def digest(value, length=64):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%d}" % length, value), "invalid explicit identity")
    return value


def no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key: " + key)
        result[key] = value
    return result


def parse_json(text):
    def bad_constant(value):
        raise Rejected("nonfinite JSON constant: " + value)
    return json.loads(text, object_pairs_hook=no_duplicates, parse_constant=bad_constant)


def sha_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def sha_file(path, offset=0, size=None):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        source.seek(offset)
        left = size
        while left is None or left:
            block = source.read((1 << 22) if left is None else min(left, 1 << 22))
            if not block:
                require(left is None, "truncated pinned range: " + str(path))
                break
            h.update(block)
            if left is not None:
                left -= len(block)
    return h.hexdigest()


def checked_ref(ref):
    require(isinstance(ref, dict) and set(ref) >= {"path", "sha256"}, "file ref needs path and SHA-256")
    require(isinstance(ref["path"], str) and ref["path"], "file ref needs an explicit path")
    path = Path(ref["path"])
    require(path.is_absolute() and path.is_file(), "missing absolute file ref: " + str(path))
    expected = digest(ref["sha256"])
    require(sha_file(path) == expected, "file identity mismatch: " + str(path))
    return path


def checked_json(ref):
    value = parse_json(checked_ref(ref).read_text())
    require(isinstance(value, dict), "pinned JSON must be an object")
    return value


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as target:
        json.dump(value, target, indent=2, allow_nan=False)
        target.write("\n")


def verify_build(seed, ref, role):
    require(isinstance(ref, dict) and set(ref) >= {"source_commit", "source_manifest", "elf", "resources"}, "incomplete " + role + " build refs")
    commit = digest(ref["source_commit"], 40)
    manifest = checked_json(ref["source_manifest"])
    require(manifest.get("source_commit") == commit, "source commit/manifest mismatch")
    files = manifest.get("files", {})
    require(set(seed["required_source_files_sha256"]) >= set(REQUIRED_SOURCE_FILES), "seed omits execution source pins")
    for name, expected in seed["required_source_files_sha256"].items():
        require(files.get(name) == expected, "unqualified source file: " + name)
    binary = checked_ref(ref["elf"])
    with binary.open("rb") as f:
        require(f.read(4) == b"\x7fELF", "probe is not an ELF")
    require(os.access(binary, os.X_OK), "probe lacks execute permission")
    resources = checked_json(ref["resources"])
    require(resources.get("binary_sha256", resources.get("elf_sha256")) == ref["elf"]["sha256"], "resource report/ELF mismatch")
    kernels = resources.get("kernels", [])
    require(isinstance(kernels, list) and kernels and all(isinstance(k, dict) for k in kernels), "resource report has no valid kernels")
    if role == "wave8":
        require("shadow_manifest" in ref, "wave8 shadow identity is required")
        shadow = checked_json(ref["shadow_manifest"])
        require(shadow.get("source_sha256") == seed["shadow_source_sha256"], "shadow source pins differ")
        require(shadow.get("generated_sha256") == seed["shadow_generated_sha256"], "shadow numerical/config bundle differs")
        found = [k for k in kernels if "q4k_j64_wave8" in str(k.get("name", k.get("symbol", "")))]
        require(len(found) == 1, "wave8 resource identity is not unique")
        k = found[0]
        require(k.get("wavefront_size") == 64 and k.get("max_flat_workgroup_size") == 512, "wave8 workgroup/resource mismatch")
        old, new = seed["reference_wave8_code_object_sha256"], k.get("code_object_sha256")
        digest(new)
        if new != old:
            require("body_equivalence" in ref, "wave8 code object changed; explicit CPU body-equivalence receipt required")
            proof = checked_json(ref["body_equivalence"])
            require(proof.get("old_code_object_sha256") == old and proof.get("new_code_object_sha256") == new,
                    "body-equivalence object identity mismatch")
            require(proof.get("instruction_bytes_equal") is True and proof.get("old_instruction_bytes_sha256") ==
                    proof.get("new_instruction_bytes_sha256"), "wave8 instruction bytes differ")
            digest(proof.get("old_instruction_bytes_sha256"))
            require(proof.get("symbol") == k.get("symbol"), "body-equivalence kernel mismatch")
    return {"source_commit": commit, "elf_sha256": ref["elf"]["sha256"], "resource_sha256": ref["resources"]["sha256"]}


def file_stat(path):
    st = Path(path).stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def read_fixtures(seed, expected=None):
    meta = checked_ref(seed["manifest"])
    lines = meta.read_text().splitlines()
    require(len(lines) == 4 and lines[0] == "QWEN4_MMQ_META_V1", "invalid actual manifest")
    require(list(map(int, lines[1].split())) == [12, 13, 2048, 512, 256], "fixture is not actual Q4 GU/Q5 down")
    model = Path(lines[2])
    require(model.is_absolute() and str(model) == seed["weights"]["path"], "weight file identity/path changed")
    offsets = list(map(int, lines[3].split()))
    ranges = seed["weights"]["ranges"]
    require(len(ranges) == 3 and offsets == [r["offset"] for r in ranges], "native tensor offsets changed")
    require([r["bytes"] for r in ranges] == [150994944, 150994944, 184549376], "native Q4/Q5 tensor byte extents changed")
    before = file_stat(model)
    with model.open("rb") as f:
        require(f.read(4) == b"GGUF", "weights are not a GGUF")
    range_pins = []
    for item in ranges:
        require(item["offset"] >= 0 and item["offset"] + item["bytes"] <= before["size"], "weight range out of file")
        range_pins.append(dict(item, sha256=sha_file(model, item["offset"], item["bytes"])))
    require(file_stat(model) == before, "weights changed while hashing")
    capture_path = checked_ref(seed["capture"])
    blob = capture_path.read_bytes()
    require(sha_bytes(blob) == seed["capture"]["sha256"], "capture changed while reading")
    require(len(blob) >= 24, "truncated capture header")
    tokens, hidden, topk = struct.unpack_from("<3q", blob)
    require((tokens, hidden, topk) == (2560, 2048, 8), "actual layer8 capture geometry changed")
    split = 24 + tokens * hidden * 4
    require(len(blob) == split + tokens * topk * 4, "capture extent/trailing payload mismatch")
    values = array.array("f")
    values.frombytes(blob[24:split])
    if sys.byteorder != "little":
        values.byteswap()
    require(all(math.isfinite(x) for x in values), "actual activation input contains nonfinite values")
    routes = list(struct.unpack_from("<%di" % (tokens * topk), blob, split))
    require(all(0 <= e < 256 for e in routes), "actual route outside expert inventory")
    snapshot = {"manifest_sha256": seed["manifest"]["sha256"], "capture_sha256": seed["capture"]["sha256"],
        "capture_bytes": len(blob), "capture_tokens": tokens, "weights_stat": before,
        "native_weight_ranges": range_pins, "activation_sha256": sha_bytes(blob[24:split]),
        "routing_sha256": sha_bytes(blob[split:])}
    if expected is not None:
        require(snapshot == expected, "fixture or native tensor payload changed since binding")
    return snapshot, routes


def choose_j(hint):
    best, count = None, 1 << 60
    for j in WIDTHS:
        n = (hint + j - 1) // j
        if n < count:
            best, count = j, n
        if count == 1:
            break
    return best


def dispatch_plan(routes, tokens, order, gu_hint=0, down_hint=0, schedule="grouped"):
    require(tokens in (1, 33, 257, 2560), "unapproved capture prefix")
    require(order in ("id", "full") and schedule in ("grouped", "bucketed"), "unapproved execution plan")
    counts = Counter(routes[:tokens * 8])
    require(sum(counts.values()) == tokens * 8, "route prefix unavailable")
    experts = sorted(counts)
    if order == "full":
        span = len(experts) // 16 * 16
        experts[:span] = sorted(experts[:span], key=lambda e: (counts[e], e))
    groups = [experts[i:i + 16] for i in range(0, len(experts), 16)]
    result = {"tokens": tokens, "order": order, "schedule": schedule, "gu_hint": gu_hint, "down_hint": down_hint,
        "active_experts": len(experts), "values": tokens * 8 * 2048, "gu_values": tokens * 8 * 1024,
        "input_bytes": {"weights": 486539264 + 4096, "activations": tokens * 2048 * 4,
            "slot": tokens * 8 * 4, "source_rows": tokens * 8 * 4,
            "bounds": (len(experts) + 1 + len(groups) * 17) * 4, "identity": (tokens * 8 + 128) * 4}}
    for role, rows, shape, hint in (("gu", 1024, Q4_I, gu_hint), ("down", 2048, Q5_I, down_hint)):
        hist, rectangle, useful = Counter(), 0, 0
        for group in groups:
            maximum = max(counts[e] for e in group)
            j = choose_j(hint or maximum)
            hist[str(j)] += 1
            row_tiles = rows // shape[j]
            rectangle += row_tiles * len(group) * ((maximum + j - 1) // j)
            useful += row_tiles * sum((counts[e] + j - 1) // j for e in group)
        result[role + "_selected_j_groups"] = dict(hist)
        result[role + "_launches"] = len(hist) if schedule == "bucketed" else len(groups)
        result[role + "_ctas"] = useful if schedule == "bucketed" else rectangle
        result[role + "_rectangular_ctas"] = rectangle
    return result


def arms(routes):
    jobs = []
    def add(tag, role, wave8, tokens=2560, order="full", hint=0, samples=6, family="coverage"):
        schedule = "bucketed" if role == "bucket" else "grouped"
        plan = dispatch_plan(routes, tokens, order, hint, 0, schedule)
        if wave8 and hint != 16:
            require(plan["gu_selected_j_groups"].get("64", 0) > 0, "candidate coverage has no actual J64 group")
        jobs.append({"tag": tag, "binary_role": role, "wave8": wave8, "samples": samples, "family": family, "plan": plan})
    for prefix in (1, 33, 257):
        add("tail%d" % prefix, "wave8", 1, tokens=prefix, hint=64, samples=3)
    add("fallback16", "wave8", 1, hint=16, samples=3, family="negative_control")
    add("bucket_before", "bucket", 0, family="bucket_context")
    for order in ("full", "id"):
        for i, value in enumerate((0, 1, 1, 0)):
            add("%s_%d_%s" % (order, i, "wave8" if value else "stock"), "wave8", value,
                order=order, family="primary_" + order)
    add("bucket_after", "bucket", 0, family="bucket_context")
    return jobs


def integer(value, label):
    require(type(value) is int and value >= 0, "invalid integer: " + label)
    return value


def finite(value, label):
    require(type(value) in (int, float) and math.isfinite(value), "invalid finite value: " + label)
    return value


def validate_integrity(value, expected_inputs, label):
    require(isinstance(value, dict) and value.get("exact") is True, label + " integrity failed")
    for name, expected in (("guard_allocations", 13), ("guard_words_checked", 1664),
        ("guard_different_words", 0), ("q8_guard_bytes_checked", 36864), ("q8_guard_different_bytes", 0),
        ("input_bytes_checked", sum(expected_inputs.values())), ("input_different_bytes", 0)):
        require(integer(value.get(name), name) == expected, label + " coverage/damage: " + name)
    require(value.get("input_hash") == "fnv1a64", "unknown input digest schema")
    inputs = value.get("inputs")
    require(isinstance(inputs, list) and len(inputs) == 6 and all(isinstance(d, dict) for d in inputs)
            and [d.get("name") for d in inputs] == list(INPUT_NAMES), "incomplete input readback set")
    for d in inputs:
        require(integer(d.get("bytes"), "input bytes") == expected_inputs[d["name"]], "incomplete input byte coverage")
        require(integer(d.get("different_bytes"), "input differences") == 0, "original input mutated")
        require(digest(d.get("expected_hash"), 16) == digest(d.get("device_hash"), 16), "input readback digest differs")


def validate_row(row, job):
    require(isinstance(row, dict), "probe result must be an object")
    plan = job["plan"]
    require(row.get("kind") == "MICRO" and row.get("pair") == [12, 13], "unexpected pair/result kind")
    require(row.get("oracle") == "poisoned_replay_gu_down_v1" and row.get("integrity_oracle") == "device_canary_inputs_v1",
            "required full-word/device-integrity oracle missing")
    require(row.get("exact") is True and row.get("reference_integrity_pass") is True, "probe/reference rejected its oracle")
    for name in ("different", "nonfinite", "timed_different", "timed_nonfinite", "down_poison_words",
                 "gu_different", "gu_nonfinite", "gu_poison_words", "q4k_i64_requested", "q4k_i64_applied_gu_groups"):
        require(integer(row.get(name), name) == 0, "word oracle or unintended I64 dispatch: " + name)
    for name in ("max_abs", "gu_max_abs"):
        require(finite(row.get(name), name) == 0, "nonzero numerical error")
    for name, expected in plan.items():
        if name != "input_bytes":
            if type(expected) is int:
                integer(row.get(name), name)
            if name.endswith("_selected_j_groups"):
                require(isinstance(row.get(name), dict) and all(type(v) is int and v > 0 for v in row[name].values()), "invalid tile histogram")
            require(row.get(name) == expected, "actual dispatch/coverage differs: " + name)
    require(row.get("hint") == (plan["gu_hint"] if plan["gu_hint"] == plan["down_hint"] else -1), "resolved hint pair differs")
    require(row.get("grid") == ("bucketed_compact" if plan["schedule"] == "bucketed" else "group_rectangular"), "unexpected grid")
    require(integer(row.get("q4k_wave8_requested"), "wave8 requested") == job["wave8"], "wave8 request not resolved")
    applied = plan["gu_selected_j_groups"].get("64", 0) if job["wave8"] else 0
    require(integer(row.get("q4k_wave8_applied_gu_groups"), "wave8 applied") == applied, "wave8 actual dispatch differs")
    for phase in ("timed_integrity", "replay_integrity"):
        validate_integrity(row.get(phase), plan["input_bytes"], phase)
    samples = row.get("samples_ms")
    require(isinstance(samples, list) and len(samples) == job["samples"] and row.get("iterations") == job["samples"], "wrong raw sample count")
    require(all(finite(v, "GPU sample") > 0 for v in samples), "nonpositive GPU sample")
    middle = sorted(samples)[len(samples) // 2]
    require(abs(finite(row.get("chain_ms"), "chain time") - middle) <= 0.0000011, "reported median differs from raw samples")
    return row


def clean_environment(device, inherited=None):
    env = dict(os.environ if inherited is None else inherited)
    require(type(device) is int and 0 <= device <= 3, "device must be a physical owner 0..3")
    for key in env:
        upper = key.upper()
        diagnostic = upper.startswith(("ROCPROF", "HSA_TOOLS")) or upper in (
            "LD_PRELOAD", "HIP_LAUNCH_BLOCKING", "CUDA_LAUNCH_BLOCKING", "AMD_SERIALIZE_KERNEL", "AMD_SERIALIZE_COPY")
        diagnostic |= upper.startswith(("STRATA_", "HIP_", "ROCBLAS_", "TENSILE_")) and any(
            part in upper for part in ("PROFILE", "TRACE", "DUMP", "CAPTURE", "DEBUG", "LOG", "LAYER"))
        require(not diagnostic, "diagnostic environment is not a clean timing: " + key)
    require("ROCR_VISIBLE_DEVICES" not in env and "CUDA_VISIBLE_DEVICES" not in env, "avoid nested visibility masks; use explicit HIP_VISIBLE_DEVICES only")
    require(env.get("HIP_VISIBLE_DEVICES", str(device)) == str(device), "inherited HIP owner differs")
    env = {k: v for k, v in env.items() if not k.startswith("STRATA_")}
    env.update(HIP_VISIBLE_DEVICES=str(device), STRATA_MMQ_KQ="1", STRATA_MMQ_QWEN4_RESIDENT="1",
        STRATA_MMQ_QWEN4_COMPACT="0", STRATA_MMQ_QWEN4_BUCKET="0", STRATA_MMQ_PROBE_DEFAULT_ONLY="1",
        STRATA_MMQ_PROBE_Q4K_I64="0", STRATA_MMQ_PROBE_DOWN_HINTS="0")
    return env


def job_environment(base, job):
    plan = job["plan"]
    return dict(base, STRATA_MMQ_PROBE_Q4K_WAVE8=str(job["wave8"]), STRATA_MMQ_PROBE_GU_HINTS=str(plan["gu_hint"]),
        STRATA_MMQ_PROBE_ORDERS=plan["order"], STRATA_MMQ_PROBE_SCHEDULES=plan["schedule"])


def verify_packet(packet):
    require(packet.get("schema") == SCHEMA, "unknown packet schema")
    require(packet.get("driver_sha256") == sha_file(__file__), "driver changed after binding")
    seed = packet["seed"]
    builds = {r: verify_build(seed, packet["build_refs"][r], r) for r in ("wave8", "bucket")}
    require(builds["wave8"]["source_commit"] == builds["bucket"]["source_commit"], "controls need the same qualified source")
    snapshot, routes = read_fixtures(seed, packet["fixtures"])
    jobs = arms(routes)
    require(jobs == packet["jobs"], "actual route plan changed")
    for order in ("id", "full"):
        actual = dispatch_plan(routes, 2560, order)
        for name, expected in seed["retained_primary_dispatch"][order].items():
            require(actual.get(name) == expected, "retained actual-route witness differs: " + order + "/" + name)
    clean_environment(packet["device"])
    return builds, snapshot


def bind(seed_ref, refs_ref, output):
    seed, refs = checked_json(seed_ref), checked_json(refs_ref)
    require(seed.get("kind") == "ACTUAL_QWEN4_Q4_GU_WAVE8_SEED_V1", "unknown fixture seed")
    require(set(refs) >= {"device", "wave8", "bucket"}, "both explicit probe/control refs are required")
    for role in ("wave8", "bucket"):
        verify_build(seed, refs[role], role)
    snapshot, routes = read_fixtures(seed)
    packet = {"schema": SCHEMA, "driver_sha256": sha_file(__file__), "seed_ref": seed_ref, "refs_ref": refs_ref,
        "seed": seed, "build_refs": {r: refs[r] for r in ("wave8", "bucket")}, "device": refs["device"],
        "fixtures": snapshot, "jobs": arms(routes),
        "scope": "actual Q4 GU component; caller owns GPU lease, native state and recovery; no E2E PP claim"}
    verify_packet(packet)
    write_new(output, packet)
    return {"status": "BOUND_CPU_ONLY", "packet": str(Path(output).resolve()), "packet_sha256": sha_file(output), "jobs": len(packet["jobs"])}


def summarize(results):
    summary = {"kind": "MICRO_GPU_EVENT_CHAIN", "E2E_claim": False, "comparisons": {}}
    for order in ("full", "id"):
        selected = [r for r in results if r["job"]["family"] == "primary_" + order]
        require([r["job"]["wave8"] for r in selected] == [0, 1, 1, 0], "primary process ordering is not A/B/B/A")
        values = {flag: [r["row"]["chain_ms"] for r in selected if r["job"]["wave8"] == flag] for flag in (0, 1)}
        stock, wave8 = statistics.median(values[0]), statistics.median(values[1])
        summary["comparisons"][order] = {"stock_process_medians_ms": values[0], "wave8_process_medians_ms": values[1],
            "stock_ms": stock, "wave8_ms": wave8, "chain_time_reduction_pct": 100 * (1 - wave8 / stock),
            "chain_speed_ratio": stock / wave8, "scope": "same ELF, same actual inputs and routing, wave8 flag only"}
    bucket = [r["row"]["chain_ms"] for r in results if r["job"]["family"] == "bucket_context"]
    require(len(bucket) == 2, "missing bracketed bucket controls")
    summary["bucket_context"] = {"process_medians_ms": bucket, "median_ms": statistics.median(bucket),
        "scope": "separate bucket backend, same full-order actual routing and integrity gates; no bucket+wave8 combination"}
    return summary


def run(packet, output):
    verify_packet(packet)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    write_new(folder / "packet.json", packet)
    base = clean_environment(packet["device"])
    results, failure = [], None
    try:
        for job in packet["jobs"]:
            binary = checked_ref(packet["build_refs"][job["binary_role"]]["elf"])
            command = [str(binary), packet["seed"]["manifest"]["path"], packet["seed"]["capture"]["path"],
                str(job["samples"]), str(job["plan"]["tokens"])]
            env = job_environment(base, job)
            before = time.monotonic()
            with (folder / (job["tag"] + ".jsonl")).open("x") as out, (folder / (job["tag"] + ".stderr")).open("x") as err:
                completed = subprocess.run(command, env=env, stdout=out, stderr=err, timeout=180)
            process = {"job": job, "command": command, "exit_code": completed.returncode,
                "process_wall_seconds_diagnostic_only": time.monotonic() - before,
                "resolved_environment": {k: v for k, v in env.items() if k.startswith("STRATA_") or k == "HIP_VISIBLE_DEVICES"}}
            write_new(folder / (job["tag"] + ".process.json"), process)
            require(completed.returncode == 0, "probe exit failure: " + job["tag"])
            lines = (folder / (job["tag"] + ".jsonl")).read_text().splitlines()
            require(len(lines) == 1, "expected one exact-scope result per process")
            row = validate_row(parse_json(lines[0]), job)
            results.append({"job": job, "row": row})
            print(json.dumps({"tag": job["tag"], "status": "PASS", "chain_ms": row["chain_ms"],
                "wave8_applied": row["q4k_wave8_applied_gu_groups"]}), flush=True)
        verify_packet(packet)
        result = dict(summarize(results), status="PASS", completed_jobs=len(results), inputs_unchanged_after=True)
    except (Rejected, subprocess.TimeoutExpired, OSError, ValueError) as exc:
        failure = str(exc)
        result = {"status": "FAIL", "reason": failure, "completed_jobs": len(results), "E2E_claim": False}
        try:
            verify_packet(packet)
            result["inputs_unchanged_after"] = True
        except (Rejected, OSError, ValueError) as after:
            result["postflight_failure"] = str(after)
    write_new(folder / "summary.json", result)
    require(failure is None, "trial stopped: " + str(failure))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("bind")
    p.add_argument("--seed", required=True, type=Path)
    p.add_argument("--seed-sha256", required=True)
    p.add_argument("--refs", required=True, type=Path)
    p.add_argument("--refs-sha256", required=True)
    p.add_argument("--output", required=True, type=Path)
    for action in ("verify", "run"):
        p = commands.add_parser(action)
        p.add_argument("--packet", required=True, type=Path)
        p.add_argument("--packet-sha256", required=True)
        if action == "run":
            p.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.action == "bind":
            result = bind({"path": str(args.seed.resolve()), "sha256": args.seed_sha256},
                {"path": str(args.refs.resolve()), "sha256": args.refs_sha256}, args.output)
        else:
            packet = checked_json({"path": str(args.packet.resolve()), "sha256": args.packet_sha256})
            if args.action == "verify":
                verify_packet(packet)
                result = {"status": "VERIFIED_CPU_ONLY", "jobs": len(packet["jobs"])}
            else:
                result = run(packet, args.output)
        print(json.dumps(result, allow_nan=False), flush=True)
    except (Rejected, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"status": "REJECTED", "reason": str(exc)}), file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
