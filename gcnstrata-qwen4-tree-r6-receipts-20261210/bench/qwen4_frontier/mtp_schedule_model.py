#!/usr/bin/env python3
"""CPU-only callback scheduling counterfactual on one pinned PFTRACE request.

Owner service spans include host work, queued work and DMA. Assigning one such
span to an exclusive device resource is a serialization proxy, NOT GPU busy
time. An independent MTP resource is an optimistic sensitivity, NOT available
hardware. Exact baseline replay establishes calibration, not prediction.
"""
import argparse
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import re
import statistics


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse(lines):
    records = []
    for line in lines:
        match = re.search(r"PFTRACE (span|chunk|route) (.*)", line)
        if not match:
            continue
        row = {"kind": match[1]}
        for key, value in re.findall(r"(\w+)=([^\s]+)", match[2]):
            row[key] = int(value) if re.fullmatch(r"-?\d+", value) else value
        records.append(row)
    return records


def parameters(records, request):
    rr = [r for r in records if r["request"] == request]
    tops = [r for r in rr if r["kind"] == "span" and r["name"] == "request"]
    need(len(tops) == 1, "one complete request span required")
    top = tops[0]
    need(top["pos"] == 0 and top["rows"] > 0, "cold whole-prompt trace required")
    chunks = [sorted((r for r in rr if r["kind"] == "chunk" and r["device"] == i),
                     key=lambda r: r["pos"]) for i in range(4)]
    n = len(chunks[0])
    need(n > 1 and all(len(c) == n for c in chunks), "four matched multichunk owners required")
    for owner, cs in enumerate(chunks):
        need(cs[0]["pos"] == 0 and cs[-1]["pos"] + cs[-1]["rows"] == top["rows"], "chunk coverage")
        need(all((c["lb"], c["le"]) == (10 * owner, 10 * owner + 10) for c in cs), "stock owner map")
        need(all(a["pos"] + a["rows"] == b["pos"] for a, b in zip(cs, cs[1:])), "contiguous chunks")
        need(all(c["start_us"] <= c["work_end_us"] <= c["end_us"] for c in cs), "chunk interval")
        need(all(c["rows"] == chunks[0][j]["rows"] and c["pos"] == chunks[0][j]["pos"]
                 for j, c in enumerate(cs)), "same rows at every owner")
    spans = {}
    for r in rr:
        if r["kind"] == "span" and r["name"] != "request":
            key = (r["device"], r["pos"], r["name"], r["layer"])
            need(key not in spans, "duplicate span")
            spans[key] = r
    routes = [r for r in rr if r["kind"] == "route"]
    need(len(routes) == n * 40, "complete layer routing coverage required")
    route_keys = {(r["device"], r["pos"], r["layer"]) for r in routes}
    need(len(route_keys) == n * 40, "duplicate layer route")
    for owner, cs in enumerate(chunks):
        for c in cs:
            need(all((owner, c["pos"], layer) in route_keys
                     for layer in range(10 * owner, 10 * owner + 10)), "layer owner mismatch")
    service = [[c["work_end_us"] - c["start_us"] for c in cs] for cs in chunks]
    waits = {(i, j): spans[i, c["pos"], "successor_wait", -1]
             for i in range(3) for j, c in enumerate(chunks[i])}
    # A blocked get witnesses future completion. Immediate get exposes only an
    # upper bound; retain the same explicitly inferred median as the old replay.
    returns = [[0.0] * n for _ in range(4)]
    inferred = {}
    for i in range(1, 4):
        samples = [max(0, waits[i-1, j+1]["end_us"] - chunks[i][j]["end_us"])
                   for j in range(n-1)
                   if waits[i-1, j+1]["end_us"] - waits[i-1, j+1]["start_us"] > 100]
        typical = statistics.median(samples) if samples else 0
        inferred[str(i)] = {"blocked_samples_us": samples, "median_us": typical}
        for j in range(n-1):
            w = waits[i-1, j+1]
            upper = max(0, w["end_us"] - chunks[i][j]["end_us"])
            returns[i][j] = upper if w["end_us"] - w["start_us"] > 100 else min(typical, upper)
    prejoin = [[0.0] * n for _ in range(3)]
    get_delay = [[0.0] * n for _ in range(3)]
    end_delay = [[0.0] * n for _ in range(3)]
    launch = [[0.0] * n for _ in range(3)]
    for i in range(3):
        for j, c in enumerate(chunks[i]):
            w = waits[i, j]
            before = chunks[i+1][j-1]["end_us"] + returns[i+1][j-1] if j else -math.inf
            prejoin[i][j] = w["start_us"] - c["work_end_us"]
            get_delay[i][j] = w["end_us"] - max(w["start_us"], before)
            end_delay[i][j] = c["end_us"] - w["end_us"]
            launch[i][j] = chunks[i+1][j]["start_us"] - w["end_us"]
            need(min(prejoin[i][j], get_delay[i][j], end_delay[i][j], launch[i][j]) >= 0, "negative inferred lag")
    callback, before, after = [], [], []
    for c in chunks[3]:
        cb = spans[3, c["pos"], "callback", -1]
        need(c["work_end_us"] <= cb["start_us"] <= cb["end_us"] <= c["end_us"], "callback extent")
        callback.append(cb["end_us"] - cb["start_us"])
        before.append(cb["start_us"] - c["work_end_us"])
        after.append(c["end_us"] - cb["end_us"])
    return {"top": top, "chunks": chunks, "service": service, "returns": returns,
            "return_inference": inferred, "prejoin": prejoin, "get_delay": get_delay,
            "end_delay": end_delay, "launch": launch, "callback": callback,
            "before_callback": before, "after_callback": after,
            "first": chunks[0][0]["start_us"] - top["start_us"],
            "root_gap": [0] + [chunks[0][j]["start_us"] - chunks[0][j-1]["end_us"] for j in range(1, n)],
            "tail": top["end_us"] - chunks[3][-1]["end_us"]}


def kept_suffix(rows, cell0, prompt_tokens, window=32768):
    """Exact current max_t4/group8 skip rule. The caller preserves original T."""
    first_needed = prompt_tokens - window - 64 if window > 0 else 0
    offset = 0
    while offset < rows:
        original = min(4, rows - offset)
        if cell0 + offset + original > first_needed:
            return offset, rows - offset
        offset += original
    return rows, 0


@dataclass(frozen=True)
class Task:
    key: str
    duration: float
    deps: tuple
    resource: str | None = None
    priority: int = 0


def schedule(tasks):
    need(len({t.key for t in tasks}) == len(tasks), "duplicate task key")
    pending = {t.key: t for t in tasks}
    by_key = dict(pending)
    for t in tasks:
        need(math.isfinite(t.duration) and t.duration >= 0, "invalid task duration")
        need(all(k in pending and math.isfinite(lag) and lag >= 0 for k, lag in t.deps), "invalid dependency")
    done, starts, busy, running = {}, {}, set(), []
    now = 0.0
    while pending or running:
        while running and running[0][0] <= now:
            end, key = heapq.heappop(running)
            task = by_key[key]
            done[key] = end
            if task.resource is not None:
                busy.remove(task.resource)
        if not pending and not running:
            break
        ready = []
        future = []
        for t in pending.values():
            if not all(k in done for k, _ in t.deps):
                continue
            release = max((done[k] + lag for k, lag in t.deps), default=0.0)
            if release <= now:
                ready.append(t)
            else:
                future.append(release)
        dispatched = False
        # Main work wins a simultaneous ready tie. Already running work is never
        # preempted. This policy is part of the counterfactual, not a GPU promise.
        zero_ready = [t for t in ready if t.duration == 0 and (t.resource is None or t.resource not in busy)]
        for t in sorted(zero_ready or ready, key=lambda t: (t.priority, t.key)):
            if t.resource is not None and t.resource in busy:
                continue
            pending.pop(t.key)
            starts[t.key] = now
            if t.resource is not None:
                busy.add(t.resource)
            heapq.heappush(running, (now + t.duration, t.key))
            dispatched = True
        if dispatched:
            continue
        choices = ([running[0][0]] if running else []) + future
        need(choices, "cyclic or unschedulable task graph")
        now = min(choices)
    return {"start": starts, "end": done}


def replay(p, mode="sync", slots=1, transfer_gib_s=None, local_logical_gb_s=None,
           copy_full=False):
    need(mode in ("sync", "erase", "independent", "owner0", "owner1", "owner2", "owner3"), "unknown scenario")
    need(slots in (1, 2), "bounded one/two-slot study only")
    need(not (transfer_gib_s and local_logical_gb_s), "one transfer cost model at a time")
    for speed in (transfer_gib_s, local_logical_gb_s):
        need(speed is None or math.isfinite(speed) and speed > 0, "invalid bandwidth")
    n = len(p["chunks"][0])
    tasks = [Task("origin", p["first"], ())]
    copied = []
    def add(key, duration, deps, resource=None, priority=0):
        tasks.append(Task(key, duration, tuple(deps), resource, priority))
    for j in range(n):
        for i in range(4):
            work, end = f"work:{i}:{j:03}", f"end:{i}:{j:03}"
            deps = [("origin", 0)] if i == 0 and j == 0 else (
                [(f"end:0:{j-1:03}", p["root_gap"][j])] if i == 0 else
                [(f"join:{i-1}:{j:03}", p["launch"][i-1][j])])
            add(work, p["service"][i][j], deps, f"gpu:{i}")
            if i < 3:
                ds = [(work, p["prejoin"][i][j])]
                if j:
                    ds.append((f"end:{i+1}:{j-1:03}", p["returns"][i+1][j-1]))
                join = f"join:{i}:{j:03}"
                add(join, p["get_delay"][i][j], ds)
                add(end, p["end_delay"][i][j], [(join, 0)])
                continue
            if mode in ("sync", "erase"):
                duration = p["before_callback"][j] + p["after_callback"][j]
                if mode == "sync":
                    duration += p["callback"][j]
                add(end, duration, [(work, 0)])
                continue
            c = p["chunks"][3][j]
            offset, kept = kept_suffix(c["rows"], c["pos"], p["top"]["rows"] + 1)
            rows = c["rows"] if copy_full and kept else kept
            size = rows * 8192 * 4
            copied.append({"pos": c["pos"], "rows": c["rows"], "kept_offset": offset,
                           "kept_rows": kept, "copied_bytes": size})
            # Existing handoff is already inside measured service. Only the NEW
            # callback snapshot/remote transfer is added. Shared-link contention
            # with old handoff traffic remains unmeasured and is not invented.
            copy_us = (size / (transfer_gib_s * 2**30) * 1e6 if transfer_gib_s else
                       2 * size / (local_logical_gb_s * 1e9) * 1e6 if local_logical_gb_s else 0)
            snapshot = f"snapshot:{j:03}"
            ds = [(work, p["before_callback"][j])]
            if j >= slots:
                ds.append((f"mtp:{j-slots:03}", 0))
            add(snapshot, copy_us, ds, "copy" if transfer_gib_s else "gpu:3")
            mtp_deps = [(snapshot, 0)]
            if j:
                mtp_deps.append((f"mtp:{j-1:03}", 0))
            resource = f"gpu:{mode[-1]}" if mode.startswith("owner") else "independent_mtp"
            add(f"mtp:{j:03}", p["callback"][j], mtp_deps, resource, 1)
            add(end, p["after_callback"][j], [(snapshot, 0)])
    result = schedule(tasks)
    last = result["end"][f"end:3:{n-1:03}"]
    drained = result["end"].get(f"mtp:{n-1:03}", last)
    wall = (max(last, drained) + p["tail"]) / 1000
    return {"mode": mode, "slots": slots, "transfer_gib_s": transfer_gib_s,
            "local_copy_logical_gb_s": local_logical_gb_s, "copy_full": copy_full,
            "wall_ms": wall, "final_mtp_drain_ms": max(0, drained-last)/1000,
            "copied_bytes": sum(x["copied_bytes"] for x in copied), "copy_rows": copied,
            "device_snapshot_bytes": 0 if mode in ("sync", "erase") else
                slots * max(c["rows"] for c in p["chunks"][3]) * 8192 * 4,
            "internal": result}


def compact(result):
    return {k: v for k, v in result.items() if k not in ("internal", "copy_rows")}


def analyze(records, request):
    p = parameters(records, request)
    baseline = replay(p)
    errors = [abs(baseline["internal"][what][f"{node}:{i}:{j:03}"] - (c[raw]-p["top"]["start_us"]))
              for i in range(4) for j, c in enumerate(p["chunks"][i])
              for what, node, raw in (("start", "work", "start_us"), ("end", "end", "end_us"))]
    need(max(errors) < 1e-6, "baseline does not reproduce every observed chunk")
    need(abs(baseline["wall_ms"] - (p["top"]["end_us"]-p["top"]["start_us"])/1000) < 1e-9, "baseline wall")
    cases = [replay(p, "erase")]
    for slots in (1, 2):
        cases += [replay(p, "independent", slots),
                  replay(p, "owner3", slots, local_logical_gb_s=758)]
        for bw in (3.4, 5.7, 10):
            cases.append(replay(p, "owner0", slots, transfer_gib_s=bw))
        for owner in (1, 2):
            cases.append(replay(p, f"owner{owner}", slots, transfer_gib_s=5.7))
    cases.append(replay(p, "owner0", 2, transfer_gib_s=5.7, copy_full=True))
    return {"request": request, "prompt_tokens": p["top"]["rows"]+1,
            "baseline": compact(baseline), "calibration_max_error_us": max(errors),
            "service_host_ms": [sum(x)/1000 for x in p["service"]],
            "callback_host_ms": sum(p["callback"])/1000,
            "callback_by_chunk_ms": [x/1000 for x in p["callback"]],
            "return_inference": p["return_inference"], "transfer_rows": cases[1]["copy_rows"],
            "scenarios": [{**compact(r), "modeled_wall_saving_ms": baseline["wall_ms"]-r["wall_ms"],
                           "modeled_inverse_time_ratio": baseline["wall_ms"]/r["wall_ms"]} for r in cases]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    need(not args.out.exists(), "fresh output required")
    os.umask(0o077)
    m = json.loads(args.manifest.read_text())
    need(m["schema"] == "qwen4.mtp_schedule.inputs.v1", "input schema")
    def verify():
        for name, pin in m["files"].items():
            p = Path(pin["path"])
            need(p.is_file() and p.stat().st_size == pin["bytes"] and digest(p) == pin["sha256"], "input changed: " + name)
    verify()
    for field, length in (("source_commit", 40), ("elf_sha256", 64)):
        need(re.fullmatch(r"[0-9a-f]{%d}" % length, m[field]), "identity format")
    identity = json.loads(Path(m["files"]["identity"]["path"]).read_text())
    arms = [arm for arm in identity["plan"]["arms"] if arm["name"] == m["arm"]]
    need(len(arms) == 1 and all(arms[0][k] == m[k] for k in ("source_commit", "elf_sha256")), "arm identity binding")
    def argument(flag):
        need(identity["args"].count(flag) == 1, "one argument required: " + flag)
        return identity["args"][identity["args"].index(flag) + 1]
    for flag, value in (("--layer-split", "10,20,30"), ("--kv", "int8"), ("--kv-resident", "0"),
                        ("--max-context", "350000"), ("--prefill", "4096"), ("--prefill-pipe", "512"),
                        ("--pipeline-windows", "0"), ("--spec", "4"), ("--mtp-window", "32768"),
                        ("--prompt-cache", "0")):
        need(argument(flag) == value, "calibrated policy changed: " + flag)
    need(identity["per_request_pipe"] is None and identity["plan"]["cap"] == 32, "trace request policy")
    records = parse(Path(m["files"]["trace"]["path"]).read_text().splitlines())
    requests = json.loads(Path(m["files"]["requests"]["path"]).read_text())
    host = json.loads(Path(m["files"]["host_summary"]["path"]).read_text())
    results = [analyze(records, rid) for rid in m["request_ids"]]
    for result in results:
        matches = [r for r in requests if r["n"] == result["prompt_tokens"]]
        need(len(matches) == 1 and matches[0]["reused"] == 0 and matches[0]["resume"] == 0 and
             matches[0]["cap"] == 32, "actual cold request binding")
        hs = [r for r in host["requests"] if r["request"] == result["request"]]
        need(len(hs) == 1 and hs[0]["wall_ms"] == result["baseline"]["wall_ms"], "independent host summary wall")
        need([r["service_host_ms"] for r in hs[0]["owners"]] == result["service_host_ms"], "independent owner services")
        result["input_sha256"] = matches[0]["input_sha256"]
        result["diagnostic_cap"] = matches[0]["cap"]
    output = {"schema": "qwen4.mtp_schedule.counterfactual.v1", "status": "CPU_COUNTERFACTUAL_NOT_MEASURED",
              "manifest_sha256": digest(args.manifest), "script_sha256": digest(__file__),
              "source_commit": m["source_commit"], "elf_sha256": m["elf_sha256"],
              "requests": results,
              "limits": ["Exact baseline replay is calibration, not independent prediction validation.",
                         "Owner service and callback costs are host intervals, not GPU busy cycles.",
                         "Exclusive same-GPU resource scenarios use inclusive host service as a serialization proxy.",
                         "Independent MTP resource is an optimistic hypothetical, not an extra available GPU.",
                         "Only new snapshot traffic is added; its bandwidth and shared-link interference are unmeasured.",
                         "Final MTP completion is required; checkpoint/STOP/park/native decode implementation is not simulated.",
                         "No measured clean PP is multiplied by these modeled ratios."]}
    verify()
    with args.out.open("x") as f:
        json.dump(output, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(json.dumps({"status": output["status"], "out_sha256": digest(args.out),
                      "cases": len(output["requests"])}))


if __name__ == "__main__":
    main()
