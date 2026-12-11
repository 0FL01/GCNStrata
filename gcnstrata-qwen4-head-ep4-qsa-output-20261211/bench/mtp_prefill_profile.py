#!/usr/bin/env python3
"""Summarize default-off MTP prefill samples; never infer E2E wall from GPU sums."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

PREFIX = "strata mtp prefill profile: "
PHASES = ("embed", "hidden", "hc", "kv")
HOST = ("prepare", "record", "upload", "capture", "submit", "sync")


def near(actual, expected):
    return abs(actual - expected) <= 0.000003


def validate(row):
    if row["v"] != 1 or row["sample_policy"] not in ("first", "middle", "last"):
        raise ValueError("unsupported profile version or sample policy")
    for key in ("seq", "device", "cell0", "rows", "group", "groups", "full_groups", "written_rows", "skipped_rows"):
        if not isinstance(row[key], int) or row[key] < 0:
            raise ValueError(f"invalid nonnegative integer {key}")
    if row["group"] < 1 or row["written_rows"] + row["skipped_rows"] != row["rows"]:
        raise ValueError("row coverage mismatch")
    if not 0 <= row["full_groups"] <= row["groups"] <= row["written_rows"]:
        raise ValueError("executed group counts disagree")
    if row["full_groups"] * row["group"] > row["written_rows"]:
        raise ValueError("full groups exceed written rows")
    for key in ("host_total_ms", *(f"host_{p}_ms" for p in HOST)):
        if not math.isfinite(row[key]) or row[key] < 0:
            raise ValueError(f"invalid host duration {key}")
    if sum(row[f"host_{p}_ms"] for p in HOST) > row["host_total_ms"] + 0.00001:
        raise ValueError("host components exceed callback total")
    stamps = row["stamps_ns"]
    if len(stamps) != 7 or any(not isinstance(s, int) or s < 0 for s in stamps):
        raise ValueError("invalid raw GPU stamps")
    span_expected = (not row["per_group_sync"] and row["rows"] > 0) or row["groups"] > 0
    if bool(row["span_valid"]) != span_expected:
        raise ValueError("missing or unexpected callback stream span")
    if span_expected:
        if stamps[5] == 0 or stamps[6] < stamps[5]:
            raise ValueError("callback GPU stamps are not ordered")
        if not near(row["gpu_stream_ms"], (stamps[6] - stamps[5]) / 1e6):
            raise ValueError("callback GPU duration does not match raw stamps")
    elif row["gpu_stream_ms"] != -1:
        raise ValueError("unmeasured stream span reported as a duration")
    sampled = row["full_groups"] > 0
    if bool(row["sample_valid"]) != sampled:
        raise ValueError("full group exists but has no valid sample")
    if not sampled:
        if row["sample_rows"] != 0 or row["sample_cell"] != -1 or any(stamps[:5]):
            raise ValueError("short tail or stale graph advertised as a full sample")
        if any(row[f"gpu_{p}_ms"] != -1 for p in (*PHASES, "front")):
            raise ValueError("unmeasured sample reported as a duration")
        return
    if row["sample_rows"] != row["group"]:
        raise ValueError("sample is not a full graph")
    if not row["cell0"] + row["skipped_rows"] <= row["sample_cell"] <= row["cell0"] + row["rows"] - row["group"]:
        raise ValueError("sample lies outside executed rows")
    index = 0 if row["sample_policy"] == "first" else row["full_groups"] - 1 if row["sample_policy"] == "last" else row["full_groups"] // 2
    if row["sample_cell"] != row["cell0"] + row["skipped_rows"] + index * row["group"]:
        raise ValueError("sample does not match the requested full-group policy")
    if not stamps[5] <= stamps[0] <= stamps[1] <= stamps[2] <= stamps[3] <= stamps[4] <= stamps[6]:
        raise ValueError("sample GPU stamps are not ordered within the callback")
    for i, phase in enumerate(PHASES):
        value = row[f"gpu_{phase}_ms"]
        if not math.isfinite(value) or not near(value, (stamps[i + 1] - stamps[i]) / 1e6):
            raise ValueError(f"sample phase {phase} does not match raw stamps")
    if not near(row["gpu_front_ms"], (stamps[4] - stamps[0]) / 1e6):
        raise ValueError("sample front does not match raw stamps")


def stats(values):
    if not values:
        return None
    return {"count": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


def summarize(rows):
    by_shape = {}
    for row in rows:
        key = (row["device"], row["group"], row["per_group_sync"], row["sample_policy"])
        by_shape.setdefault(key, []).append(row)
    result = []
    for (device, group, per_group_sync, policy), callbacks in sorted(by_shape.items()):
        sampled = [r for r in callbacks if r["sample_valid"]]
        spans = [r for r in callbacks if r["span_valid"]]
        result.append({
            "device": device, "group": group, "per_group_sync": per_group_sync, "sample_policy": policy,
            "callbacks": len(callbacks), "full_samples": len(sampled),
            "rows": sum(r["rows"] for r in callbacks),
            "written_rows": sum(r["written_rows"] for r in callbacks),
            "skipped_rows": sum(r["skipped_rows"] for r in callbacks),
            "groups": sum(r["groups"] for r in callbacks),
            "full_groups": sum(r["full_groups"] for r in callbacks),
            "sum_callback_host_ms": sum(r["host_total_ms"] for r in callbacks),
            "sum_callback_host_components_ms": {p: sum(r[f"host_{p}_ms"] for r in callbacks) for p in HOST},
            "sum_callback_stream_spans_ms": sum(r["gpu_stream_ms"] for r in spans),
            "sample_graph_phase_ms": {p: stats([r[f"gpu_{p}_ms"] for r in sampled]) for p in (*PHASES, "front")},
            "estimated_full_group_phase_ms": {
                p: sum(r[f"gpu_{p}_ms"] * r["full_groups"] for r in sampled) for p in (*PHASES, "front")
            },
        })
    return result


def read_log(path):
    rows = []
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for line_no, line in enumerate(stream, 1):
            sha.update(line)
            text = line.decode("utf-8", errors="replace")
            if PREFIX not in text:
                continue
            try:
                row = json.loads(text.split(PREFIX, 1)[1])
                validate(row)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path.name}:{line_no}: {error}") from error
            rows.append(row)
    if not rows:
        raise ValueError(f"{path.name}: no MTP prefill profile records")
    return {"log": path.name, "sha256": sha.hexdigest(), "records": len(rows), "groups": summarize(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {
        "schema": "strata.mtp_prefill_profile.summary.v1",
        "interpretation": [
            "Measured callback host time and device stream elapsed time are distinct; stream span includes queue/host gaps.",
            "Sample phases contain timestamp-kernel overhead. Linear full-group projections are estimates and exclude tails.",
            "No summed interval is whole-request PP wall time; do not combine this diagnostic run with clean PP evidence.",
            "sync=false callbacks are unobserved. Multiple instances/devices can overlap; per-file sums are not a global critical path.",
        ],
        "files": [read_log(path) for path in args.logs],
    }
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
