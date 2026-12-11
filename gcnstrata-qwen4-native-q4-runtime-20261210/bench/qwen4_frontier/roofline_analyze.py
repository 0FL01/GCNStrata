#!/usr/bin/env python3
"""CPU-only analysis of a complete roofline_probe JSONL; no GPU or sysfs access."""
import argparse
import json
import math
import statistics
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def union_length(intervals):
    """Union on ONE aligned timestamp domain/device, never a sum of event durations."""
    total, end = 0, None
    for start, stop in sorted(intervals):
        require(math.isfinite(start) and math.isfinite(stop) and 0 <= start <= stop,
                "invalid interval")
        if end is None or start >= end:
            total += stop - start
        elif stop > end:
            total += stop - end
        end = max(stop, end if end is not None else stop)
    return total


def qwen4_subset_work():
    """Geometry-only useful MAC work. Excludes attention/recurrence/MTP/etc.; not full model FLOPs."""
    dense = 30 * 2 * (8192 * 2048 + 4096 * 2048 + 2048 * 4096)
    dense += 10 * 2 * (8192 * 2048 + 2 * 512 * 2048 + 2048 * 4096)
    hc = 80 * 2 * (256 * 8192 + 8192 * 256 + 4 * 8192)
    routed = 40 * 8 * 2 * (2 * 512 * 2048 + 2048 * 512)
    return {"native_dense_flop_per_token": dense, "hc_flop_per_token": hc,
            "routed_useful_mac_ops_per_token": routed}


def stats(values):
    if not values:
        return None
    require(all(math.isfinite(x) for x in values), "nonfinite statistics")
    return {"count": len(values), "min": min(values), "median": statistics.median(values),
            "max": max(values)}


def analyze(rows):
    require(rows and rows[-1] == {"kind": "complete", "exact": True},
            "incomplete run or failed numerical oracle")
    configs = [r for r in rows if r["kind"] == "config"]
    require(len(configs) == 1 and configs[0]["schema"] in (1, 2), "config/schema")
    cfg = configs[0]
    mode, reps = cfg["mode"], cfg["reps"]
    require(mode in ("hpa", "fdot2", "sdot4", "sdot8", "udot8", "hbm"), "unknown mode")
    single_wave = cfg.get("single_wave", False)
    instructions = cfg.get("instructions_per_thread_iteration", 16)
    if cfg["schema"] == 1:
        require(not single_wave and cfg["accumulators"] == 16, "legacy geometry")
    require(type(single_wave) is bool and instructions == 16 and cfg["accumulators"] in (1, 16),
            "instruction/dependency geometry")
    require(not single_wave or cfg["accumulators"] == 1, "single wave requires one accumulator")
    require(cfg["accumulators"] != 1 or cfg["iterations"] <= 65536, "dependent oracle range")
    require(mode != "hbm" or (not single_wave and cfg["accumulators"] == 16), "HBM geometry")
    require(cfg["threads_per_block"] == (64 if single_wave else 256) and
            1 <= cfg["blocks_per_cu"] <= 16 and 16 <= cfg["iterations"] <= 1048576,
            "probe geometry/iteration scope")
    devs = [r for r in rows if r["kind"] == "device"]
    ids = {d["device"] for d in devs}
    require(len(ids) == len(devs) == cfg["gpu_count"] and len(ids) in (1, 4), "device identity")
    require(len({d["bdf"] for d in devs}) == len(devs), "duplicate physical GPU")
    groups = [r for r in rows if r["kind"] == "group"]
    require(len(groups) == reps and {g["rep"] for g in groups} == set(range(reps)), "missing/duplicate groups")
    samples = [r for r in rows if r["kind"] == "sample"]
    require(len(samples) == reps * len(ids), "sample count")
    require({(s["rep"], s["device"]) for s in samples} == {(r, d) for r in range(reps) for d in ids},
            "missing/duplicate sample")
    oracles = [r for r in rows if r["kind"] == "oracle"]
    require(len(oracles) == len(ids) and {r["device"] for r in oracles} == ids and
            all(r["words"] > 0 and r["different_words"] == 0 for r in oracles), "oracle coverage")
    for g in groups:
        require(g["begin_ns"] <= g["queued_ns"] < g["end_ns"], "host timestamp ordering")
    group_by_rep = {g["rep"]: g for g in groups}
    for s in samples:
        g = group_by_rep[s["rep"]]
        require(g["begin_ns"] <= s["submit_ns"] <= s["queued_ns"] <= s["observed_done_ns"] <= g["end_ns"],
                "sample host timestamp ordering")
        require(math.isfinite(s["event_ms"]) and s["event_ms"] > 0, "event duration")
    scale = 1e9 if mode == "hbm" else 1e12
    result = {"mode": mode, "source_commit_claim": cfg["source_commit"], "gpu_count": len(ids),
              "single_wave_dependency_probe": single_wave,
              "accumulators": cfg["accumulators"], "instructions_per_thread_iteration": instructions,
              "unit": "logical_copy_GB_s" if mode == "hbm" else ("TFLOP_s" if mode in ("hpa", "fdot2") else "TOP_s"),
              "devices": [], "notes": [
                  "Bind this source claim to a clean source/tree, probe ELF and compiler manifest externally.",
                  "Clock readbacks are sparse observations, not cycle-integrated clocks or strict frequency bounds.",
                  "One-GPU and simultaneous-four-GPU controls are separate operating conditions.",
                  "HIP event durations from different devices do not form a common timestamp axis.",
                  "HBM copy counts logical read+write bytes, not measured physical DRAM transactions.",
                  "Single-wave chain time includes loop/launch/writeback overhead; it is not an isolated instruction-cycle measurement."]}
    total_work = 0
    for d in sorted(devs, key=lambda x: x["device"]):
        require(d["cu"] == 60 and d["wave"] == 64 and
                (d["arch"] == "gfx906" or d["arch"].startswith("gfx906:")) and
                d["blocks"] == (1 if single_wave else 60 * cfg["blocks_per_cu"]), "device scope")
        if mode == "hbm":
            expected = cfg["batch"] * cfg["copy_mib"] * 1024**2 * 2
        else:
            expected = cfg["batch"] * d["blocks"] * cfg["threads_per_block"] * instructions * cfg["iterations"]
            expected *= 2 if mode == "hpa" else 4 if mode == "fdot2" else 8 if mode == "sdot4" else 16
        require(expected == d["work_units_per_sample"], "instruction/byte count mismatch")
        total_work += expected
        times = [s["event_ms"] for s in samples if s["device"] == d["device"]]
        clocks = [c for c in rows if c["kind"] == "clock" and c["device"] == d["device"] and
                  any(g["begin_ns"] <= c["begin_ns"] <= c["end_ns"] <= g["end_ns"] for g in groups)]
        sclk = [c["sclk_hz"] for c in clocks if c["sclk_hz"] > 0]
        mclk = [c["mclk_hz"] for c in clocks if c["mclk_hz"] > 0]
        model = ([d["cu"] * 64 * (2 if mode == "hpa" else 4 if mode == "fdot2" else 8 if mode == "sdot4" else 16) * f / 1e12 for f in sclk]
                 if mode != "hbm" else [2 * f * d["memory_bus_bits"] / 8 / 1e9 for f in mclk])
        resource_rows = [r for r in rows if r["kind"] == "compiled_resources" and r["device"] == d["device"]]
        if cfg["schema"] == 2:
            require(len(resource_rows) == 1 and resource_rows[0]["occupancy_blocks_per_CU"] > 0,
                    "compiled resource coverage")
            words = (cfg["copy_mib"] * 1024**2 // 4 if mode == "hbm" else
                     d["blocks"] * cfg["threads_per_block"] * cfg["accumulators"])
            require(next(o for o in oracles if o["device"] == d["device"])["words"] == words,
                    "full output oracle extent")
        result["devices"].append({"device": d["device"], "bdf": d["bdf"], "work_units_per_sample": expected,
                                  "compiled_resources": resource_rows[0] if resource_rows else None,
                                  "event_ms": stats(times), "rate": stats([expected / (t * .001) / scale for t in times]),
                                  "sampled_sclk_hz": stats(sclk), "sampled_mclk_hz": stats(mclk),
                                  "sampled_power_uw": stats([c["power_uw"] for c in clocks if c["power_uw"] >= 0]),
                                  "sampled_temperature_mc": stats([c["temperature_mc"] for c in clocks if c["temperature_mc"] >= 0]),
                                  "sensor_read_ns": stats([c["end_ns"] - c["begin_ns"] for c in clocks]),
                                  "conditional_issue_or_HBM_wire_model_at_sampled_clocks": None if single_wave else stats(model),
                                  "chain_ns_per_vector_instruction_including_overhead":
                                      stats([t * 1e6 / (cfg["batch"] * cfg["iterations"] * instructions) for t in times])
                                      if single_wave else None,
                                  "model_is_measured_ceiling": False})
    spans = [(g["end_ns"] - g["begin_ns"]) / 1e6 for g in groups]
    result["system_host_span_ms"] = stats(spans)
    result["system_work_over_host_span_rate"] = stats([total_work / (t * .001) / scale for t in spans])
    result["submission_fraction"] = stats([(g["queued_ns"] - g["begin_ns"]) /
                                            (g["end_ns"] - g["begin_ns"]) for g in groups])
    result["sum_device_event_ms_NOT_wall"] = sum(s["event_ms"] for s in samples)
    result["measured_host_span_sum_ms"] = sum(spans)
    result["needs_longer_batches"] = result["submission_fraction"]["max"] > .1
    result["missing_same_window_clock_samples"] = any(d["sampled_sclk_hz"] is None or
                                                       (mode == "hbm" and d["sampled_mclk_hz"] is None)
                                                       for d in result["devices"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jsonl", type=Path)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.jsonl.read_text().splitlines() if line.strip()]
    print(json.dumps(analyze(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
