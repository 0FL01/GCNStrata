#!/usr/bin/env python3
"""CPU-only retained-HC coverage/provenance replay. Never emits private paths.

Compile bf16_hpa_ranges.cpp on the CPU and supply --scanner. NumPy is used only
for the aggregate explanation of the FFN dynamic-range tail.
"""
import argparse
import hashlib
import json
import pathlib
import subprocess


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pins_by_basename(path, required):
    pins = {}
    for line in path.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = pathlib.PurePosixPath(name.lstrip("*")).name
        if name not in required:
            continue
        if name in pins and pins[name] != digest:
            raise ValueError("ambiguous retained basename: " + name)
        pins[name] = digest
    return pins


def weight_only_slabs(data):
    return sum(bool(s["normal"] and not s["subnormal"] and not s["nonfinite"]
                    and s["emin"] >= -14 and s["emax"] <= 15)
               for s in data["weight_slabs"])


def ffn_structure(path, t):
    import numpy as np
    bits = np.memmap(path, dtype="<u2", mode="r", shape=(t, 8192))
    exponent = ((bits >> 7) & 255).astype(np.int16)
    normal = (exponent > 0) & (exponent < 255)
    unbiased = exponent - 127
    lo = np.where(normal, unbiased, 128).min(axis=1)
    hi = np.where(normal, unbiased, -127).max(axis=1)
    tiny = normal & (unbiased < -40)
    hist = np.bincount(exponent.reshape(-1), minlength=256)
    return {
        "T": t,
        "rows_with_spread_over29": int(((hi - lo) > 29).sum()),
        "rows_with_exponent_below_minus40": int(tiny.any(axis=1).sum()),
        "values_with_exponent_below_minus40": int(tiny.sum()),
        "tiny_counts_by_contiguous_2048_columns": [
            int(tiny[:, i * 2048:(i + 1) * 2048].sum()) for i in range(4)
        ],
        "nonzero_exponent_histogram": {
            str(i - 127): int(n) for i, n in enumerate(hist)
            if i not in (0, 255) and n
        },
        "numpy_version": np.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=pathlib.Path, required=True)
    parser.add_argument("--scanner", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    source = pathlib.Path(__file__).resolve()
    repo = source.parents[2]
    evidence = repo / "bench/results/2026-12-08-qwen4-prefill-frontier"
    fixtures = args.fixtures.resolve()
    received = fixtures / "received-manifest.private.json"
    for entry in json.loads(received.read_text())["files"]:
        path = (fixtures / entry["file"]).resolve()
        if not path.is_relative_to(fixtures):
            raise ValueError("received manifest escapes fixture directory")
        if path.stat().st_size != entry["bytes"] or sha(path) != entry["sha256"]:
            raise ValueError("received fixture digest mismatch: " + path.name)
    targets = {f"blk.{layer}.hc_{half}_down.weight"
               for layer in (0, 3, 20, 39) for half in ("attn", "ffn")}
    required = {name + ".bf16" for name in targets}
    required.update(f"hc_l0_{half}_down_inject_t{t}_k8192.bf16"
                    for half in ("attn", "ffn") for t in (2560, 4096))
    pins_path = evidence / "round04/pins.sha256"
    pins = pins_by_basename(pins_path, required)
    manifest_path = fixtures / "hc-fixtures/manifest.json"
    weights = []
    for entry in json.loads(manifest_path.read_text())["tensors"]:
        if entry["name"] not in targets:
            continue
        if pathlib.Path(entry["file"]).name != entry["file"]:
            raise ValueError("tensor filename must be a basename")
        path = fixtures / "hc-fixtures" / entry["file"]
        if (entry["n"], entry["k"], entry["bytes"]) != (256, 8192, 4194304):
            raise ValueError("unexpected down geometry")
        if sha(path) != entry["sha256"] or pins.get(path.name) != entry["sha256"]:
            raise ValueError("weight differs from extraction or retained pin")
        data = json.loads(subprocess.check_output([str(args.scanner.resolve()), str(path)], text=True))
        data.update(weight_name=entry["name"], weight_sha256=entry["sha256"])
        data["weights_only_admitted_slabs"] = weight_only_slabs(data)
        weights.append(data)
    if {w["weight_name"] for w in weights} != targets or len(weights) != 8:
        raise ValueError("missing or duplicate target weight")
    paired, structures = [], []
    for t in (2560, 4096):
        for half in ("attn", "ffn"):
            w = fixtures / "hc-fixtures" / f"blk.0.hc_{half}_down.weight.bf16"
            x = fixtures / f"round03-profile-micro/hc{t}/hc_l0_{half}_down_inject_t{t}_k8192.bf16"
            xs = sha(x)
            if pins.get(x.name) != xs or x.stat().st_size != t * 8192 * 2:
                raise ValueError("activation differs from retained pin")
            data = json.loads(subprocess.check_output(
                [str(args.scanner.resolve()), str(w), str(x), str(t)], text=True))
            micro_name = (f"round03/hc-{t}-down.jsonl" if half == "attn"
                          else f"round04/hc-fused-{t}-ffn.jsonl")
            micro = evidence / micro_name
            records = [json.loads(line) for line in micro.read_text().splitlines()]
            identities = [r for r in records if r.get("kind") == "identity"]
            if len(identities) != 1:
                raise ValueError("ambiguous retained micro identity")
            identity = identities[0]
            for key in ("T", "N", "K", "weight_fnv64", "activation_fnv64"):
                if identity[key] != data[key]:
                    raise ValueError("scanner/retained identity mismatch: " + key)
            if not identity["actual_weight"] or not identity["actual_activation"]:
                raise ValueError("retained micro is not an actual-input receipt")
            data.update(half=half, weight_name=w.name, activation_name=x.name,
                        weight_sha256=sha(w), activation_sha256=xs,
                        matched_micro={"path": micro_name, "sha256": sha(micro)})
            data["weights_only_admitted_tiles"] = weight_only_slabs(data) * (t // 32)
            paired.append(data)
            if half == "ffn":
                structures.append(ffn_structure(x, t))
    capture = json.loads((evidence / "round03/identity.json").read_text())
    result = {
        "scope": "CPU full-slab coverage; effective weights and actual layer0 HC inputs; no device/performance result",
        "provenance": {
            "received_manifest_sha256": sha(received),
            "extraction_manifest_sha256": sha(manifest_path),
            "retained_round04_pins_sha256": sha(pins_path),
            "round03_capture_identity_sha256": sha(evidence / "round03/identity.json"),
            "capture_identities": {key: capture[key] for key in
                                   ("elf_sha256", "config_sha256", "fixtures_sha256", "image")},
            "capture_source_commit": None,
            "capture_source_commit_note": "absent from retained identity; this scan makes no qualification claim",
            "checks": "all received hashes; eight W against extraction and historical pins; four X against historical pins; paired full-payload historical FNV identities",
        },
        "scanner_source_sha256": sha(source.with_name("bf16_hpa_ranges.cpp")),
        "guard_source_sha256": sha(source.with_name("bf16_hpa_exact.hpp")),
        "scanner_cpu_elf_sha256": sha(args.scanner),
        "reader_source_sha256": sha(source),
        "weight_coverage": weights,
        "weights_only_coverage": {
            "gate": "W normal-half at shift0; no X range admission",
            "admitted_slabs": sum(w["weights_only_admitted_slabs"] for w in weights),
            "total_slabs": sum(len(w["weight_slabs"]) for w in weights),
            "scope": "only sampled eight down matrices; no 80-matrix or device semantic claim",
        },
        "paired_coverage": paired,
        "ffn_range_failure_structure": structures,
    }
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({"status": "pass", "weight_matrices": len(weights),
                      "pairs": [{"half": p["half"], "T": p["T"],
                                 "accepted_tiles": p["accepted_tiles"], "total_tiles": p["total_tiles"]}
                                for p in paired], "receipt_sha256": sha(args.out)}))


if __name__ == "__main__":
    main()
