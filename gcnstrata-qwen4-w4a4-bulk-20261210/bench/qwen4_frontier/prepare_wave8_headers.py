#!/usr/bin/env python3
"""Generate an isolated Q4_K/J64 eight-wave config; never modify GGML."""
import argparse
import hashlib
import json
from pathlib import Path

PINS = {
    "mmq.cuh": "50db23f5055af6e28c142fcb4c7fb16c51f7137184ebf8c0ca113ed88906851b",
    "mmq-config-gcn.cuh": "f669a723fc19d1e650de33a2852a10472a5773b0c8a3cd5b96662bc4fe6ebfe3",
    "mmq-load-tiles.cuh": "f1adb201fa40087e294c40887e62f583f6a7adf40ddca542a735774742e0ae2c",
    "mmq-vec-dot.cuh": "58e87f162ec6e4bd5d23e99aeac76f3dd0e13a6cdfe01165cae806b51fe9ae65",
    "vecdotq.cuh": "a7fd4281ad9f0a6d9373c776325411d2522e0b62ffae2c16e91e667a1af251fe",
}
# Keep the literal table edit unique: the fallback=true entry is unchanged.
OLD = b"    CASE(GGML_TYPE_Q4_K, 256, 2, 128,  64, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K, false, false);"
NEW = b"    CASE(GGML_TYPE_Q4_K, 512, 2, 128,  64, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K, false, false);"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or source in output.parents or output in source.parents:
        raise SystemExit("The shadow output must be separate from the GGML source tree")
    data = {name: (source / name).read_bytes() for name in PINS}
    hashes = {name: sha(blob) for name, blob in data.items()}
    for name, expected in PINS.items():
        if hashes[name] != expected:
            raise SystemExit(f"Pinned MMQ source mismatch: {name}: {hashes[name]}; no generated files written")
    if data["mmq-config-gcn.cuh"].count(OLD) != 1:
        raise SystemExit("Expected exactly one non-fallback Q4_K/J64 CASE")
    table = data["mmq-config-gcn.cuh"].replace(OLD, NEW, 1)
    output.mkdir(parents=True, exist_ok=True)
    # Both numerical helper headers recursively include "mmq.cuh" from their
    # own directory. Keep that whole cycle inside the shadow, with original
    # filenames and byte-identical bodies; a unique shim selects this bundle.
    generated = dict(data)
    generated["mmq-config-gcn.cuh"] = table
    generated["qwen4_wave8_mmq.cuh"] = b'#pragma once\n#include "mmq.cuh"\n'
    for name, blob in generated.items():
        (output / name).write_bytes(blob)
    receipt = {"kind": "BENCH_ONLY_Q4_K_J64_WAVE8_SHADOW", "source": str(source),
        "source_sha256": hashes, "generated_sha256": {name: sha(blob) for name, blob in generated.items()},
        "change": "Only Q4_K/J64/fallback=false nthreads 256 becomes 512; I128/J64/K256, occupancy hint 2, all numerical bodies retained",
        "original_case": OLD.decode().strip(), "candidate_case": NEW.decode().strip()}
    (output / "source_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
