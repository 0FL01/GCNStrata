#!/usr/bin/env python3
"""Copy the exact original MMQ dependency cycle for the isolated expanded probe."""
import argparse
import hashlib
import json
from pathlib import Path

from prepare_wave8_headers import PINS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or source in output.parents or output in source.parents:
        raise SystemExit("expanded shadow must be separate from the GGML source")
    blobs = {name: (source/name).read_bytes() for name in PINS}
    hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()}
    if hashes != PINS:
        raise SystemExit("pinned MMQ dependency changed; no output written")
    blobs["qwen4_expanded_mmq.cuh"] = b'#pragma once\n#include "mmq.cuh"\n'
    output.mkdir(parents=True, exist_ok=True)
    for name, blob in blobs.items():
        (output/name).write_bytes(blob)
    receipt = {"kind": "BENCH_ONLY_Q4_K_EPHEMERAL_CODES_SHADOW", "source": str(source),
        "source_sha256": hashes,
        "generated_sha256": {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()},
        "change": "No original header changes; the new standalone kernel uses the original direct-code Q5_K dot helper with unchanged Q4_K metadata/fold order"}
    (output/"source_manifest.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
