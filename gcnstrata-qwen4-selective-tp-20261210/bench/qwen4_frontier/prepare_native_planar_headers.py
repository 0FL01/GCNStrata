#!/usr/bin/env python3
"""Pinned bench-only Q6 compressed-plane loader, with original dot/fold bodies."""
import argparse
import hashlib
import json
from pathlib import Path

from prepare_wave8_headers import PINS

NAME = "ggml_cuda_mmq_load_tiles_q6_K"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def loader_extent(text):
    start = text.index("template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void " + NAME + "(")
    body = text.index("{", start)
    depth, end = 1, body + 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return start, end


def transform(text):
    a, b = loader_extent(text)
    original, replacement = text[a:b], text[a:b]
    replacements = [
        ("    constexpr int warp_size   =", "    // Qwen4 down only: two native blocks/row, 2048 rows/expert.\n"
         "    static_assert(type == GGML_TYPE_Q6_K && !fallback);\n"
         "    static_assert(MMQ_TILE_NE_K == 32 && QI6_K == 32 && MMQ_ITER_K == 256);\n"
         "    (void)stride; // Dispatch admission enforces K512/stride=2.\n"
         "    constexpr int warp_size   =", 1),
        ("        const block_q6_K * bxi = (const block_q6_K *) x + kbx0 + i*stride;",
         "        const int row = kbx0/2 + i, block = kbx0%2;", 2),
        ("        const int ql = get_int_b2(bxi->ql, txi);",
         "        const int ql = get_int_b4(x + row*272 + block*128, txi);", 1),
        ("        const int qh = get_int_b2(bxi->qh, (QI6_K/4) * (txi / (QI6_K/2)) + txi % (QI6_K/4));",
         "        const int qh = get_int_b4(x + 557056 + row*128 + block*64, (QI6_K/4) * (txi / (QI6_K/2)) + txi % (QI6_K/4));", 1),
        ("= bxi->d;", "= *reinterpret_cast<const half*>(x + 884736 + row*4 + block*2);", 2),
        ("        const block_q6_K * bxi = (const block_q6_K *) x + kbx0 + i*stride + (threadIdx.x % (MMQ_TILE_NE_K/8)) / 4;",
         "        const int row = kbx0/2 + i, block = kbx0%2;\n"
         "        const char* scales = x + 819200 + row*32 + block*16;", 1),
        ("get_int_b2(bxi->scales,", "get_int_b4(scales,", 2),
    ]
    for before, after, count in replacements:
        if replacement.count(before) != count:
            raise ValueError("native Q6 loader anchor changed: " + before)
        replacement = replacement.replace(before, after)
    if "bxi" in replacement:
        raise ValueError("unconverted native Q6 source pointer")
    return text[:a] + replacement + text[b:], original, replacement


def generate(source, output):
    source, output = source.resolve(), output.resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("shadow must be separate from source")
    blobs = {name: (source/name).read_bytes() for name in PINS}
    hashes = {name: sha(blob) for name, blob in blobs.items()}
    if hashes != PINS:
        raise ValueError("pinned MMQ dependency changed")
    altered, original, replacement = transform(blobs["mmq-load-tiles.cuh"].decode())
    blobs["mmq-load-tiles.cuh"] = altered.encode()
    blobs["qwen4_native_planar_mmq.cuh"] = b'#pragma once\n#include "mmq.cuh"\n'
    output.mkdir(parents=True, exist_ok=True)
    for name, data in blobs.items():
        (output/name).write_bytes(data)
    receipt = {
        "kind": "BENCH_ONLY_Q6_K_DOWN_NATIVE_CODE_PLANES", "source_sha256": hashes,
        "generated_sha256": {name: sha(data) for name, data in blobs.items()},
        "original_loader_sha256": sha(original.encode()),
        "candidate_loader_sha256": sha(replacement.encode()),
        "change": "Only Q6 loader source addresses and aligned 32-bit loads; native bit unpack, LDS stores, config, process tile, dot, FP32 fold and writeback unchanged",
        "guard": "Q6 down K512/N2048, gfx906 wave64, no fallback, canonical original weights retained",
    }
    (output/"source_manifest.json").write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n")
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    print(json.dumps(generate(args.source, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
