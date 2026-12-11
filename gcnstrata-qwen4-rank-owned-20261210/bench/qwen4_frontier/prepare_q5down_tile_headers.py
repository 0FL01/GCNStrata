#!/usr/bin/env python3
"""Three isolated Q5_K down/J64 tiles; no GGML or serving source mutation."""
import argparse
import hashlib
import json
from pathlib import Path

from prepare_wave8_headers import PINS

BENCH_PINS = {
    "mmq_real_probe.cpp": "ac8c42c1833f598dbaf8115fb461b285cf68c853f928d37be3bbe28b0220744b",
    "mmq_bucketed_probe.cu": "518299bcaa4f4d54154aedac6ce47ffe560ebd075761da5bf0415a670cdc57e6",
}
OLD = b"    CASE(GGML_TYPE_Q5_K, 512, 2, 128,  64, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K, false, false);"
VARIANTS = {"control": (128, 512), "i64w4": (64, 256), "i64w8": (64, 512)}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def once(data, old, new):
    if data.count(old) != 1:
        raise ValueError("Expected unique source anchor: " + old.decode()[:100])
    return data.replace(old, new, 1)


def transform(data, bench, variant):
    if variant not in VARIANTS:
        raise ValueError("unknown Q5 down tile variant")
    for names, pins in ((data, PINS), (bench, BENCH_PINS)):
        if set(names) != set(pins):
            raise ValueError("complete pinned source set required")
        for name, expected in pins.items():
            if sha(names[name]) != expected:
                raise ValueError("Pinned source mismatch: " + name)
    height, threads = VARIANTS[variant]
    new = ("    CASE(GGML_TYPE_Q5_K, %d, 2, %3d,  64, GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_1, MMQ_ITER_K, false, false);"
           % (threads, height)).encode()
    generated = dict(data)
    generated["mmq-config-gcn.cuh"] = once(data["mmq-config-gcn.cuh"], OLD, new)

    # Keep the original per-group J selection, including its original LDS price.
    # Only the submitted Q5/J64 tile changes; other types and widths are exact.
    device = once(bench["mmq_bucketed_probe.cu"],
        b"        const auto c = ggml_cuda_mmq_get_config(type,j,false,cc);",
        b"        auto c = ggml_cuda_mmq_get_config(type,j,false,cc);\n"
        b"        if(type == GGML_TYPE_Q5_K && j == 64) { c.I = 128; c.nthreads = 512; }")
    device = once(device, b"    static_assert(I == 64 || I == 128);",
        ("    static_assert(I == 64 || I == 128);\n"
         "#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__\n"
         "    if constexpr(T == GGML_TYPE_Q5_K && J == 64) {\n"
         "        static_assert(I == %d);\n"
         "        static_assert(ggml_cuda_mmq_get_nthreads(T,J,false) == %d);\n"
         "        static_assert(ggml_cuda_mmq_get_occupancy(T,J,false) == 2);\n"
         "    }\n"
         "#endif" % (height, threads)).encode())
    device = once(device, b"    if(receipt) *receipt = BucketReceipt{};",
        b"    GGML_ASSERT(p.type != GGML_TYPE_Q5_K || (p.w_rows == 2048 && p.w_cols == 512));\n"
        b"    if(receipt) *receipt = BucketReceipt{};")
    # The generated host retains the complete original guarded numerical oracle,
    # poisoned replay and timing. Its early gate prevents accidental Q5 GU use.
    host = once(bench["mmq_real_probe.cpp"],
        b"    Data d(argv[1],argv[2],argc>=5?std::atoi(argv[4]):0);",
        ("    Data d(argv[1],argv[2],argc>=5?std::atoi(argv[4]):0);\n"
         "    if(d.dt != 13 || (d.gt != 12 && d.gt != 23) || d.n != 2048 || d.ff != 512 || d.ne != 256 || d.k != 8)\n"
         "        fail(\"Q5 down tile requires an actual Q4_K/Q5_K or IQ4_XS/Q5_K capture\");\n"
         "    const char* q5_schedule = std::getenv(\"STRATA_MMQ_PROBE_SCHEDULES\");\n"
         "    if(!q5_schedule || std::strcmp(q5_schedule,\"bucketed\") || !mmq::qwen4_resident_requested() ||\n"
         "       mmq::qwen4_compact_requested() || q4k_i64 || q4k_wave8 || q4k_expanded || q4k_lds)\n"
         "        fail(\"Q5 down tile requires only the resident bucketed schedule\");\n"
         "    std::fprintf(stderr,\"Q5DOWN_TILE variant=%s type=13 J=64 I=%d threads=%d selection=original bucketed_only=1 numerical_headers=unchanged\\n\");"
         % (variant, height, threads)).encode())
    generated.update({"q5down_probe.cpp": host, "q5down_bucketed.cu": device})
    return generated, {"variant": variant, "I": height, "threads": threads,
        "type": 13, "J": 64, "fallback": False, "K_vram": 256,
        "original_case": OLD.decode().strip(), "candidate_case": new.decode().strip(),
        "J_selection": "original including original I128/512 LDS pricing",
        "scope": "bench-only actual Q5 down; no serving selection; no device/performance claim",
        "numeric_headers_unchanged": [n for n in PINS if n != "mmq-config-gcn.cuh"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    a = ap.parse_args()
    source, bench, out = (p.resolve() for p in (a.source, a.bench, a.output))
    for original in (source, bench):
        if out == original or original in out.parents or out in original.parents:
            raise ValueError("generated output must be separate from source roots")
    data = {n: (source/n).read_bytes() for n in PINS}
    inputs = {n: (bench/n).read_bytes() for n in BENCH_PINS}
    generated, receipt = transform(data, inputs, a.variant)
    out.mkdir(parents=True, exist_ok=True)
    for n, value in generated.items():
        (out/n).write_bytes(value)
    receipt.update(kind="BENCH_ONLY_Q5_DOWN_J64_TILE", source_sha256=PINS,
        bench_source_sha256=BENCH_PINS, generated_sha256={n: sha(v) for n,v in generated.items()})
    (out/"source_manifest.json").write_text(json.dumps(receipt, indent=2, sort_keys=True)+"\n")
    print(json.dumps({k: receipt[k] for k in ("kind", "variant", "I", "threads", "scope")}))


if __name__ == "__main__":
    main()
