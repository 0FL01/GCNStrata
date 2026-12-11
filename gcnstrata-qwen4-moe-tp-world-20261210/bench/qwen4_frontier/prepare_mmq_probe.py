#!/usr/bin/env python3
"""Write a small offset manifest for mmq_real_probe; never copy/requantize weights."""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
from gguf_reader import GGUFFile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=pathlib.Path)
    ap.add_argument("--layer", type=int)
    ap.add_argument("--output", type=pathlib.Path)
    args = ap.parse_args()
    model = GGUFFile(args.gguf)
    tensors = {t.name: t for t in model.tensors}
    pairs = {}
    for layer in range(40):
        ts = [tensors[f"blk.{layer}.ffn_{role}_exps.weight"] for role in ("gate", "up", "down")]
        pairs.setdefault(f"{ts[0].type_name}/{ts[2].type_name}", []).append(layer)
    if args.layer is None:
        print(json.dumps(pairs, indent=2))
        return
    if args.output is None:
        ap.error("--layer requires --output")
    ts = [tensors[f"blk.{args.layer}.ffn_{role}_exps.weight"] for role in ("gate", "up", "down")]
    gate, up, down = ts
    n, ff, ne = gate.shape
    assert gate.type_id == up.type_id and up.shape == gate.shape
    assert down.shape == [ff, n, ne]
    assert (n, ff, ne) == (2048, 512, 256)
    assert (gate.type_id, down.type_id) in ((12, 13), (23, 13), (13, 14))
    offsets = [model.data_start + t.offset for t in ts]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("QWEN4_MMQ_META_V1\n" +
        f"{gate.type_id} {down.type_id} {n} {ff} {ne}\n" +
        str(args.gguf.resolve()) + "\n" + " ".join(map(str, offsets)) + "\n")
    print(json.dumps({"manifest": str(args.output), "layer": args.layer,
        "pair": [gate.type_name, down.type_name], "geometry": [n, ff, ne],
        "gguf": str(args.gguf.resolve()), "gguf_size": args.gguf.stat().st_size,
        "tensors": [{"name": t.name, "offset": off, "bytes": t.expected_bytes()}
                    for t, off in zip(ts, offsets)]}, indent=2))


if __name__ == "__main__":
    main()
