"""Index original Q8_0 HC tensors; optionally validate the actual body frames."""
import argparse
from pathlib import Path

import gguf
import numpy as np

from hc_capture import read_hc_capture


def main():
    p = argparse.ArgumentParser()
    p.add_argument('gguf', type=Path)
    p.add_argument('--frames', type=Path)
    args = p.parse_args()
    reader = gguf.GGUFReader(args.gguf)
    tensors = {t.name: t for t in reader.tensors}
    offsets = []
    for layer in range(40):
        for half in ('attn', 'ffn'):
            for part, k, m in [('down', 8192, 256), ('inject', 8192, 4), ('up', 256, 8192)]:
                name = f'blk.{layer}.hc_{half}_{part}.weight'
                t = tensors[name]
                if (t.tensor_type != gguf.GGMLQuantizationType.Q8_0 or tuple(t.shape) != (k, m)
                        or t.n_bytes != k * m // 32 * 34):
                    raise ValueError(name)
                offsets.append((name, t.data_offset, t.n_bytes))
    if args.frames:
        seen = set()
        for path in sorted(args.frames.glob('hc-*-t2.bin')):
            frame = read_hc_capture(path)
            h, arrays = frame['meta'], frame['arrays']
            layer, half = h['layer'], h['half']
            stem = f"blk.{layer}.hc_{('attn', 'ffn')[half]}_"
            norm = tensors[stem + 'norm.weight'].data
            if h['T'] != 2 or not h['inject'] or not np.array_equal(norm, arrays['norm']):
                raise ValueError(f'not a matching T2 body frame: {path.name}')
            if layer == half == 0:
                # Actual Swift first HC input is the token embedding broadcast to all four channels.
                table = tensors['token_embd.weight']
                ids = list(arrays['tokens'])
                if h['apply_mask'] or min(ids) < 0 or max(ids) >= len(table.data):
                    raise ValueError('initial HC contract')
                x = gguf.dequantize(table.data[ids], table.tensor_type)
                if not np.array_equal(np.tile(x, (1, 4)).ravel(), arrays['R']):
                    raise ValueError('Swift embedding does not match initial HC residual')
            seen.add((layer, half, h['window']))
        if not {(l, h, w) for l in (0, 3, 20, 39) for h in (0, 1) for w in (5, 6)} <= seen:
            raise ValueError('incomplete A/B body fixture')
    for row in offsets:
        print(*row)


if __name__ == '__main__':
    main()
