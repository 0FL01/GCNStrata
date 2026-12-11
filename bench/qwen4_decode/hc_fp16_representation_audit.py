#!/usr/bin/env python3
"""Host-only, complete80-half proof for the HC FP16-weight candidate."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    pattern = re.compile(r"blk\.(\d+)\.hc_(attn|ffn)_(down|up|inject)\.weight")
    tensors = []
    seen = set()
    for line in (args.pack / "index.txt").read_text().splitlines():
        fields = line.split()
        if len(fields) < 9:
            continue
        match = pattern.fullmatch(fields[0])
        if not match or not 0 <= int(match[1]) < 40:
            continue
        identity = (int(match[1]), match[2], match[3])
        assert identity not in seen, "duplicate HC tensor"
        seen.add(identity)
        file, kind, offset, count = map(int, fields[1:5])
        k, m = int(fields[7]), max(1, int(fields[8]))
        assert (k, m) == {"down": (8192, 256), "up": (256, 8192), "inject": (8192, 4)}[match[3]]
        assert file in (0, 3) and kind in (1, 4)
        assert count == k * m * (2 if kind == 4 else 4)
        with (args.pack / ("dense.bin" if file == 0 else "extra.bin")).open("rb") as inp:
            inp.seek(offset)
            raw = inp.read(count)
        assert len(raw) == count
        if kind == 4:
            original = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            original = np.frombuffer(raw, dtype="<f4")
            assert not np.any(original.view(np.uint32) & 65535), "source is not exact BF16"
        assert np.isfinite(original).all(), "nonfinite original HC weight"
        with np.errstate(over="ignore", invalid="ignore"):
            restored = original.astype(np.float16).astype(np.float32)
        changed = int(np.count_nonzero(restored.view(np.uint32) != original.view(np.uint32)))
        nonzero = np.abs(original[original != 0])
        error = float(np.max(np.abs(restored - original)))
        tensors.append({"tensor": fields[0], "source_tensor_sha256": hashlib.sha256(raw).hexdigest(),
                        "elements": int(original.size), "changed_elements": changed,
                        "max_abs_error": error if np.isfinite(error) else None,
                        "fp16_nonfinite_elements": int(np.count_nonzero(~np.isfinite(restored))),
                        "max_abs_weight": float(np.max(np.abs(original))),
                        "min_abs_nonzero": float(nonzero.min()) if nonzero.size else 0.0})
    expected = {(layer, half, projection) for layer in range(40)
                for half in ("attn", "ffn") for projection in ("down", "up", "inject")}
    assert seen == expected, "requires all original40 layers and both HC halves"
    changed = sum(row["changed_elements"] for row in tensors)
    report = {"kind": "full80_half_HC_weight_FP16_audit", "host_only": True,
              "conversion": "original BF16 bits -> FP32 -> RN16 -> FP32; uint32 bit comparison",
              "layers": 40, "halves": 80, "tensors": len(tensors),
              "elements": sum(row["elements"] for row in tensors), "changed_elements": changed,
              "weight_conversion_bit_exact": changed == 0, "performance_claim": False,
              "AgentOps_qualified": False, "tensor_evidence": tensors}
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "tensor_evidence"}))
    return 0 if changed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
