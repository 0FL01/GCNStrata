#!/usr/bin/env python3
"""Validate private hn/h2 capture files and add cryptographic identities.

This indexes an explicitly supplied local capture, never a production service.
It does not qualify device parity or replace the outer source/ELF/config receipt.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

BYTES = 8 * 4 * 2048 * 4


def require(ok, message):
    if not ok:
        raise ValueError(message)


def regular_bytes(path, limit):
    require(path.is_file() and not path.is_symlink(), f"not a regular capture file: {path.name}")
    require(path.stat().st_size <= limit, f"capture file too large: {path.name}")
    return path.read_bytes()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(raw):
    return json.loads(raw, object_pairs_hook=unique_object)


def fnv1a64(raw):
    value = 14695981039346656037
    for byte in raw:
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return f"{value:016x}"


def index_capture(directory):
    directory = Path(directory)
    require(directory.is_dir() and not directory.is_symlink(), "not a regular capture directory")
    raw_manifest = regular_bytes(directory / "manifest.json", 16384)
    manifest = parse_json(raw_manifest)
    fixed = {"schema": "qwen4_mtp_hidden_capture_v1", "dtype": "float32_le", "rows": 8,
             "hc": 4, "n": 2048, "columns": 32, "decode_max_t": 4,
             "bytes_per_tensor": BYTES, "max_samples": 64,
             "hn_seam": "after_hidden_norm_before_quant",
             "h2_seam": "after_four_nc8_before_broadcast_add",
             "scope": "diagnostic_only_not_performance_evidence"}
    require(all(manifest.get(k) == v for k, v in fixed.items()), "capture geometry/schema drift")
    require(manifest.get("sample_policy") in ("first", "middle", "last"), "unknown sample policy")
    require(manifest.get("hnorm") in ("stream", "all_streams"), "unknown normalization")
    weight = manifest.get("weight", {})
    require(all(weight.get(k) == v for k, v in {
        "name": "fc_hidden.weight", "kind": "q8_0", "rows": 2048, "cols": 2048,
        "bytes": 4456448}.items()), "wrong captured weight metadata")
    require(isinstance(weight.get("offset"), int) and weight["offset"] >= 0, "invalid weight offset")
    files = {p.name for p in directory.iterdir()}
    sample_names = sorted(name for name in files if re.fullmatch(r"sample-\d{4}\.json", name))
    require(1 <= len(sample_names) <= 64, "capture must have 1..64 completed samples")
    expected = {"manifest.json"}
    samples = []
    last_seq = 0
    for i, name in enumerate(sample_names):
        stem = f"sample-{i:04d}"
        require(name == stem + ".json", "sample sequence is not contiguous")
        raw_record = regular_bytes(directory / name, 16384)
        record = parse_json(raw_record)
        require(record.get("sample") == i and record.get("sample_rows") == 8 and
                record.get("completed_after_existing_sync") is True, "incomplete sample record")
        seq = record["profile_seq"]
        require(isinstance(seq, int) and seq > last_seq, "profile sequence is not increasing")
        last_seq = seq
        cell, rows, at = record["cell0"], record["callback_rows"], record["sample_cell"]
        written, skipped = record["written_rows"], record["skipped_rows"]
        require(all(isinstance(v, int) for v in (cell, rows, at, written, skipped)), "noninteger row metadata")
        require(cell >= 0 and rows >= 8 and cell <= at <= cell + rows - 8 and written >= 8 and
                skipped >= 0 and written + skipped == rows, "sample outside completed callback")
        require(record["prompt_rows"] > 0 and record["per_group_sync"] in (0, 1), "invalid callback metadata")
        item = dict(record)
        item["record_sha256"] = hashlib.sha256(raw_record).hexdigest()
        expected.add(name)
        for tensor in ("hn", "h2"):
            tensor_name = stem + f".{tensor}.f32"
            meta = record[tensor]
            require(meta.get("file") == tensor_name and meta.get("bytes") == BYTES, "invalid tensor path/size")
            raw = regular_bytes(directory / tensor_name, BYTES)
            require(len(raw) == BYTES, "truncated tensor")
            require(meta.get("fnv1a64") == fnv1a64(raw), "tensor fingerprint mismatch")
            require(all(math.isfinite(x[0]) for x in struct.iter_unpack("<f", raw)), "nonfinite captured tensor")
            item[tensor] = dict(meta, sha256=hashlib.sha256(raw).hexdigest(), finite=True)
            expected.add(tensor_name)
        samples.append(item)
    require(files == expected, "unexpected or incomplete capture files")
    return {"status": "CAPTURE_INDEXED_NOT_QUALIFIED", "manifest": manifest,
            "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
            "sample_count": len(samples), "samples": samples,
            "requires_outer_receipt": ["source", "ELF", "resolved_configuration", "input_token_ids",
                                       "actual_weight_slice", "matched_owner_trajectory_raw_MTP_parity"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        require(not args.output.resolve().is_relative_to(args.directory.resolve()),
                "write the index outside the immutable capture directory")
        result = index_capture(args.directory)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"capture index failed: {exc}\n")
    print(json.dumps({"status": result["status"], "sample_count": result["sample_count"]}))


if __name__ == "__main__":
    main()
