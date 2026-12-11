#!/usr/bin/env python3
"""Additional strict drafter-KV gate for qualify.py state arms; no GPU access.

Unlike the general observer policy, this MTP-only experiment must preserve its
entire legacy MTP hash range. This supplements all-owner/trajectory qualification.
"""
import argparse
import hashlib
import json
from pathlib import Path

FNV_EMPTY = f"{1469598103934665603:016x}"


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    need(len({r["case"] for r in records}) == len(records), "duplicate case labels")
    return {r["case"]: r for r in records}


def mtp_state(row):
    frames = row["states"]
    need(len(frames) == 4, row["case"] + ": four owner frames required")
    result = []
    for frame in frames:
        owner, state = frame["owner"], frame["state"]
        result.append({k: owner[k] for k in ("owner", "device", "layers")})
        result[-1].update(L=state["L"], mtp=state["mtp"])
    need([x["owner"] for x in result] == ["0", "1", "2", "3"], "owner order")
    need(sum(x["mtp"] != FNV_EMPTY for x in result) == 1, "exactly one drafter owner must be observed")
    return result


def compare(reference, candidate, min_cold):
    need(reference.keys() == candidate.keys(), "case coverage differs")
    checked, skipped = [], []
    longest_cold = 0
    for case, a in reference.items():
        b = candidate[case]
        need(a["input_sha256"] == b["input_sha256"], case + ": input IDs differ")
        if a["finish"] == "cancel" or b["finish"] == "cancel":
            need(a["finish"] == b["finish"] == "cancel", case + ": cancellation differs")
            same = (a["generated"], a["read_n"], a["reused"]) == (b["generated"], b["read_n"], b["reused"])
            if not same or not a["states"] or not b["states"]:
                skipped.append({"case": case, "reason": "asynchronous frontier or prefill STOP has no state frame"})
                continue
        for key in ("n", "generated", "output_sha256", "finish", "read_n", "reused", "accept", "offered"):
            need(a[key] == b[key], case + ": trajectory differs in " + key)
        left, right = mtp_state(a), mtp_state(b)
        need(left == right, case + ": drafter KV hash differs: " + json.dumps({"reference": left, "candidate": right}))
        checked.append({"case": case, "n": a["n"], "input_sha256": a["input_sha256"], "owners": left})
        if case.startswith("cold/") and a["reused"] == 0:
            longest_cold = max(longest_cold, a["n"])
    need(checked, "no comparable MTP state")
    need(longest_cold >= min_cold, "long cold prefill coverage missing")
    return {"status": "QWEN4_MTP_PREFILL_RAW_KV_EXACT", "checked": checked, "skipped": skipped,
            "longest_cold_tokens": longest_cold, "scope": "entire legacy STATE_HASH mtp range on its physical owner",
            "first_logits_or_complete_physical_state_claim": False}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--min-cold", type=int, default=32768)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    need(not Path(a.out).exists(), "refusing to overwrite evidence")
    result = compare(load(a.reference), load(a.candidate), a.min_cold)
    result["request_files"] = {"reference_sha256": sha(a.reference), "candidate_sha256": sha(a.candidate)}
    result["identities"] = []
    for f in (a.reference, a.candidate):
        p = Path(f)
        identity, resolved = p.parent.parent / "identity.json", p.parent / "resolved.json"
        need(identity.is_file() and resolved.is_file(), "qualification identity/resolved receipts missing")
        result["identities"].append({"identity_sha256": sha(identity), "resolved_sha256": sha(resolved),
            "identity": json.loads(identity.read_text())})
    Path(a.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "checked": len(result["checked"]),
                      "skipped": len(result["skipped"]), "longest_cold_tokens": result["longest_cold_tokens"],
                      "receipt_sha256": sha(a.out)}))


if __name__ == "__main__":
    main()
