"""Private e12 corpus, full R17 target outputs, native Swift18 proposals.

bound.py --check                          # CPU only, both donor/target hashes
bound.py OUT {d16,mix18} [--own]          # new private OUT, locks required

Prefer the R17 width trajectory. On proposal divergence discard the probe,
record a fresh natural candidate schedule and replay it clean/phase/clean.
--own skips the historical probe. No draft or target tokens are replayed.
"""
import hashlib, math, sys, os, time, json, re, struct, fcntl
from pathlib import Path

R = Path("/home/radneon/strata-rd")
here = Path(__file__).parent.resolve()
source = "dce0edad7142110165a87a447e3df7cd80af08cd"
release_sha = "c6ec21c4008136e619d35f8a9d7bd881cac7c7255cea84339f6af6980a9f0be4"
sha = "953908967da90fa15e2c7580da245a7972a6a6f96f136de2d475d3499116dc2e"
preflight = sys.argv[1:] in ([], ["--check"])
PINS = {
    "d16": (
        "10e5abdfb575e818eb6b07a9a4db9702295e65393b6e26d74192ac1d03b99c01",
        R / "swift17-dymoo/Qwen4-35B-A3B-DFlash2-attn_mix-Q8_0.gguf",
        "89282031f49476e02d004559fad160a18e222f79d3306cf66e3f1818ba25ac7e",
    ),
    "mix18": (
        "caa75915ed9f01a3f8a7301e39e271797ce4247c82e42015c5fd4b70d4e4a792",
        R / "swift18-mixed/Qwen4-35B-A3B-DFlash2-attn_mix-FFNQ4.gguf",
        "463c19a1b6fc0aa78602d0286e6e1d0022855ea951504a759eda2ad4393afb9c",
    ),
}
if not __debug__ or not (preflight or (
    len(sys.argv) in (3, 4) and sys.argv[2] in PINS and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]*", sys.argv[1])
    and (len(sys.argv) == 3 or sys.argv[3] == "--own")
)):
    raise SystemExit("bound.py --check | OUT {d16,mix18} [--own]")
name = None if preflight else sys.argv[2]
force_own = len(sys.argv) == 4
readers = R / "swift18-fixed/source/bench/qwen4_decode"
sys.path[:0] = [
    str(readers),
    str(R / "warm-oracle"),
]
import profile_native as profile
import warm_oracle as w

q = profile.q
w.READERS = readers
profile.pinned(Path(profile.__file__), "5f4b3a019c26f80f9d63a1d8bc62c2367544b9344ceb6469dbb849047c28d94a", "causal reader")
profile.pinned(Path(w.__file__), "f3123d5354eb653c4eda182521b442bee0e0ed2b05498160a53b2e0148a4ab89", "warm oracle")
# Load baseline via its own checked corpus binding, not a modified reference.
rows, refs, _, _ = w.pinned_inputs()
w.ELF = R / "swift17-fixed/build/strata"
prior_sha = "6ce4b2f97af8502f42ba22959fc372c9a48d002ce017e2d5f169bf67545ea2dc"
profile.pinned(w.ELF, prior_sha, "R17 V8 diagnostic ELF")
prior_release_sha = "57eb3e1b4f078e0d03e5514a8da5f4b28f1a86109358bf02b4ca1828c829c27f"
profile.pinned(R / "swift17-edge/build/strata", prior_release_sha, "R17 release ELF")
w.ELF = R / "swift18-fixed/build/strata"
profile.pinned(w.ELF, sha, "R18 V8 diagnostic ELF")
profile.pinned(R / "swift18-release/build/strata", release_sha, "R18 release ELF")
assert w.profile is profile
prior_source = "a373079121bfcd7deb8af972087ba3875856a4df"
root = R / "pp-screen-r1"
profile.pinned(
    w.READERS / "adaptive_phase_trace.py",
    "5e4fe5de3a9ae1114385506a9968eec9c897e61b9a2f35b3f15cf40e2421a06b",
    "V8 reader",
)
profile.pinned(
    w.READERS / "compare_resident_checkpoints.py",
    "d7b59ccc60928f0cd4cc1a6bb22a179f76ed337075918d2f3f8443f76331487a",
    "checkpoint reader",
)
w.MOUNTS += (R.parent / "models-nvme/swift-qwen4-derived-r12-20261212",)
f = R / "swift13-phase/captured/release/requests.private.jsonl"
profile.pinned(
    f,
    "eb870877e1603663d60152f083fa9e68f5ff457fd35cdd685f962d6de85521ba",
    "Swift own release",
)
refs["swift"] = w.jsonl(f)
for i, (r, z) in enumerate(zip(rows, refs["swift"], strict=True)):
    assert z["input_sha256"] == q.ids_sha(r["ids"])
    r["expected_observation"] = dict(
        engine_generated=z["generated"],
        reused_tokens=z["reused"],
        fresh_tokens=z["read_n"],
        finish=z["finish"],
        output_ids_sha256=z["output_sha256"],
    )
    r["frozen_generated_cap"] = z["generated"]
base_path = root / "joint17.json"
profile.pinned(base_path, "07f2ba99cc052c2fdb21ae5ec3f7c5593e45e87bb4e2830f781023f5e1ba978c", "R17 config")
base = json.loads(base_path.read_bytes())


def stamp(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# Same target and pack pins as the native dual-donor screen. Stream the hashes
# once, then guard file identity across all arms without rereading the weights.
def arg(key):
    return Path(w.value(base["args"], key))


q.need(arg("--native") == arg("--native-dense-gguf") == Path(base["env"]["STRATA_DFLASH2_TARGET"]), "target binding")
files = {
    w.ELF: sha,
    arg("--native"): "6de969e35ca78079256815cef10c6f49f63f6b1807551bd0f40ee4f004956abf",
    arg("--ple-gguf"): "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
    arg("--expert-profile"): "2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c",
}
configs = {}
for label in PINS if preflight else [name]:
    config_sha, draft, draft_sha = PINS[label]
    path = root / (label + ".json")
    profile.pinned(path, config_sha, label)
    cfg = json.loads(path.read_bytes())
    profile.validate_cache_policy(cfg["args"], True)
    profile.clean_profile_environment(cfg["env"])
    q.need(cfg["exe"] == "/qualified-strata" and "--vision" not in cfg["args"] and "vision" not in cfg, "text route")
    q.need(not any(re.search("API_KEY|SECRET|PASSWORD|ACCESS_TOKEN", k) for k in cfg["env"]), "private env")
    expected_env = dict(base["env"], STRATA_Q4_FURNACE="1", STRATA_DYMOO="1",
                        STRATA_DFLASH2_QWEN_PROFILE="native", STRATA_DFLASH2=str(draft))
    q.need(cfg["args"] == base["args"] and cfg["env"] == expected_env, "unexpected R18 delta")
    q.need(all(cfg["env"].get(k) == "1" for k in (
        "STRATA_SWIFT_EARLY", "STRATA_SWIFT_EDGE_GU", "STRATA_EXPERT_GU_DPP", "STRATA_EXPERT_DOWN_DPP",
        "STRATA_Q4_HC_SHORT_INJECT", "STRATA_Q4_HC", "STRATA_Q4_GU_SLICE", "STRATA_GDN_FRONT_DPP",
        "STRATA_Q4_GPU_CKPT", "STRATA_HC5_Q8", "STRATA_QSA_FRONT", "STRATA_GFX906_QSA_ROW",
        "STRATA_Q5_DOWN_EXACT", "STRATA_TAIL56_EXACT", "STRATA_Q4_TARGET_TP4", "STRATA_DFLASH2_QWEN_HEAD_TP4",
    )) and cfg["env"].get("STRATA_Q4_TARGET_CHECK", "0") == "0", "R17 selection")
    files.update({path: config_sha, draft: draft_sha})
    configs[label] = cfg
pack = arg("--pack")
parts = sorted(p for p in pack.rglob("*") if p.is_file())
stamps = {p: stamp(p) for p in [*files, *parts, pack, pack / "tokenizer"]}
for path, expected_hash in files.items():
    q.need(digest(path) == expected_hash, "SHA-256 " + path.name)
manifest = "".join(f"{digest(p)}  ./{p.relative_to(pack)}\n" for p in parts)
q.need(hashlib.sha256(manifest.encode()).hexdigest() == "358659e711c9031a42e6fcb33077b9e6b90331a8246ae7fbd4a5ce88941ce017", "pack pin")


def guard_files():
    q.need(all(stamp(p) == original for p, original in stamps.items()), "file drift")


guard_files()
prior = R / "swift17-fixed/fixed01"
r17_schedule = prior / "schedule-0"
for i, digest in enumerate(
    [
        "b08ae390a3bca409eb862e1b1c596e72f15e07d0c159980bac749fca4b973da5",
        "935aee9e3c2239545d45ca91f7a82a1021973f1a102be9c7736b6e9944cf926d",
        "a7149a8eb7e72fed57f05577c670d9378a38c98eb68fc6dfed02364dc229b321",
        "cf41d3d0fd6286e6248b0eb7ec5b3cd870377ea9ad97fc3ff447b830e5ab3bc6",
    ]
):
    profile.pinned(r17_schedule / f"{i}.private.bin", digest, "R17 schedule")
old_rows = w.jsonl(
    Path(
        profile.pinned(
            prior / "0-clean/requests.private.jsonl",
            "9304cf97d72ee165440710d887d73f8305d9019d53b059f84a8c886567d7773b",
            "R17 clean",
        )
    )
)
old_path = Path(
    profile.pinned(
        prior / "1-phase/phase-analysis.private.json",
        "1fd6db70bc6f805897a3991254838063af4e4d1b13e7d0c42fea7f94513d486a",
        "R17 V8",
    )
)
old = json.loads(old_path.read_bytes())
profile.compare(refs["swift"], old_rows, warm=True)
prior_warm = {}
prior_carry = {}
for label, digest in zip(
    ("0-clean", "1-phase", "2-clean"),
    (
        "014512c01eb366c379d3e0420f833d76b4d52f676909f77ff4513f22dd9c9156",
        "4e0132384c7cd64d7a87cd79f5978cd719827c7d5d413ab5f5ab6a5d992e8c1c",
        "02c207a17f6136090bb1cbbf880c88117dfa440064d97a95dfb0954c39959133",
    ),
    strict=True,
):
    path = prior / label / "matched.private.json"
    profile.pinned(path, digest, "R17 arm")
    record = json.loads(path.read_bytes())
    q.need(record["source"] == prior_source and record["elf"] == prior_sha and record["release_elf"] == prior_release_sha and record["config"] == q.sha(base_path), "R17 arm identity")
    prior_warm[label] = record["warm"]
    prior_carry[label] = record["carry"]["warm"]

def stats(r):
    diag = r["diagnostics"]
    d = diag["dflash"]
    wd = diag["widths"]
    depth = [m[11] for line in diag["raw"] if (m := profile.DFLASH_RE.fullmatch(line))]
    q.need(
        len(depth) == 1
        and wd["cost_mode"] == "micro4-median"
        and any(x.startswith("strata dflash2: policy greedy") for x in diag["raw"]),
        "missing greedy policy or depth",
    )
    return (
        depth,
        wd["cost_samples"],
        wd["noninitial_counts"],
        *[
            d[k]
            for k in (
                "windows",
                "generated",
                "capacity",
                "asks",
                "context_rows",
                "accepted",
                "offered",
            )
        ],
    )


def check_schedule(result, schedule):
    q.need(
        set(p.name for p in schedule.iterdir())
        == {f"{i}.private.bin" for i in range(len(rows))},
        "request inventory",
    )
    timeline = []
    digests = []
    for i, (r, src) in enumerate(zip(result, rows, strict=True)):
        f = schedule / f"{i}.private.bin"
        raw = f.read_bytes()
        digests.append(q.sha(f))
        records = list(struct.iter_unpack("<5q", raw))
        d = r["diagnostics"]["dflash"]
        widths = [x[4] for x in records[1:]]
        q.need(
            len(records) == d["windows"] == d["asks"] + 1
            and sum(t - 1 for t in widths) == r["offered"]
            and [widths.count(t) for t in range(1, 9)]
            == r["diagnostics"]["widths"]["noninitial_counts"],
            "window/ask/offer histogram mismatch",
        )
        q.need(
            records[0] == (r["n"] - 1, src["ids"][-1], 0, 0, 1),
            "initial anchor mismatch",
        )
        for prev, cur in zip(records, records[1:]):
            p, a, b, steps, t = cur
            idx = p - r["n"]
            q.need(
                1 <= p - prev[0] <= prev[4]
                and 0 <= idx < len(r["tokens"])
                and a == r["tokens"][idx]
                and 1 <= t <= steps + 1 <= b == 8,
                "pending anchor, position or availability mismatch",
            )
        timeline.extend((i, p, t) for p, _, _, _, t in records)
        stats(r)  # Greedy policy and depth must be present even on a discarded probe.
        z = old_rows[i]
        q.need(r["tokens"] == z["tokens"] and r["generated"] == len(r["tokens"]) == z["generated"]
               and r["output_sha256"] == z["output_sha256"] and r["finish"] == z["finish"], "R17 target output differs")
        q.need(d["capacity"] == 0 and d["generated"] == r["generated"] and d["accepted"] == r["accept"]
               and 0 <= r["accept"] <= r["offered"] == d["offered"] and len(r["diagnostics"]["widths"]["noninitial_counts"]) == 8,
               "inconsistent adaptive counters")
        q.need(all(math.isfinite(x) and x > 0 for x in (r["tg_ms"], r["wall_ms"], r["pp_ms"], d["ask_mean_ms"])), "timing")
        q.need(
            r["resume"] == r["reused"]
            and r["read_n"] + r["reused"] == r["n"]
            and r["output_sha256"] == q.ids_sha(r["tokens"]),
            "fresh/reused or output binding mismatch",
        )
    return timeline, digests



def check_flags(env, mode, policy):
    q.need(mode in ("clean", "phase") and env.get("STRATA_SWIFT_EARLY") == "1"
           and env.get("STRATA_SWIFT_EDGE_GU") == "1"
           and env.get("STRATA_Q4_FURNACE") == env.get("STRATA_DYMOO") == "1"
           and env.get("STRATA_DFLASH2_QWEN_PROFILE") == "native"
           and env.get("STRATA_Q4_WIDTH_DIAGNOSTIC") == policy
           and (policy == "match" or (mode == "clean" and policy in ("prefer", "record"))), "early/edge/donor/width flags")
    flags = {k:v for k,v in env.items() if k.startswith("STRATA_Q4_PHASE_TRACE")}
    q.need(flags == ({"STRATA_Q4_PHASE_TRACE":"1", "STRATA_Q4_PHASE_TRACE_WARM_ONLY":"1"}
                     if mode == "phase" else {}), "phase flag leak or missing warm-only trace")
    q.need(not any(k in env for k in ("STRATA_DFLASH2_RECORD", "STRATA_DFLASH2_REPLAY")), "not a real ask")


def opportunities(i, schedule):
    records = list(struct.iter_unpack("<5q", (schedule / f"{i}.private.bin").read_bytes()))
    # The final verifier has no following ask. It may reject but cannot supply a carry.
    deltas = [b[0]-a[0] for a,b in zip(records, records[1:]) if a[4] in (4,6,8)]
    last = int(records[-1][4] in (4,6,8))
    return dict(pairs=len(deltas)+last, last_pair=last, reject1=deltas.count(1),
                reject2=deltas.count(2), logical_asks=len(records)-1)


# Release 7243effa still makes one real ask per noninitial window. Only the
# provisional body is reused. Do not equate launched or ready with consumed.
EARLY = re.compile(
    r"SWIFT_EARLY active=1 pairs=(?P<pairs>\d+) rejects=(?P<rejects>\d+) "
    r"launches=(?P<launches>\d+) ready=(?P<ready>\d+) bad=0 used=(?P<used>\d+)"
)
CARRY = re.compile(r"Q4_WIDTH_CARRY row1=(?P<row1>\d+) row2=(?P<row2>\d+)")


def check_carry(log, result, schedule):
    reports = [line for line in log.splitlines() if line.startswith(("SWIFT_EARLY", "Q4_WIDTH_CARRY"))]
    q.need(len(reports) == 2 * len(result) == 2 * len(old_rows), "missing or duplicate early reports")
    reserve = [int(free) - int(floor) - int(pending) for free, floor, pending in re.findall(
        r"target TP4: GPU0 free=(\d+) floor=(\d+) pending=(\d+)", log
    )]
    q.need(reserve and min(reserve) >= 0, "missing or insufficient PP0 headroom")
    requests = []
    for i, r in enumerate(result):
        early = EARLY.fullmatch(reports[2*i])
        carry = CARRY.fullmatch(reports[2*i+1])
        q.need(early and carry, "malformed, inactive, bad or unordered early reports")
        c = {k: int(v) for k, v in (early.groupdict() | carry.groupdict()).items()}
        o = opportunities(i, schedule)
        licensed = o["reject1"] + o["reject2"]
        q.need(c["pairs"] == o["pairs"] and licensed <= c["rejects"] <= licensed + o["last_pair"],
               "early pair/rejection trajectory mismatch")
        q.need(c["pairs"] >= c["rejects"] >= c["launches"] >= c["ready"] >= c["used"]
               and c["used"] == c["row1"] + c["row2"]
               and c["row1"] <= o["reject1"] and c["row2"] <= o["reject2"], "invalid early carry")
        logical = o["logical_asks"]
        d = r["diagnostics"]["dflash"]
        q.need(d["asks"] == logical == d["windows"] - 1, "real ask count mismatch")
        c.update(o, carry_opportunities=licensed, missed_carries=licensed-c["used"],
                 not_ready=c["launches"]-c["ready"], ready_unused=c["ready"]-c["used"],
                 fresh_bodies=logical-c["used"], reused_bodies=c["used"],
                 ask_ms_estimate=d["ask_mean_ms"] * logical)
        requests.append(c)
    warm = {k: sum(c[k] for c in requests[1:]) for k in requests[0]}
    q.need(warm["used"] > 0 and warm["ready"] >= .90 * warm["rejects"], "insufficient warm early coverage")
    warm["carry_fraction"] = warm["used"] / warm["carry_opportunities"]
    warm["ask_reuse_fraction"] = warm["used"] / warm["logical_asks"]
    warm["ready_fraction"] = warm["ready"] / warm["rejects"]
    return dict(requests=requests, warm=warm, min_pp0_headroom=min(reserve))


sys.path.insert(0, str(readers))
import adaptive_phase_trace as phase


def expected_samples(timeline):
    budget = dict.fromkeys(phase.V7_WIDTHS, 20)
    expected = []
    for window, (i, pos, t) in enumerate(timeline, 1):
        if i and budget.get(t, 0):
            budget[t] -= 1
            expected.append((window, i, pos, t))
    return expected


def identity(trace):
    return [(x["window"], x["corpus_index"], x["position"], x["T"]) for x in trace["windows"]]


r17_timeline, r17_digests = check_schedule(old_rows, r17_schedule)
q.need(old["schema"].endswith(".v8") and identity(old) == expected_samples(r17_timeline), "R17 V8 ordered samples")


read = profile.receive_profile


def observe(*a, **kw):
    before = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    args = list(a)
    args[4] = mode
    r = read(*args, **kw)
    r.update(
        raw_before_ns=before,
        raw_after_ns=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW),
    )
    return r


profile.receive_profile = observe
summaries = []
carry_by_arm = {}
original_native = q.Native


def native(cmd, *args, **kwargs):
    mounts = ["-v", f"{schedule}:/q4-width-out:rw"]
    if policy != "record":
        mounts += ["-v", f"{reference}:/q4-width-in:ro"]
    flags = [cmd[i+1] for i, x in enumerate(cmd) if x == "-e"]
    q.need(flags == [k+"="+v for k, v in sorted(env.items())], "actual environment")
    q.need(cmd[cmd.index("--entrypoint"):] == ["--entrypoint", "/qualified-strata", w.IMAGE, "--serve", *cfg["args"]], "actual argv")
    q.need(f"{w.ELF}:/qualified-strata:ro" in cmd and all(f"{p}:{p}:ro" in cmd for p in w.MOUNTS), "actual mounts")
    cmd[cmd.index("--entrypoint") : cmd.index("--entrypoint")] = mounts
    return original_native(cmd, *args, **kwargs)


q.Native = native


def donor_markers(log):
    q.need("mlock of pinned host memory failed" not in log and "VERDICT16" not in log, "lock or diagnostic contamination")
    lines = log.splitlines()
    causal = [line for line in lines if line.startswith("DYMOO")]
    q.need(causal == ["DYMOO causal=1 trained=16 prefix=8 shortlist=16"] * 2, "canonical and early causal drafter activation")
    fast = [line for line in lines if line.startswith("DRAFFAST")]
    q.need(len(fast) == 1 and fast[0].startswith("DRAFFAST int8=1 planar=1 profile=native head=q8 "), "native draft profile")
    furnace = sorted(line for line in lines if line.startswith("STRATA_Q4_FURNACE"))
    q.need(furnace == sorted(f"STRATA_Q4_FURNACE=1 gpu={i//10} layer={i} T2 Q4_K DPP" for i in range(8, 32)),
           "invalid Furnace owner/layer inventory")
    return causal + fast + furnace


def admission(log, result, mode):
    activation = phase.require_qsa_rows(log)
    captures = sorted(
        line for line in log.splitlines() if line.startswith("SWIFT_CAPTURE")
    )
    q.need(
        captures
        == sorted(
            f"SWIFT_CAPTURE op={op} dev={gpu}"
            for op in ("hc_direct", "route_pair", "route_dpp")
            for gpu in range(4)
        ),
        "missing or duplicate Swift graph capture: " + str(captures),
    )
    captures.extend(donor_markers(log))
    for prefix, expected in (
        ("STRATA_SWIFT_EDGE_GU", [
            "STRATA_SWIFT_EDGE_GU=1 gpu=0 T2 IQ4_XS",
            "STRATA_SWIFT_EDGE_GU=1 gpu=3 T2 Q5_K",
        ]),
        ("EXPERT_DPP", [
            f"EXPERT_DPP gpu={gpu} T=2 GU=12 Down=13 gu_dpp=0 down_dpp=1"
            for gpu in range(4)
        ] + [
            "EXPERT_DPP gpu=0 T=2 GU=23 Down=13 gu_dpp=1 down_dpp=1",
            "EXPERT_DPP gpu=3 T=2 GU=13 Down=14 gu_dpp=1 down_dpp=1",
        ]),
        ("STRATA_Q4_GU_SLICE", [
            f"STRATA_Q4_GU_SLICE=1 layer={layer} T2 Q4_K down5=1"
            for layer in range(8, 32)
        ]),
        ("GDN_FRONT_DPP", [
            f"GDN_FRONT_DPP gpu={gpu} cols={cols}"
            for gpu in range(4) for cols in (1, 2)
        ]),
    ):
        lines = sorted(line for line in log.splitlines() if line.startswith(prefix))
        q.need(lines == sorted(expected), f"invalid {prefix} capture inventory: {lines}")
        captures.extend(lines)
    # The release keeps per-layer HC reporting off. Do not enable it for timing
    # or mistake the short-inject opt-in for proof of an eligible prefill.
    q.need("Q4_HC_SHORT_INJECT device=" not in log, "unexpected HC report")
    banks = []
    for gpu in range(4):
        lo, hi = 10 * gpu, min(10 * gpu + 10, 32)
        banks.append(
            f"DOWN5_EXACT_READY dev={gpu} layers=[{lo},{hi}) down_bytes={(hi - lo) * 256 * 1130496} "
        )
    banks.append(
        f"TAIL56_EXACT_READY dev=3 layers=[32,40) tail_bytes={8 * 256 * (8192 * 16 + 2048 * 548)} "
    )
    for marker in banks + [
        "EXACT_PP4_ACTIVE down=1 tail=1 mode=head4 prefill=original",
        "target TP4: native Q8_0 4x62080 T2/4/6/8 check=0",
    ]:
        q.need(log.count(marker) == 1, "R10 bank or compact target admission mismatch")
    if mode == "phase":
        expected = []
        count = 0
        for row in result:
            count += sum(row["diagnostics"]["widths"]["noninitial_counts"][1::2])
            expected.append(count)
        actual = [
            int(line.split("=")[-1])
            for line in log.splitlines()
            if line.startswith("strata decode head split: target TP4 compact windows=")
        ]
        q.need(actual == expected, "compact TP4 count mismatch")
    else:
        q.need("Q4PHASE " not in log, "observer in matched control")
    return activation, phase.require_r10(log, result), captures


def replay_compatible(result, digests, baseline, baseline_digests):
    # Token, request, finish and prefix differences are fatal even on a probe.
    matched = profile.compare(baseline, result, warm=True)
    exact = (digests == baseline_digests and not matched["raw_adaptive_differences"]
             and matched["output_ids_and_spec_counters_equal"]
             and all(stats(r) == stats(b) for r, b in zip(result, baseline, strict=True)))
    return exact, matched


if preflight:
    for label, cfg in configs.items():
        for mode, policy in (("clean", "prefer"), ("clean", "record"), ("clean", "match"), ("phase", "match")):
            check_flags(dict(cfg["env"], STRATA_Q4_WIDTH_DIAGNOSTIC=policy, **profile.MODE_ENV[mode]), mode, policy)
        print(label, "config and donor OK", PINS[label][2])
    print("R17 reference OK:", len(r17_timeline), "windows,", len(old["windows"]), "V8 samples; R18 pins OK", sha)
    sys.exit()

os.umask(0o077)
leases = [p.open("a") for p in (R / "gpu.lock", R.parent / "gpu.lock")]
for lease in leases:
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
w.gpu_guard(leases[0].fileno())
out = here / sys.argv[1]
out.mkdir(mode=0o700)
cfg = configs[name]
w.MOUNTS += (PINS[name][1],)
reference, baseline, baseline_digests = r17_schedule, old_rows, r17_digests
# Prefer the measured historical sequence. A probe that lost its alignment is
# never a natural capture or a timing control: restart in a fresh native process.
plan = [(0, "clean", "prefer"), (1, "phase", "match"), (2, "clean", "match")]
own_plan = [("natural", "clean", "record"), (0, "clean", "match"), *plan[1:]]
if force_own:
    plan = own_plan.copy()
paired_rows = []
while plan:
    ordinal, mode, policy = plan.pop(0)
    arm = out / (str(ordinal) + "-" + mode)
    schedule = out / f"schedule-{ordinal}"
    schedule.mkdir(mode=0o700)
    print(name, arm.name, policy, flush=True)
    env = dict(cfg["env"], STRATA_Q4_WIDTH_DIAGNOSTIC=policy, **profile.MODE_ENV[mode])
    check_flags(env, mode, policy)
    guard_files()
    w.gpu_guard(leases[0].fileno())
    result, startup = w.one_arm(arm, "clean", 0, cfg["args"], env, rows)
    guard_files()
    log = (arm / "native.private.log").read_text()
    activation, r10, captures = admission(log, result, mode)
    parity = profile.compare(refs["swift"], result, warm=True)
    timeline, digests = check_schedule(result, schedule)
    carry = check_carry(log, result, schedule)
    r17_exact, r17_match = replay_compatible(result, digests, old_rows, r17_digests)
    diverged = log.splitlines().count("Q4_WIDTH_DIVERGED")
    q.need(diverged == (sum(a != b for a, b in zip(digests, r17_digests, strict=True)) if policy == "prefer" else 0),
           "unexplained replay divergence")
    if policy == "prefer" and not r17_exact:
        q.need(diverged or any(r["accept"] != z["accept"] or stats(r)[0] != stats(z)[0]
                               for r, z in zip(result, old_rows, strict=True)),
               "non-proposal R17 statistics mismatch")
        q.dump(arm / "discarded.private.json", dict(reason="R17 proposal trajectory differs", target=r17_match,
                                                     schedule_sha256=digests, carry=carry))
        arm.rename(out / "discarded-r17-probe")
        schedule.rename(out / "discarded-r17-schedule")
        print("R17 trajectory incompatible; discarding probe and recording natural widths", flush=True)
        plan = own_plan.copy()
        continue
    if policy == "record":
        reference, baseline, baseline_digests = schedule, result, digests
    exact, matched = replay_compatible(result, digests, baseline, baseline_digests)
    q.need(exact, "clean schedule parity failed")
    measured = profile.summarize(result[1:])
    q.need(
        (measured["generated"], measured["read_n"], measured["reused"])
        == (1235, 2761, 4126),
        "Swift warm scope",
    )
    if policy != "record":
        summaries.append(measured)
        paired_rows.append(result)
        carry_by_arm[arm.name] = carry["warm"]
    print("warm carry", carry["warm"], flush=True)
    print(measured["pooled_tg_tps"], measured.get("weighted_ms_per_window"), flush=True)
    q.dump(
        arm / "matched.private.json",
        dict(
            swift_captures=captures,
            matched_r17=r17_match,
            exact_r17_schedule=r17_exact,
            matched_reference=matched,
            reference="R17" if reference == r17_schedule else "natural",
            candidate=name,
            draft_sha256=PINS[name][2],
            carry=carry,
            r10_admission=r10,
            qsa_row_activation=activation,
            parity=parity,
            width_policy=policy,
            schedule_sha256=digests,
            stats_and_trajectory_checked=True,
            source=source,
            observer_base="aedeec5ce57e9ab9bb87c8eae474b683e1ca101e",
            release_elf=release_sha,
            short_inject_requested=True,
            elf=sha,
            config=q.sha(root / (name + ".json")),
            warm=measured,
            original_corpus=w.PIN[w.CORPUS],
        ),
    )
    if mode == "phase":
        reqs = [
            dict(
                corpus_index=row["corpus_index"],
                input_tokens=row["n"],
                generated=row["generated"],
                reused=row["reused"],
                first_width=1,
                raw_before_ns=row["raw_before_ns"],
                raw_after_ns=row["raw_after_ns"],
                noninitial_counts=row["diagnostics"]["widths"]["noninitial_counts"],
            )
            for row in result
        ]
        q.dump(arm / "phase-requests.private.json", reqs)
        phase_arm = arm
arm = phase_arm
trace = phase.analyze(
    phase.parse((arm / "native.private.log").read_text()),
    reqs,
    warm=True,
    qsa_front=True,
)
trace["input_sha256"] = q.sha(arm / "native.private.log")
q.need(
    all(
        timeline[x["window"] - 1] == (x["corpus_index"], x["position"], x["T"])
        for x in trace["windows"]
    ),
    "observer does not match executed sequence",
)
q.need(
    trace["schema"].endswith(".v8")
    and all(str(t) in trace["widths"] for t in (2, 4, 6, 8)),
    "missing R10 compact width coverage",
)
q.need(identity(trace) == expected_samples(timeline), "wrong ordered warm sample inventory")
compare_r17 = baseline_digests == r17_digests and replay_compatible(baseline, baseline_digests, old_rows, r17_digests)[0]
if compare_r17:
    q.need(identity(old) == identity(trace), "R17 sample selection differs")
trace["scope"].update(
    r10_all_arm_admission=True,
    qsa_row_all_arms_four_devices=True,
    adaptive_policy_unchanged=False,
    real_ask_and_selector=True,
    forced_clean_prefix_length=True,
    all_request_stats_and_widths_matched=True,
)
q.dump(arm / "phase-analysis.private.json", trace)


def changes(a, b):
    q.need(a.keys() == b.keys(), "V8 phase inventory changed")
    return {
        k: dict(r17_ms=x, candidate_ms=b[k], delta_ms=[b[k][0] - x[1], b[k][1] - x[0]])
        for k, x in a.items()
    }


report = dict(
    scope=("Matched R17 fixed01 schedule." if compare_r17 else "Candidate-only natural schedule; R17 target identity only, no cross-schedule deltas.")
          + " 1235 warm tokens. Marked subsets overlap; bounds describe clocks, not confidence intervals.",
    candidate=name,
    draft_sha256=PINS[name][2],
    exact_r17_schedule=compare_r17,
    reference="R17" if reference == r17_schedule else "natural",
    schedule_sha256=baseline_digests,
    clean_bracket=profile.clean_bracket(*paired_rows),
    source=source,
    observer_base="aedeec5ce57e9ab9bb87c8eae474b683e1ca101e",
    release_elf=release_sha,
    elf=sha,
    config=PINS[name][0],
    r17_trace=q.sha(old_path),
    candidate_trace=q.sha(arm / "phase-analysis.private.json"),
    widths={},
    arms={},
    r17_carry_by_arm=prior_carry if compare_r17 else None,
    carry_by_arm=carry_by_arm,
)
for t, v in trace["widths"].items():
    if not compare_r17:
        report["widths"][t] = v
        continue
    u = old["widths"][t]
    d = report["widths"][t] = dict(
        samples=v["windows"],
        phases=changes(u["phase_mean_ms_bounds"], v["phase_mean_ms_bounds"]),
        groups=[],
    )
    for x, y in zip(u["groups"], v["groups"], strict=True):
        key = {k: x[k] for k in ("gpu", "row", "n")}
        q.need(all(y[k] == v0 for k, v0 in key.items()), "owner or group mismatch")
        d["groups"].append(
            dict(
                **key,
                phases=changes(x["phase_mean_ms_bounds"], y["phase_mean_ms_bounds"]),
            )
        )
for (label, a), z in zip(prior_warm.items(), summaries, strict=True):
    def metrics(m):
        return dict(
            tps=m["pooled_tg_tps"],
            **{
                f"T{i}_verify_commit_ms": m["dflash_noninitial_widths"][str(i)][
                    "verify_commit_mean_ms"
                ]
                for i in (2, 4, 6, 8)
            },
        )

    x, y = metrics(a), metrics(z)
    report["arms"][label] = dict(candidate=y)
    if compare_r17:
        report["arms"][label].update(r17=x, delta={k: y[k] - x[k] for k in x})
q.dump(out / "service-delta.json", report)
print(
    "PASS:", name, report["reference"], "schedule; R17 target outputs, ordered widths, real asks, counters, prefix accounting and phase bindings",
    flush=True,
)
