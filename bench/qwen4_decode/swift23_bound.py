"""Swift23 fixed decode measurement: the actual R20 ordered schedule, no draft tape.

bound.py --check      # CPU-only pins and historical schedule
bound.py OUT four22   # strict clean/phase/clean; bound-fd.py inherits leases 9,8

Only the release and trace build change from R22. A changed trajectory is
fatal. Host PP timing covers the request, not isolated rolling or PLE work.
"""
import hashlib, math, sys, os, time, json, re, struct, fcntl
from pathlib import Path

R = Path("/home/radneon/strata-rd")
here = Path(__file__).parent.resolve()
source = "17ef87b913254b3512f107ce7c7e1a654d4aceaf"
release_sha = "1e7bc8ce9bde788d7d107fcf1da9ea9f2855fdb06e585d7730f1ea7d0e8fd43f"
sha = "044c8eb9f430af9dca9a423d210106115e5fa3c68345096912472f6e3ce84377"
preflight = sys.argv[1:] in ([], ["--check"])
model_dir = R.parent / "models-nvme/swift-dflash2-attn-mix-20261213"
draft = model_dir / "Qwen4-35B-A3B-DFlash2-attn_mix-FFNQ4.gguf"
draft_sha = "463c19a1b6fc0aa78602d0286e6e1d0022855ea951504a759eda2ad4393afb9c"
ids_path = model_dir / "agentops-98304.i32"
ids_sha = "1eb2c4ee1e6b656c1420b38ea79bc4f8f3a01292db2b84ce5cddbdd8862a80dc"
config_sha = "bb13576144a682bfdb4a765531cc0b3126ff62560f6b646524171c8c7444e1fd"
if not __debug__ or not (preflight or (
    len(sys.argv) == 3 and sys.argv[2] == "four22" and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]*", sys.argv[1])
)):
    raise SystemExit("bound.py --check | OUT four22")
name = "four22"
readers = R / "swift23-fixed/source/bench/qwen4_decode"
sys.path[:0] = [
    str(readers),
    str(R / "warm-oracle"),
]
import swift19_ids
import profile_native as profile
import warm_oracle as w

q = profile.q
w.READERS = readers
profile.pinned(Path(profile.__file__), "5f4b3a019c26f80f9d63a1d8bc62c2367544b9344ceb6469dbb849047c28d94a", "causal reader")
profile.pinned(Path(w.__file__), "f3123d5354eb653c4eda182521b442bee0e0ed2b05498160a53b2e0148a4ab89", "warm oracle")
# Load baseline via its own checked corpus binding, not a modified reference.
rows, refs, _, _ = w.pinned_inputs()
w.ELF = R / "swift20-fixed/build/strata"
prior_sha = "2a6bc42ae6a7bffc80fe53ad9eb07f2fee800e2b0c36b94c3190974a65c6e462"
profile.pinned(w.ELF, prior_sha, "R20 V8 diagnostic ELF")
prior_release_sha = "5a099b224a556e388c4a7bab6b947547392b6518b70244991290c312cbfe6465"
profile.pinned(R / "swift20-compose/build/strata", prior_release_sha, "R20 release ELF")
w.ELF = R / "swift23-fixed/build/strata"
profile.pinned(w.ELF, sha, "R23 V8 diagnostic ELF")
profile.pinned(R / "swift23-rc/build/strata", release_sha, "R23 release ELF")
assert w.profile is profile
prior_source = "580762ca8cd46e09fb1b1d00a5f28e40e88cd90c"
root = R / "pp-screen-r1"
profile.pinned(
    w.READERS / "adaptive_phase_trace.py",
    "1aca70874b210ac0583ea8bf6c4b1f1ef406ed0e3b4aff2c0230bfff0c17db2e",
    "V8 reader",
)
profile.pinned(
    w.READERS / "compare_resident_checkpoints.py",
    "e2472abcd0faa5e6eeee61998d434569657b901f0b385d17e43bf6349f1a44a3",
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
base_path = root / "r20final.json"
profile.pinned(base_path, "208f735668eba1828559c69980c83b4714a24d70d2134eaf7bcbc20c392fe3e6", "R20 config")
base = json.loads(base_path.read_bytes())
R22_FLAGS = {"STRATA_SWIFT_CYCLE": "1", "STRATA_CYCLE_RX": "1"}
profile.pinned(readers.parents[1] / "include/strata/core/swift_cycle.hpp",
               "83b6b82ce20954ffdaf78d4993887fd5d5db94b54ed45c495d4c37fedfd0116e", "cycle layout")
profile.pinned(Path(swift19_ids.__file__), "744793934852bd8da94e7bce264dca618971116baffa22eccb9f3f7fc578b439", "map reader")
q.need(swift19_ids.SHA == ids_sha and ids_path.is_file(), "missing frozen shortlist")
allowed_ids = swift19_ids.verify(ids_path)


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
path = root / "four22.json"
profile.pinned(path, config_sha, name)
cfg = json.loads(path.read_bytes())
profile.validate_cache_policy(cfg["args"], True)
profile.clean_profile_environment(cfg["env"])
q.need(cfg["exe"] == "/qualified-strata" and "--vision" not in cfg["args"] and "vision" not in cfg, "text route")
q.need(not any(re.search("API_KEY|SECRET|PASSWORD|ACCESS_TOKEN", k) for k in cfg["env"]), "private env")
q.need(not R22_FLAGS.keys() & base["env"].keys() and cfg == dict(base, env=base["env"] | R22_FLAGS),
       "expected only CYCLE and RX on R20")
q.need(cfg["env"]["STRATA_DFLASH2"] == str(draft) and cfg["env"]["STRATA_SWIFT_HEAD4_IDS"] == str(ids_path),
       "donor or shortlist path differs from mounted file")
q.need(all(cfg["env"].get(k) == "1" for k in (
    "STRATA_SWIFT_DRAFT_TILES", "STRATA_SWIFT_ROPE2", "STRATA_SWIFT_TOPK_MID",
    "STRATA_Q4_TOPK_SHORT", "STRATA_DYMOO", "STRATA_Q4_FURNACE", "STRATA_SWIFT_EARLY", "STRATA_SWIFT_EDGE_GU",
    "STRATA_EXPERT_GU_DPP", "STRATA_EXPERT_DOWN_DPP", "STRATA_Q4_HC_SHORT_INJECT", "STRATA_Q4_HC",
    "STRATA_Q4_GU_SLICE", "STRATA_GDN_FRONT_DPP", "STRATA_Q4_GPU_CKPT", "STRATA_HC5_Q8", "STRATA_QSA_FRONT",
    "STRATA_GFX906_QSA_ROW", "STRATA_Q5_DOWN_EXACT", "STRATA_TAIL56_EXACT", "STRATA_Q4_TARGET_TP4",
    "STRATA_DFLASH2_QWEN_HEAD_TP4",
)) and cfg["env"].get("STRATA_Q4_TARGET_CHECK", "0") == "0", "R20 selection")
files.update({path: config_sha, draft: draft_sha, ids_path: ids_sha})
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
prior = R / "swift20-fixed/fixed01"
r20_schedule = prior / "schedule-0"
for i, schedule_hash in enumerate(
    [
        "e5362b4ccc0747e9521f6b7236fdd07127e8d1a8c98cf4603fcc8196c1d4a106",
        "b48254f92141d96348a6f1b72431881d4a87e829b92edfc70591ec3455505fbf",
        "4370fe854067c7a9c136b6a4b00eaf0032a56f5a7c7edeb17d7eaaee6753071d",
        "5e7bcd8ee275922d6caf074d8e4d1c4eb0631ae40ec76584594f5ed4520706ac",
    ]
):
    profile.pinned(r20_schedule / f"{i}.private.bin", schedule_hash, "R20 schedule")
old_rows = w.jsonl(
    Path(
        profile.pinned(
            prior / "0-clean/requests.private.jsonl",
            "1d10750d774775ca135f16a426ab1ab2036410787600f23e5ce15db195fbe6f7",
            "R20 clean",
        )
    )
)
old_path = Path(
    profile.pinned(
        prior / "1-phase/phase-analysis.private.json",
        "a32d2def694fca79d47d98cdd895d8bb00fad9278dccddcdf3970c8c619c366a",
        "R20 V8",
    )
)
old = json.loads(old_path.read_bytes())
profile.compare(refs["swift"], old_rows, warm=True)
prior_warm = {}
prior_carry = {}
prior_head4 = {}
for label, arm_hash in zip(
    ("0-clean", "1-phase", "2-clean"),
    (
        "24083ea36f1be951a141aaead65f9e7a51aa84cba3b79d0ed926bac38125b771",
        "25fdc7417ecede33a70164979e33e5420ef4607a28d93200db02e02ae9b28cd8",
        "6c8b2efa0de117090b28c78800a6ab00f8f17809aa369056ad70f118291050d2",
    ),
    strict=True,
):
    path = prior / label / "matched.private.json"
    profile.pinned(path, arm_hash, "R20 arm")
    record = json.loads(path.read_bytes())
    q.need(record["source"] == prior_source and record["elf"] == prior_sha and record["release_elf"] == prior_release_sha and record["config"] == q.sha(base_path), "R20 arm identity")
    q.need(record["candidate"] == "r20final" and record["draft_sha256"] == draft_sha and record["shortlist_sha256"] == ids_sha, "R20 donor identity")
    prior_warm[label] = record["warm"]
    prior_carry[label] = record["carry"]["warm"]
    prior_head4[label] = record["head4"]["warm"]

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
        stats(r)  # Greedy policy and depth must be present in every arm.
        z = old_rows[i]
        q.need(r["tokens"] == z["tokens"] and r["generated"] == len(r["tokens"]) == z["generated"]
               and r["output_sha256"] == z["output_sha256"] and r["finish"] == z["finish"], "R20 target output differs")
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
    q.need(not {"STRATA_CYCLE_FEED", "STRATA_CYCLE_JOIN"} & env.keys(), "obsolete cycle overrides")
    q.need(all(env.get(k) == v for k, v in R22_FLAGS.items()) and all(env.get(k)=="1" for k in (
        "STRATA_Q4_TOPK_SHORT", "STRATA_SWIFT_DRAFT_TILES", "STRATA_SWIFT_ROPE2", "STRATA_SWIFT_TOPK_MID")),
           "R22 launch flags")
    q.need(mode in ("clean", "phase") and env.get("STRATA_SWIFT_EARLY") == "1"
           and env.get("STRATA_SWIFT_EDGE_GU") == "1"
           and env.get("STRATA_Q4_FURNACE") == env.get("STRATA_DYMOO") == "1"
           and env.get("STRATA_DFLASH2_QWEN_PROFILE") == "native"
           and env.get("STRATA_SWIFT_HEAD4_IDS") == str(ids_path)
           and env.get("STRATA_Q4_WIDTH_DIAGNOSTIC") == policy == "match", "early/edge/donor/width flags")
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


HEAD4_COUNTS = re.compile(r"DFlash2 HEAD4 compact=(\d+) backoff=(\d+) misses=(\d+)")


def expected_head4(records, members):
    # The initial verifier has no ask. A drained retry at the same position is
    # one logical ask; the 32-position cooldown counts committed rows, not asks.
    compact = backoff = misses = 0
    last_miss = None
    for pos, anchor, _, _, _ in records[1:]:
        if anchor not in members:
            last_miss = pos
            misses += 1
        if last_miss is None or pos - last_miss >= 32:
            compact += 1
        else:
            backoff += 1
    return compact, backoff, misses


def check_head4(log, result, schedule):
    lines = log.splitlines()
    active = [line for line in lines if "DFlash2 HEAD4 active:" in line]
    q.need(len(active) == 1 and re.fullmatch(
        r"strata serve: DFlash2 HEAD4 active: Q8 owners=0,1,2,3 rows=24576 prefill=[1-9]\d*", active[0]
    ), "missing or duplicate shortlist owner activation")
    q.need([line for line in lines if line.startswith("DFlash2 HEAD4 shortlist=")] ==
           ["DFlash2 HEAD4 shortlist=98304 backoff_positions=32"], "invalid HEAD4 shortlist policy")
    reports = [line for line in lines if line.startswith("DFlash2 HEAD4 compact=")]
    q.need(len(reports) == len(result) == len(old_rows), "HEAD4 request coverage")
    requests = []
    for i, (line, row) in enumerate(zip(reports, result, strict=True)):
        match = HEAD4_COUNTS.fullmatch(line)
        q.need(match, "malformed HEAD4 counters")
        counts = tuple(map(int, match.groups()))
        records = list(struct.iter_unpack("<5q", (schedule / f"{i}.private.bin").read_bytes()))
        q.need(counts == expected_head4(records, allowed_ids), "HEAD4 activation differs from actual pending anchors")
        compact, backoff, misses = counts
        q.need(compact + backoff == row["diagnostics"]["dflash"]["asks"]
               and misses <= backoff and bool(misses) == bool(backoff), "HEAD4 logical ask mismatch")
        requests.append(dict(compact=compact, backoff=backoff, misses=misses,
                             omitted_target_ids=sum(t not in allowed_ids for t in row["tokens"])))
    warm = {k: sum(c[k] for c in requests[1:]) for k in requests[0]}
    q.need(warm["compact"] > 0, "no warm shortlist execution")
    return dict(requests=requests, warm=warm)


def check_carry(log, result, schedule):
    reports = [line for line in log.splitlines() if line.startswith((
        "SWIFT_CYCLE appended=", "SWIFT_CYCLE predrain=", "SWIFT_EARLY", "Q4_WIDTH_CARRY"))]
    q.need(len(reports) == 4 * len(result) == 4 * len(old_rows), "missing or duplicate cyclic early reports")
    reserve = [int(free) - int(floor) - int(pending) for free, floor, pending in re.findall(
        r"target TP4: GPU0 free=(\d+) floor=(\d+) pending=(\d+)", log
    )]
    q.need(reserve and min(reserve) >= 0, "missing or insufficient PP0 headroom")
    requests = []
    for i, r in enumerate(result):
        feed = re.fullmatch(r"SWIFT_CYCLE appended=(\d+)", reports[4*i])
        drain = re.fullmatch(r"SWIFT_CYCLE predrain=(\d+) join=1", reports[4*i+1])
        early = EARLY.fullmatch(reports[4*i+2])
        carry = CARRY.fullmatch(reports[4*i+3])
        q.need(feed and drain and early and carry, "malformed, inactive, bad or unordered early reports")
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
        # On cycle, ready includes results completed by the deferred drain.
        # Only predrain describes availability before that synchronization.
        appended, predrain = int(feed[1]), int(drain[1])
        q.need(predrain <= c["ready"] == c["launches"] and appended <= d["windows"], "invalid cycle join/feed")
        c.update(o, appended=appended, predrain=predrain, late_drained=c["ready"]-predrain,
                 carry_opportunities=licensed, missed_carries=licensed-c["used"],
                 not_ready=c["launches"]-c["ready"], ready_unused=c["ready"]-c["used"],
                 fresh_bodies=logical-c["used"], reused_bodies=c["used"],
                 ask_ms_estimate=d["ask_mean_ms"] * logical)
        requests.append(c)
    warm = {k: sum(c[k] for c in requests[1:]) for k in requests[0]}
    q.need(warm["used"] > 0 and warm["ready"] >= .90 * warm["rejects"], "insufficient warm early coverage")
    warm["carry_fraction"] = warm["used"] / warm["carry_opportunities"]
    warm["ask_reuse_fraction"] = warm["used"] / warm["logical_asks"]
    q.need(warm["appended"] > 0, "no warm cyclic context feed")
    warm["postdrain_ready_fraction"] = warm["ready"] / warm["rejects"]
    warm["predrain_fraction_of_launches"] = warm["predrain"] / warm["launches"]
    return dict(requests=requests, warm=warm, min_pp0_headroom=min(reserve))


sys.path.insert(0, str(readers))
import adaptive_phase_trace as phase

physical = [phase.owner_layers(gpu, True) for gpu in range(4)]
owner = {layer: gpu for gpu, layers in enumerate(physical) for layer in layers}
masks = [sum(1 << layer for layer in layers) for layers in physical]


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


r20_timeline, r20_digests = check_schedule(old_rows, r20_schedule)
q.need(old["schema"].endswith(".v8") and identity(old) == expected_samples(r20_timeline), "R20 V8 ordered samples")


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
head4_by_arm = {}
original_native = q.Native


def native(cmd, *args, **kwargs):
    mounts = ["-v", f"{schedule}:/q4-width-out:rw"]
    mounts += ["-v", f"{r20_schedule}:/q4-width-in:ro"]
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
    q.need(furnace == sorted(f"STRATA_Q4_FURNACE=1 gpu={owner[i]} layer={i} T2 Q4_K DPP" for i in range(8, 32)),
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
            f"STRATA_SWIFT_EDGE_GU=1 gpu={gpu} T2 {fmt}"
            for gpu in range(4) for fmt in ("IQ4_XS", "Q5_K")
        ]),
        ("EXPERT_DPP", [
            f"EXPERT_DPP gpu={gpu} T=2 GU={gu} Down={down} gu_dpp={int(gu!=12)} down_dpp=1"
            for gpu in range(4) for gu, down in ((12,13),(23,13),(13,14))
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
    owners = [line for line in log.splitlines() if line.startswith("SWIFT_CYCLE owner=")]
    q.need(owners == [f"SWIFT_CYCLE owner={gpu} physical_mask={mask:010x} slots=2560 bytes=5037359104"
                      for gpu, mask in enumerate(masks)], "cyclic physical ownership mismatch")
    q.need("helper teardown failed" not in log and "cycle: timeout" not in log, "cycle drain failure")
    captures.extend(owners)
    banks = []
    for gpu in range(4):
        banks.append(f"DOWN5_EXACT_READY dev={gpu} slots=[0,8) down_bytes={8 * 256 * 1130496} ")
        banks.append(f"TAIL56_EXACT_READY dev={gpu} slots=[8,10) tail_bytes={2 * 256 * (8192 * 16 + 2048 * 548)} ")
    for marker in banks + [
        "SWIFT_CYCLE visits=16 edges=15 groups=4 rx=1",
        "SWIFT_CYCLE four passes, storage intervals 0-9 (CUDA0), 10-19 (CUDA1), 20-29 (CUDA2), 30-39 (CUDA3)",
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
    r10 = phase.require_r10(log, result, shortlist=True)
    captures.extend(phase.require_r20(log, r10["paired_captures"]))
    return activation, r10, captures


def replay_compatible(result, digests, baseline, baseline_digests):
    # Reject any change in proposals affecting the measured work.
    matched = profile.compare(baseline, result, warm=True)
    exact = (digests == baseline_digests and not matched["raw_adaptive_differences"]
             and matched["output_ids_and_spec_counters_equal"]
             and all(stats(r) == stats(b) for r, b in zip(result, baseline, strict=True)))
    return exact, matched


def prefill_turns(log, result):
    # DONE reports only the first chunk of the longest batched segment.
    done = [line for line in log.splitlines() if line.startswith("DONE ")]
    q.need(len(done) == len(result), "prefill DONE coverage")
    turns = []
    for line, row in zip(done, result, strict=True):
        chunk = re.findall(r"\bchunk=(\d+)\b", line)
        q.need(len(chunk) == 1, "missing or duplicate prefill chunk")
        turns.append(dict(corpus_index=row["corpus_index"], read_n=row["read_n"], reused=row["reused"],
                          first_chunk=int(chunk[0]), pp_ms=row["pp_ms"], tg_ms=row["tg_ms"], wall_ms=row["wall_ms"]))
    return turns[1:]


# R22 was already matched to the historical schedule. Keep the actual R20
# inputs and separately pin R22's hardware result as the same-decode control.
r22 = R / "swift22-fixed/fixed01"
r22_elf = "a200d1b5d735a390c2d5888ba45c24b46dd482a724e2e3a88498feb68104dd1b"
r22_release = "02f9d24be6fd148a25147e8ffec0e9263b6c81e77e257071c432bdf4d84e1975"
r22_trace = "bc31c141672cd9dfcc175ac54184ac04338ad4b3c375c9650445004c09d750d5"
profile.pinned(r22 / "1-phase/phase-analysis.private.json", r22_trace, "R22 V8")
r22_warm, r22_turns, candidate_turns = {}, {}, {}
r22_turn_pins = {
    "0-clean": ("65739ff75a8e315d96c71a95eca3fb89ba49853cec4ece48319ee9b4abda30a1", "a799965cf859f6537bb52f0c4a03fc8d979244ad663bd460572336b44803a7d9"),
    "1-phase": ("3899052066c87b64a6a5c13456f9bc30f3d6ba56c3c5ddf3c91a0bf952dc8989", "f62542db875ef1edad0acce6412c9119b6d59f07ffc87f63e39363c69e9a0616"),
    "2-clean": ("b29708f306089fb1954c1de32118db87c15089ee3e017428f4dd81bb5e22b27f", "6dbb166edf6723e39fd022ae952b14be226ee0cc6d63a4445728d103d0e713c8"),
}
for label, pin in zip(prior_warm, (
    "9257b4929eac5f88fa4402b9e3b0e72a71f5b7668eeb8844a5fa803051ef6d50",
    "6415300437964a9e595d3f9e7fd1ab789ce12510b07bea0a1bb236c9a9801ab5",
    "711f731a1e408713195f499f7af9bbf304ca1d194deb6d8e6b7d882f62bdbcb4",
), strict=True):
    arm_path = r22 / label / "matched.private.json"
    profile.pinned(arm_path, pin, "R22 arm")
    control = json.loads(arm_path.read_bytes())
    q.need(control["source"] == "898054e5d38dab94d10485f0abfb1e4fbaa0ce9b"
           and control["elf"] == r22_elf and control["release_elf"] == r22_release
           and control["config"] == config_sha and control["exact_r20_schedule"]
           and control["schedule_sha256"] == r20_digests, "R22 control is not matched")
    r22_warm[label] = control["warm"]
    log_path, rows_path = r22 / label / "native.private.log", r22 / label / "requests.private.jsonl"
    profile.pinned(log_path, r22_turn_pins[label][0], "R22 native log")
    profile.pinned(rows_path, r22_turn_pins[label][1], "R22 requests")
    measured_rows = w.jsonl(rows_path)
    q.need(replay_compatible(measured_rows, control["schedule_sha256"], old_rows, r20_digests)[0], "R22 turn parity")
    r22_turns[label] = prefill_turns(log_path.read_text(), measured_rows)

if preflight:
    for mode in ("clean", "phase"):
        check_flags(dict(cfg["env"], STRATA_Q4_WIDTH_DIAGNOSTIC="match", **profile.MODE_ENV[mode]), mode, "match")
    print(name, "config, donor and shortlist OK", len(allowed_ids), ids_sha)
    print("cycles:", phase.cycle_cuts(), "masks:", [f"{m:010x}" for m in masks])
    predicted = [expected_head4(list(struct.iter_unpack("<5q", (r20_schedule / f"{i}.private.bin").read_bytes())),
                                allowed_ids) for i in range(1, len(rows))]
    print("R20 warm anchors only, expected compact/backoff/misses:", tuple(map(sum, zip(*predicted))))
    print("R20 reference OK:", len(r20_timeline), "windows,", len(old["windows"]), "V8 samples; R23 pins OK", sha)
    sys.exit()

os.umask(0o077)
locks = (R / "gpu.lock", R.parent / "gpu.lock")
if Path(__file__).name == "bound-fd.py":
    leases = [os.fdopen(os.dup(i), "a") for i in (9, 8)]
else:
    leases = [p.open("a") for p in locks]
for lease, lock in zip(leases, locks, strict=True):
    q.need(os.path.samestat(os.fstat(lease.fileno()), lock.stat()), "wrong lease")
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
w.gpu_guard(leases[0].fileno())
out = here / sys.argv[1]
out.mkdir(mode=0o700)
w.MOUNTS += (draft, ids_path)
paired_rows = []
policy = "match"
for ordinal, mode in enumerate(("clean", "phase", "clean")):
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
    head4 = check_head4(log, result, schedule)
    r20_exact, r20_match = replay_compatible(result, digests, old_rows, r20_digests)
    q.need(r20_exact and "Q4_WIDTH_DIVERGED" not in log, "R23 must match R20's real ask schedule")
    measured = profile.summarize(result[1:])
    q.need(
        (measured["generated"], measured["read_n"], measured["reused"])
        == (1235, 2761, 4126),
        "Swift warm scope",
    )
    candidate_turns[arm.name] = prefill_turns(log, result)
    summaries.append(measured)
    paired_rows.append(result)
    carry_by_arm[arm.name] = carry["warm"]
    head4_by_arm[arm.name] = head4["warm"]
    print("warm HEAD4", head4["warm"], flush=True)
    print("warm carry", carry["warm"], flush=True)
    print(measured["pooled_tg_tps"], measured.get("weighted_ms_per_window"), flush=True)
    q.dump(
        arm / "matched.private.json",
        dict(
            swift_captures=captures,
            matched_r20=r20_match,
            head4=head4,
            shortlist_sha256=ids_sha,
            exact_r20_schedule=r20_exact,
            reference="R20",
            candidate=name,
            draft_sha256=draft_sha,
            carry=carry,
            r10_admission=r10,
            qsa_row_activation=activation,
            parity=parity,
            width_policy=policy,
            schedule_sha256=digests,
            stats_and_trajectory_checked=True,
            source=source,
            observer_base="ac10adc9962346fac8c57c38c58baa917c6ff039",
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
    qsa_rope2=True,
    cycle_rx=True,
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
q.need(identity(old) == identity(trace), "R20 sample selection differs")
trace["scope"].update(
    r10_all_arm_admission=True,
    swift20_all_arm_dispatch=True,
    mid_capable_kernel_selected=True,
    mid_context_branch_measured=False,
    qsa_row_all_arms_four_devices=True,
    adaptive_policy_unchanged=False,
    real_ask_and_selector=True,
    forced_clean_prefix_length=True,
    all_request_stats_and_widths_matched=True,
)
q.dump(arm / "phase-analysis.private.json", trace)


# Physical layers can move to different devices and visits. Compare local elapsed
# durations for equal work only, never absolute GPU timestamps or old PP stages.
def layer_costs(trace, historical):
    def key(item):
        return tuple(item[k] for k in ("layer", "T", "row", "n"))
    reference_layers = {key(item): item["mean_ms_bounds"] for item in historical["layers"]} if historical else {}
    result = []
    for item in trace["layers"]:
        row = dict(item)
        if historical:
            a = reference_layers.pop(key(item))
            b = item["mean_ms_bounds"]
            q.need(a.keys() == {k for k in b if not k.startswith("tap_")}, "physical phase mismatch")
            row["r20_gpu"] = item["layer"] // 10
            row["r20_ms_bounds"] = a
            row["delta_ms_bounds"] = {k: [b[k][0]-x[1], b[k][1]-x[0]] for k,x in a.items()}
        result.append(row)
    q.need(not reference_layers, "missing physical layer groups")
    return result


report = dict(
    scope="Matched R20 fixed01 schedule and R22 configuration. PP times do not establish multi-chunk coverage."
          + " Owner-local timings, not cross-device latency. Tap and RX markers perturb measured work."
          + " RX payload tail can include later CTA waits. Only clean arms measure unmarked throughput.",
    candidate=name, draft_sha256=draft_sha, exact_r20_schedule=True,
    reference="R20", schedule_sha256=r20_digests,
    clean_bracket=profile.clean_bracket(*paired_rows), source=source,
    observer_base="ac10adc9962346fac8c57c38c58baa917c6ff039", release_elf=release_sha, elf=sha,
    config=config_sha, r20_trace=q.sha(old_path), r22_trace=r22_trace, candidate_trace=q.sha(arm / "phase-analysis.private.json"),
    widths=trace["widths"], layers=layer_costs(trace, old), arms={},
    cycle_cuts=phase.cycle_cuts(), physical_masks=[f"{mask:010x}" for mask in masks],
    r20_carry_by_arm=prior_carry,
    r20_head4_by_arm=prior_head4,
    flags=R22_FLAGS, carry_by_arm=carry_by_arm, head4_by_arm=head4_by_arm, shortlist_sha256=ids_sha,
    carry_scope="Cycle ready includes deferred drain; predrain is the pre-synchronization count.",
)
for (label, a), z in zip(prior_warm.items(), summaries, strict=True):
    def metrics(m):
        return dict(
            tps=m["pooled_tg_tps"], pp_ms=m["pp_ms"], tg_ms=m["tg_ms"], wall_ms=m["wall_ms"],
            **{
                f"T{i}_verify_commit_ms": m["dflash_noninitial_widths"][str(i)][
                    "verify_commit_mean_ms"
                ]
                for i in (2, 4, 6, 8)
            },
        )

    x, y = metrics(a), metrics(z)
    control = metrics(r22_warm[label])
    report["arms"][label] = dict(candidate=y, r20=x, delta={k: y[k]-x[k] for k in x},
                                 r22_turns=r22_turns[label], candidate_turns=candidate_turns[label],
                                 r22=control, delta_vs_r22={k: y[k]-control[k] for k in control})
q.dump(out / "service-delta.json", report)
print(
    "PASS:", name, report["reference"], "schedule; R20 target outputs, ordered widths, real asks, counters, prefix accounting and phase bindings",
    flush=True,
)
