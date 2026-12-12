# Private matched input experiment. The corpus belongs to e12, never relabel it.
import sys, os, time, json, re, struct, fcntl
from pathlib import Path

R = Path("/home/radneon/strata-rd")
here = Path(__file__).parent.resolve()
source = "a373079121bfcd7deb8af972087ba3875856a4df"
release_sha = "57eb3e1b4f078e0d03e5514a8da5f4b28f1a86109358bf02b4ca1828c829c27f"
sha = "6ce4b2f97af8502f42ba22959fc372c9a48d002ce017e2d5f169bf67545ea2dc"
preflight = len(sys.argv) == 1
readers = R / "swift17-fixed/source/bench/qwen4_decode"
sys.path[:0] = [
    str(readers),
    str(R / "warm-oracle"),
]
import profile_native as profile
import warm_oracle as w

q = profile.q
w.READERS = readers
# Load baseline via its own checked corpus binding, not a modified reference.
rows, refs, _, _ = w.pinned_inputs()
w.ELF = R / "swift16-fixed/build/strata"
prior_sha = "5b894e2caba1574609a48edde9b2872242e2b375e5fc2731ed658675da326a2e"
profile.pinned(w.ELF, prior_sha, "R16 V8 diagnostic ELF")
prior_release_sha = "bf8f1bf192b7a400710e2f834d4153058f21de860cb2d250838b9a4ff234595d"
profile.pinned(R / "swift16-release/build/strata", prior_release_sha, "R16 release ELF")
w.ELF = R / "swift17-fixed/build/strata"
profile.pinned(w.ELF, sha, "R17 V8 diagnostic ELF")
profile.pinned(R / "swift17-edge/build/strata", release_sha, "R17 release ELF")
assert w.profile is profile
prior_source = "7243effa7c58c495a9bf922fce8839f7f2c4366c"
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
base_path = root / "early16.json"
profile.pinned(base_path, "21fda516a538a556c14292fb552f14f536b81be342da39aa902ddf280e79baf6", "R16 config")
base = json.loads(base_path.read_bytes())
candidate = root / "joint17.json"
profile.pinned(candidate, "07f2ba99cc052c2fdb21ae5ec3f7c5593e45e87bb4e2830f781023f5e1ba978c", "R17 config")
cfg = json.loads(candidate.read_bytes())
profile.validate_cache_policy(cfg["args"], True)
profile.clean_profile_environment(cfg["env"])
q.need(cfg["exe"] == "/qualified-strata" and "--vision" not in cfg["args"] and "vision" not in cfg, "text route")
q.need(not any(re.search("API_KEY|SECRET|PASSWORD|ACCESS_TOKEN", k) for k in cfg["env"]), "private env")
q.need(cfg["args"] == base["args"] and cfg["env"] == dict(base["env"], STRATA_SWIFT_EDGE_GU="1"), "unexpected R17 delta")
q.need(all(cfg["env"].get(k)=="1" for k in ("STRATA_EXPERT_GU_DPP", "STRATA_EXPERT_DOWN_DPP", "STRATA_Q4_HC_SHORT_INJECT")), "R16 selection")
q.need(
    all(
        cfg["env"].get(k) == "1"
        for k in (
            "STRATA_SWIFT_EARLY",
            "STRATA_Q4_HC",
            "STRATA_Q4_GU_SLICE",
            "STRATA_GDN_FRONT_DPP",
            "STRATA_Q4_GPU_CKPT",
            "STRATA_HC5_Q8",
            "STRATA_QSA_FRONT",
            "STRATA_GFX906_QSA_ROW",
            "STRATA_Q5_DOWN_EXACT",
            "STRATA_TAIL56_EXACT",
            "STRATA_Q4_TARGET_TP4",
            "STRATA_DFLASH2_QWEN_HEAD_TP4",
        )
    )
    and cfg["env"].get("STRATA_Q4_TARGET_CHECK", "0") == "0",
    "R10 selection",
)
prior = R / "swift16-fixed/fixed01"
reference = prior / "schedule-0"
for i, digest in enumerate(
    [
        "b08ae390a3bca409eb862e1b1c596e72f15e07d0c159980bac749fca4b973da5",
        "935aee9e3c2239545d45ca91f7a82a1021973f1a102be9c7736b6e9944cf926d",
        "a7149a8eb7e72fed57f05577c670d9378a38c98eb68fc6dfed02364dc229b321",
        "cf41d3d0fd6286e6248b0eb7ec5b3cd870377ea9ad97fc3ff447b830e5ab3bc6",
    ]
):
    profile.pinned(reference / f"{i}.private.bin", digest, "R16 schedule")
old_rows = w.jsonl(
    Path(
        profile.pinned(
            prior / "0-clean/requests.private.jsonl",
            "5ffde87ed92e960203a523ec384f18cce8aced61c1e6f48023f75d65cb0f88ce",
            "R16 clean",
        )
    )
)
old_path = Path(
    profile.pinned(
        prior / "1-phase/phase-analysis.private.json",
        "83b0be0373cce7dfa22e67c0425d6f2d25ca53a1ad035b50ddabb37f3e4aab12",
        "R16 V8",
    )
)
old = json.loads(old_path.read_bytes())
profile.compare(refs["swift"], old_rows, warm=True)
prior_warm = {}
prior_carry = {}
for label, digest in zip(
    ("0-clean", "1-phase", "2-clean"),
    (
        "e4b5b8be5d612ab4385bbb4cb3b9b3bb70298f4dcf8d9ba9a7df6d237f74ee3f",
        "4481c051f16748cd5bf0a4ba27d20d25bf46d78bf9e7435c1c2f5e10c0c33291",
        "9af8b71e9677cfd4bd85d3badbcc9b3a6a2a4ee74abd123c7db88d69a0bc2dec",
    ),
    strict=True,
):
    path = prior / label / "matched.private.json"
    profile.pinned(path, digest, "R16 arm")
    record = json.loads(path.read_bytes())
    q.need(record["source"] == prior_source and record["elf"] == prior_sha and record["release_elf"] == prior_release_sha and record["config"] == q.sha(base_path), "R16 arm identity")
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


def check_schedule(result):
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
        q.need(raw == (reference / f.name).read_bytes(), "width trajectory mismatch")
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
        q.need(stats(r) == stats(old_rows[i]), "DFlash request statistics differ")
        q.need(
            r["resume"] == r["reused"]
            and r["read_n"] + r["reused"] == r["n"]
            and r["output_sha256"] == q.ids_sha(r["tokens"]),
            "fresh/reused or output binding mismatch",
        )
    return timeline, digests



def check_flags(env, mode):
    q.need(mode in ("clean", "phase") and env.get("STRATA_SWIFT_EARLY") == "1"
           and env.get("STRATA_SWIFT_EDGE_GU") == "1"
           and env.get("STRATA_Q4_WIDTH_DIAGNOSTIC") == "match", "early/edge/width flags")
    flags = {k:v for k,v in env.items() if k.startswith("STRATA_Q4_PHASE_TRACE")}
    q.need(flags == ({"STRATA_Q4_PHASE_TRACE":"1", "STRATA_Q4_PHASE_TRACE_WARM_ONLY":"1"}
                     if mode == "phase" else {}), "phase flag leak or missing warm-only trace")
    q.need(not any(k in env for k in ("STRATA_DFLASH2_RECORD", "STRATA_DFLASH2_REPLAY")), "not a real ask")


def opportunities(i):
    records = list(struct.iter_unpack("<5q", (reference / f"{i}.private.bin").read_bytes()))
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


def check_carry(log, result):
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
        o = opportunities(i)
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
    q.need(warm["used"] > 0, "no useful warm carry")
    warm["carry_fraction"] = warm["used"] / warm["carry_opportunities"]
    warm["ask_reuse_fraction"] = warm["used"] / warm["logical_asks"]
    warm["ready_fraction"] = warm["ready"] / warm["rejects"]
    return dict(requests=requests, warm=warm, min_pp0_headroom=min(reserve))


if preflight:
    schedule = reference
    timeline, _ = check_schedule(old_rows)
    for mode in ('clean','phase','clean'):
        check_flags(dict(cfg['env'], STRATA_Q4_WIDTH_DIAGNOSTIC='match', **profile.MODE_ENV[mode]), mode)
    sys.path.insert(0, str(readers))
    import adaptive_phase_trace as phase
    budget = dict.fromkeys(phase.V7_WIDTHS,20)
    expected=[]
    for window,(i,pos,t) in enumerate(timeline,1):
        if i and budget.get(t,0):
            budget[t]-=1
            expected.append((window,i,pos,t))
    q.need(old['schema'].endswith('.v8') and expected==[(x['window'],x['corpus_index'],x['position'],x['T']) for x in old['windows']], 'R16 V8 ordered samples')
    ops=[opportunities(i) for i in range(len(rows))]
    print('R16 reference OK:',len(timeline),'windows,',len(expected),'V8 samples; R17 pins OK', sha)
    print('R16 warm opportunities:',{k:sum(o[k] for o in ops[1:]) for k in ops[0]})
    sys.exit()

q.need(
    len(sys.argv) == 3
    and sys.argv[2] == "joint17"
    and re.fullmatch("[a-zA-Z0-9_-]+", sys.argv[1]),
    "expected OUT joint17",
)
os.umask(0o077)
leases = [p.open("a") for p in (R / "gpu.lock", R.parent / "gpu.lock")]
for lease in leases:
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
w.gpu_guard(leases[0].fileno())
out = here / sys.argv[1]
out.mkdir(mode=0o700)
sys.path.insert(0, str(readers))
import adaptive_phase_trace as phase

name = sys.argv[2]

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
    mounts += ["-v", f"{reference}:/q4-width-in:ro"]
    cmd[cmd.index("--entrypoint") : cmd.index("--entrypoint")] = mounts
    return original_native(cmd, *args, **kwargs)


q.Native = native


def admission(arm, result, mode):
    log = (arm / "native.private.log").read_text()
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


for ordinal, mode in enumerate(("clean", "phase", "clean")):
    arm = out / (str(ordinal) + "-" + mode)
    print(arm.name, flush=True)
    schedule = out / f"schedule-{ordinal}"
    schedule.mkdir(mode=0o700)
    policy = "match"
    env = dict(cfg["env"], STRATA_Q4_WIDTH_DIAGNOSTIC=policy, **profile.MODE_ENV[mode])
    check_flags(env, mode)
    result, startup = w.one_arm(arm, "clean", 0, cfg["args"], env, rows)
    activation, r10, captures = admission(arm, result, mode)
    parity = profile.compare(refs["swift"], result, warm=True)
    timeline, digests = check_schedule(result)
    carry = check_carry((arm / "native.private.log").read_text(), result)
    matched = profile.compare(old_rows, result, warm=True)
    q.need(
        not matched["raw_adaptive_differences"]
        and matched["output_ids_and_spec_counters_equal"],
        "clean schedule parity failed",
    )
    measured = profile.summarize(result[1:])
    q.need(
        (measured["generated"], measured["read_n"], measured["reused"])
        == (1235, 2761, 4126),
        "Swift warm scope",
    )
    summaries.append(measured)
    carry_by_arm[arm.name] = carry["warm"]
    print("warm carry", carry["warm"], flush=True)
    print(measured["pooled_tg_tps"], measured.get("weighted_ms_per_window"), flush=True)
    q.dump(
        arm / "matched.private.json",
        dict(
            swift_captures=captures,
            matched_r16=matched,
            carry=carry,
            r10_admission=r10,
            qsa_row_activation=activation,
            parity=parity,
            width_policy=policy,
            schedule_sha256=digests,
            stats_and_trajectory_checked=True,
            source=source,
            observer_base="d400a294ef85daf46eb60d100ed280f66f642bd7",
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
budget = dict.fromkeys(phase.V7_WIDTHS, 20)
expected = []
for window, (i, pos, t) in enumerate(timeline, 1):
    if i and budget.get(t, 0):
        budget[t] -= 1
        expected.append(window)
q.need(
    [x["window"] for x in trace["windows"]] == expected,
    "wrong ordered warm sample inventory",
)
trace["scope"].update(
    r10_all_arm_admission=True,
    qsa_row_all_arms_four_devices=True,
    adaptive_policy_unchanged=False,
    real_ask_and_selector=True,
    forced_clean_prefix_length=True,
    all_request_stats_and_widths_matched=True,
)
q.dump(arm / "phase-analysis.private.json", trace)


def identity(trace):
    return [
        (x["window"], x["corpus_index"], x["position"], x["T"])
        for x in trace["windows"]
    ]


q.need(identity(old) == identity(trace), "R16 sample selection differs")


def changes(a, b):
    q.need(a.keys() == b.keys(), "V8 phase inventory changed")
    return {
        k: dict(r16_ms=x, joint17_ms=b[k], delta_ms=[b[k][0] - x[1], b[k][1] - x[0]])
        for k, x in a.items()
    }


report = dict(
    scope="Historical R16 fixed01 vs joint17 on its exact clean schedule. 1235 warm tokens. Marked sums include observer overhead; subsets overlap, not wall time. Bounds are clock bounds, not confidence intervals.",
    source=source,
    observer_base="d400a294ef85daf46eb60d100ed280f66f642bd7",
    release_elf=release_sha,
    elf=sha,
    config=q.sha(candidate),
    r16_trace=q.sha(old_path),
    candidate_trace=q.sha(arm / "phase-analysis.private.json"),
    widths={},
    arms={},
    r16_carry_by_arm=prior_carry,
    carry_by_arm=carry_by_arm,
)
for t, v in trace["widths"].items():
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
    report["arms"][label] = dict(r16=x, joint17=y, delta={k: y[k] - x[k] for k in x})
q.dump(out / "service-delta.json", report)
print(
    "PASS: all requests, ordered widths, real asks, output IDs, counters, prefix accounting and phase bindings",
    flush=True,
)
