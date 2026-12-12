# Private matched input experiment. The corpus belongs to e12, never relabel it.
import sys, os, time, json, re, struct, fcntl
from pathlib import Path

R = Path("/home/radneon/strata-rd")
here = Path(__file__).parent.resolve()
sys.path[:0] = [
    str(R / "swift14-slicefixed/source/bench/qwen4_decode"),
    str(R / "warm-oracle"),
]
import profile_native as profile
import warm_oracle as w

q = profile.q
w.READERS = R / "swift14-slicefixed/source/bench/qwen4_decode"
# Load baseline via its own checked corpus binding, not a modified reference.
rows, refs, _, _ = w.pinned_inputs()
w.ELF = R / "swift14-slicefixed/build/strata"
sha = "168ee224f4de1ab3ce82c4940b39929a6b41f4733726bf4fc1eb79c6b6f05164"
profile.pinned(w.ELF, sha, "combined ELF")
assert w.profile is profile
source = "1a8041f3d91c0be668ae8b76d3b5e348e38b252a"
root = R / "pp-screen-r1"
profile.pinned(
    root / "svc13.json",
    "087d70c1d9307ae6c45347e4afe9517941c448d91244d7f72e70df68866f8d00",
    "R13 config",
)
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
configs = {}
for name in ["slice14"]:
    p = root / (name + ".json")
    cfg = json.loads(p.read_bytes())
    profile.validate_cache_policy(cfg["args"], True)
    profile.clean_profile_environment(cfg["env"])
    configs[name] = cfg
    assert (
        "--vision" not in cfg["args"]
        and "vision" not in cfg
        and cfg["exe"] == "/qualified-strata"
    )
    assert not any(
        re.search("API_KEY|SECRET|PASSWORD|ACCESS_TOKEN", k) for k in cfg["env"]
    )
q.need(
    all(
        cfg["env"].get(k) == "1"
        for k in (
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
profile.pinned(
    root / "slice14.json",
    "1fade7447c665df4cf7b6ed4b794b20048e8880074d9b2c28e13f29e896334d1",
    "R14 candidate config",
)
base = json.loads((root / "svc13.json").read_bytes())
q.need(
    cfg["args"] == base["args"]
    and cfg["env"]
    == dict(
        base["env"],
        STRATA_Q4_GU_SLICE="1",
        STRATA_GDN_FRONT_DPP="1",
    ),
    "expected only Swift fast path changes",
)
prior = R / "swift13-fixed/fixed01"
reference = prior / "schedule-0"
for i, digest in enumerate(
    [
        "b08ae390a3bca409eb862e1b1c596e72f15e07d0c159980bac749fca4b973da5",
        "935aee9e3c2239545d45ca91f7a82a1021973f1a102be9c7736b6e9944cf926d",
        "a7149a8eb7e72fed57f05577c670d9378a38c98eb68fc6dfed02364dc229b321",
        "cf41d3d0fd6286e6248b0eb7ec5b3cd870377ea9ad97fc3ff447b830e5ab3bc6",
    ]
):
    profile.pinned(reference / f"{i}.private.bin", digest, "R13 schedule")
old_rows = w.jsonl(
    Path(
        profile.pinned(
            prior / "0-clean/requests.private.jsonl",
            "fca252fef6a64b1266f4ffdb906f123120d7d00201c972ff8510cce61f085aa1",
            "R13 clean",
        )
    )
)
old_path = Path(
    profile.pinned(
        prior / "1-phase/phase-analysis.private.json",
        "8abdb533dc9d97aa2bc8499e8f6d024aa1885145e97335da21c2b4f4b148b4a3",
        "R13 V8",
    )
)
old = json.loads(old_path.read_bytes())
profile.compare(refs["swift"], old_rows, warm=True)
prior_warm = {}
for label, digest in zip(
    ("0-clean", "1-phase", "2-clean"),
    (
        "4cc0fcf322a2c9e86a84d9cb0f908158f567d7330851bf3b54b9534a716f317e",
        "6b603ce4d851e20254f79934e1ef31ab3b4ed205f0ba9bb2a8ed4339cc0fbf05",
        "6c96996812b5218c82cba9e9d1d48f5297ae4166f2f405d91065259f12024ead",
    ),
    strict=True,
):
    path = prior / label / "matched.private.json"
    profile.pinned(path, digest, "R13 arm")
    prior_warm[label] = json.loads(path.read_bytes())["warm"]

if len(sys.argv) == 1:
    print("input pins, flags, text launch config OK", sha)
    sys.exit()
q.need(
    len(sys.argv) == 3
    and sys.argv[2] == "slice14"
    and re.fullmatch("[a-zA-Z0-9_-]+", sys.argv[1]),
    "expected OUT slice14",
)
os.umask(0o077)
leases = [p.open("a") for p in (R / "gpu.lock", R.parent / "gpu.lock")]
for lease in leases:
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
w.gpu_guard(leases[0].fileno())
out = here / sys.argv[1]
out.mkdir(mode=0o700)
sys.path.insert(0, str(R / "swift14-slicefixed/source/bench/qwen4_decode"))
import adaptive_phase_trace as phase

name = sys.argv[2]
cfg = configs[name]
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
original_native = q.Native


def native(cmd, *args, **kwargs):
    mounts = ["-v", f"{schedule}:/q4-width-out:rw"]
    mounts += ["-v", f"{reference}:/q4-width-in:ro"]
    cmd[cmd.index("--entrypoint") : cmd.index("--entrypoint")] = mounts
    return original_native(cmd, *args, **kwargs)


q.Native = native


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
    result, startup = w.one_arm(arm, "clean", 0, cfg["args"], env, rows)
    activation, r10, captures = admission(arm, result, mode)
    parity = profile.compare(refs["swift"], result, warm=True)
    timeline, digests = check_schedule(result)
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
    print(measured["pooled_tg_tps"], measured.get("weighted_ms_per_window"), flush=True)
    q.dump(
        arm / "matched.private.json",
        dict(
            swift_captures=captures,
            matched_r13=matched,
            r10_admission=r10,
            qsa_row_activation=activation,
            parity=parity,
            width_policy=policy,
            schedule_sha256=digests,
            stats_and_trajectory_checked=True,
            source=source,
            observer_base="4a5303ee4072bc51ea18fcade721ca469670f8f8",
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


q.need(identity(old) == identity(trace), "R13 sample selection differs")


def changes(a, b):
    q.need(a.keys() == b.keys(), "V8 phase inventory changed")
    return {
        k: dict(r13_ms=x, slice14_ms=b[k], delta_ms=[b[k][0] - x[1], b[k][1] - x[0]])
        for k, x in a.items()
    }


report = dict(
    scope="Historical R13 fixed01 vs slice14 on its exact clean schedule. 1235 warm tokens. Marked sums include observer overhead; subsets overlap, not wall time. Bounds are clock bounds, not confidence intervals.",
    source=source,
    observer_base="4a5303ee4072bc51ea18fcade721ca469670f8f8",
    elf=sha,
    config=q.sha(root / "slice14.json"),
    r13_trace=q.sha(old_path),
    candidate_trace=q.sha(arm / "phase-analysis.private.json"),
    widths={},
    arms={},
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
    report["arms"][label] = dict(r13=x, slice14=y, delta={k: y[k] - x[k] for k in x})
q.dump(out / "service-delta.json", report)
print(
    "PASS: all requests, ordered widths, real asks, output IDs, counters, prefix accounting and phase bindings",
    flush=True,
)
