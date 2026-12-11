# DFlash live carry archive — 2026-12-11

Paused by the owner for the architectural reset. No further experiment is queued.
The candidate was **not deployed** and has **no hardware qualification**.
Production remains the e12 selection with cache6; this work did not change it.

## Preserved source

The origin branches use prefix `archive/architecture-reset-20261211/`:

- `dflash-snapshot`: `aa451255bcde584d95acf13f8426e6e4c5df33d3`.
- `dflash-live-carry`: `efa514af0de3f907c33a7b4c22abd5b2f7ed921d` (replacement diff on the combined experimental base).
- `live-carry-final`: `0efd89bcd7305bd4dec4629f20f772c3f06ae4de`.
- `dflash-handoff`: this documentation-only child of the exact final source.

The final source is cleaned main `aae7be005c27bd5d2906ec344224ff392a236ee1`
plus live-only tap carry, QSA V6 detail observation, accurate decode-timer
metadata and the verified parallel-commit error-drain fix. It excludes the
unsuccessful HC W8A8 and independent GDN admission changes.

Carry retains only the existing ring's complete last-2048 tagged suffix after
an exact live-prefix/end match. It allocates no feature snapshots or extra tap
payload. Checkpoint mounts, edited prefixes, LOAD and cancelled prefill fall
back to fresh taps; decode STOP can retain its committed processed boundary.
The parallel-commit fix drains already launched ancestors after a descendant
failure and preserves the first error; the successful schedule is unchanged.

## Measurements that motivated the replacement

These observations belong to the older immutable combined7a8 ELF
`de1d2e62d282e0f118f925358ef5f3735c70ead78015de470ab4c7c19bd170a2`,
with original experts and HC/GDN opt-ins disabled. They do not qualify the
final live-only candidate.

Both direct AgentOps arms passed 4/4 tasks and generated 10,513 tokens:

- Snapshot OFF: TTCR 136.933221 s, decode 91,173.7 ms, prefill 20,027.1 ms.
- Snapshot ON: TTCR 138.162266 s, decode 90,287.5 ms, prefill 21,914.7 ms.
- Verifier windows decreased 3391→3156, but total TTCR regressed.
- All 24 warm restores used live state; no request restored a checkpoint.
- Snapshot saves copied 97,992 rows / 3827.8125 MiB in 2385.511 ms.
  Restore copied 39,118 rows / 1528.046875 MiB in 170.474 ms.
- Per-request row counts exactly split into 28 checkpoint saves
  (48,430 rows) and 28 live saves (49,562 rows). Separate save timers by kind
  were not present; allocator/page-fault attribution remains a source-backed
  hypothesis, not a separately measured causal result.

Raw evidence remains under
`/home/radneon/strata-rd/native-frontier-20261211/`:
the combined7a8 original/tap server logs, live-r0 run directories, exact
configs/identities and stream-usage frozen captures/corpora. Private payloads
must remain outside Git.

## Final immutable build

Directory:
`/home/radneon/strata-rd/live-carry-runtime-20261211/ready-0efd89bc/`.

- `strata` (37,891,112 bytes):
  SHA256 `8f4ca04d76b3b3fb31f3bce7472b1bd79e83dd535322e22913010d000619432b`.
- `strata-poly`:
  SHA256 `4d40ceb4b6b0ce3171d9d1828751640e47953e9246d36ced43a83e1aca2cd3fe`.
- `validation.json`:
  SHA256 `7fe15ee8e543ecf8199ea7b8816156819f1d075019c5e7d80d09d5cd4d2a9494`.
- `source.tar.gz`:
  SHA256 `c821e990005c4e78dfb55951f27648968720385abd407778374bff48109d6fcc`.
- `source-manifest.json` (1090 tracked files):
  SHA256 `e463273e5ee3438e31b3da31db1d23a854ce8365e59f78087429341a68d28062`.

The exact retained five profiler/state modules and scope documentation are in
`profile-tools/` inside this ready directory; their hashes are in validation.
The prior `native-frontier-20261211/profile-tools/` was not modified.

HIP gfx906 / q4_lite / Release compile and link passed for both runtimes.
The final incremental job `1797009356341-86027` ended with exit0; its
compile/link interval was 16.205 s. No GPU execution was performed.

Host validation: 4655 tap ownership/tag checks under ASan+UBSan and leak
checking; 2736 STOP-boundary cases plus zero remaining; 21 profiler tests;
9 full-GDN observer and 5 native-stream tests. Unchanged host-test blobs were
reused from ready79. The changed parallel-commit actual-source fixture passed
serial and PP4 success/failure/async-final/T1 coverage. Its same-fixture
pre-fix failure/post-fix pass evidence is
`/home/radneon/strata-rd/live-carry-runtime-20261211/parallel-commit-host-proof-0efd89bc.json`,
SHA256 `8e852f8bdedba8343e235b9ee7415f45e382c60d4dd86d4378a3e430c8ebb0c6`.

The earlier build `ready-79f837b8` also remains immutable. Its strata SHA is
`a4953547c6701dc3c4da4c2debfc6719345bb755806856054be7ceac33815d7c`,
validation SHA
`6f48b45d5b347202c29fc914821e4afe8a5d0945ea18538de0fd146129e22058`.
Keep its validation, source manifest and host/profiler test logs for the
explicitly reused unchanged checks.

## Unfinished qualification and cleanup boundary

No final-ELF native A/B, live AgentOps, T1/adaptive canonical-state comparison,
hardware STOP/recovery or actual 349K+append capacity run was started.
No final performance gain or production readiness is claimed.

After these origin refs are verified, the three agent worktrees and the
temporary nc-lab `/tmp/gcn-live-carry-source-0efd89bc` upload package are
removable. The mutable amude build inputs are
`/home/radneon/strata-rd/hc-w8a8-clean-20261211/source` and sibling `build`;
they contain exact final0efd source/build, not production e12. Their removal
must not remove the sibling immutable ready artifacts. Preserve final ready0efd,
the host proof, referenced ready79 receipts and paid original/tap raw evidence.
The root agent coordinates deletion and production verification.
