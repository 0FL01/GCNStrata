# Iteration 2: metadata-only GGUF reader repair and qualification

Status: **reader blocker closed; qualification fails on the deployed-control provenance; candidate
mode17 was not measured; no deployment; production restored.**

Iteration 1 evidence under ../ is preserved and unchanged. This directory adds only the authorized
narrow reader compatibility delta, its targeted test, the new build/qualification evidence and the
second-iteration report.

## 1. Reader compatibility repair

The deployed production model's first shard is a metadata-only split shard: GGUF v3, 0 tensors,
67 metadata entries, 10,946,618 bytes. Its 32-byte-aligned data start is 10,946,624, six bytes past
EOF. The ab495 snapshot rejected it with "GGUF: data section starts past EOF"; the deployed P and
the historical source-53e6 build accept it.

Minimal fix in include/strata/artifact/gguf_reader.hpp (post-directory check):

    if (data_start_ > size_) {
        // metadata-only first shard: no tensor payload is read there ...
        if (n_tensors != 0) throw std::runtime_error("GGUF: data section starts past EOF");
        data_start_ = size_;
    }

Every file declaring at least one tensor still takes the original throw. The clamp only makes
file_size()-data_start() 0 for a zero-tensor file; it does not relax metadata, magic, version,
duplicate-name or truncation checks.

Targeted test: src/artifact/gguf_reader_test.cpp (existing CPU-only gguf_reader_test target; no
CMake/registration change). Added cases:
- a metadata-only synthetic GGUF with an aligned data start past EOF opens, has zero tensors and
  data_start() == file_size();
- a tensor-bearing synthetic GGUF truncated before its data section is still refused with the
  exact original error;
- a metadata-only file with its last metadata byte cut is still refused.

Built and run:

    docker run --rm --network none -v $L/build:/lab:ro --entrypoint /lab/gguf_reader_test       sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646

Result: exit 0, all 7 checks ok (evidence/gguf_reader_test.stdout, .exit).

Startup integration: B16 with the repaired reader reached READY and emitted
DONE 8 64 1106.9 225.1 length 3 4 0 3323 4980 0 0 0.0 64 0, exit 0, cleanup proven
(evidence/smoke-B16.*). This is the blocker closure; startup alone is not qualification.

## 2. Source and build identities

- S1 (iteration 1, preserved): /home/radneon/strata-rd/iq4nl-20261111/src; HEAD ab495ec, foreign
  tracked patch 1c1628f405c04f586c9c0e3747f4b3eec6b55d4f36c2687f2ee29826e15f7df7, IQ patch
  08333472...
- S2: copy of S1 + reader fix + test; exactly two differing files. reader-compat.patch
  89d3449f36fbde64a6fa0852e8643b0eda81bb55227448c838879cbb590658d0; combined-task.patch
  3c9c3f217e01c50d2a51bd89d5fd1b198ce30bdd5d3df7420274d3a013d5575a. The combined patch is the
  S0->S2 union against the pre-IQ baseline; the S1->S2 delta is reader-compat.patch.
- Build B2 in the pinned image bccb7ee7..., same configure as iteration 1, targets strata,
  native_expert_bench, native_grouped_parity, gguf_reader_test, -j2, out-of-source, network none.
  Binaries:
    strata d6d29971f143670f1d3bbea999c39252a49c23b9bfb13677d4afd53f48d28112 (22,943,016 B)
    native_expert_bench 6e2392466686343e65bddefdc3a5845c3d514b7e0349b702b0164d6b7f63c380
    native_grouped_parity 06f9a5feb96c95519221a0fa6ea076baa973a4af0ca774995878b9968667749f
    gguf_reader_test f23bd47e2bf4681b09b80317750d46b214b6c52b6ac3648ddd2ebd34f2642d0b
- Current-diff review: Review-Sol-Global PASS on reader-compat + combined diff, including the
  reader test non-vacuity and downstream data_start() consumers. No blocking defect; the one
  clarification was the combined-patch base label above.

## 3. Qualification P/B16 ABBA (fixed long workload)

Fixture prompt-65536.ids.json SHA256 63ce3d40..., first 22107 IDs, GEN 13000, temperature 1,
top_p 0.95, top_k 20, seed 12345, --eos-ids 2147483647, no reuse. Order P,B,B,P. Commands:

    LABCTL_ROOT=$L python3 controller/labctl.py arm --tag p16-1 --exe P --mode 16 --bound 5400
    LABCTL_ROOT=$L python3 controller/labctl.py arm --tag b16-1 --exe B --mode 16 --bound 5400
    LABCTL_ROOT=$L python3 controller/labctl.py arm --tag b16-2 --exe B --mode 16 --bound 5400
    LABCTL_ROOT=$L python3 controller/labctl.py arm --tag p16-2 --exe P --mode 16 --bound 5400

All four runs: finish=length, prompt_tokens=prompt_read=22107, reused=0, 13000 T tokens, finite
positive native timings, cleanup proven.

    arm    PP tok/s   TG tok/s   IDs sha256 (first 16)
    P1     604.616    41.332     0ed356d9edb2f2a0
    B1     545.988    46.081     b29651d6bf434eff
    B2     530.012    46.217     b29651d6bf434eff
    P2     605.774    41.947     0ed356d9edb2f2a0

Gate evaluation (evidence/qualification.json; raw per-arm numbers are in provenance/qualification.json):
- Formulas: between-arm delta = meanB/meanP - 1 (P is the qualification baseline);
  qualification abs delta = abs(meanB/meanP - 1); within-arm spread = abs(X1-X2)/mean(X1,X2)
  unchanged. The candidate long gain formula mean(B)/mean(A) - 1 was not used because no candidate
  long run exists.
- exact IDs: FAIL. P is deterministic in both arms; B is deterministic in both arms; P != B.
  12,711 of 13,000 tokens differ, first at index 79: P token 781, B token 279.
- PP: P mean 605.195, B mean 537.999, delta = -11.10% (537.999/605.195 - 1); abs delta 11.10%
  versus max within-arm spread 2.97%. FAIL.
- TG: P mean 41.640, B mean 46.149, delta = +10.83% (46.149/41.640 - 1); abs delta 10.83%
  versus max within-arm spread 1.48%. FAIL.
- placement: same layer split across CUDA0/CUDA1.
- Overall: FAIL. Per the frozen contract this is a baseline/source-vs-deployed-binary provenance
  blocker, not evidence against the IQ4 mode17 candidate, and candidate GPU work stops. No
  micro matrix, no CTest regression, no direct bench, no candidate ABBA was run. Long-run budget:
  4 of 8 used, all qualification. The higher B TG number belongs to a different token stream and
  is not IQ profit.

The reviewed reader fix acts only during the metadata-only zero-tensor shard open and changes no
tensor bytes or offsets; that is a scope argument from the reviewed diff, not a causality proof.
The deployed P and the dirty ab495 source already differ in more than the reader (the DONE lines
also have different optional fields). The exact prerequisite is a source build that reproduces P's
token stream; this is outside the authorized reader repair. No gate was relaxed and no alternate
source tree was substituted.

## 4. Production disposition

- Preflight: container 2d43d18b..., config 55960348..., binary 67877d40..., all unchanged.
- Stop 2026-11-11T14:32:39Z after three idle samples; quiesced 14:32:52Z (no 8080 listener, no KFD
  PIDs, container not running, no /qualified-strata process). Only strata-api touched.
- Restore 2026-11-11T15:10:18Z: same container, config and binary hashes unchanged, health loaded,
  context 262144, vision enabled; final inspect running/healthy, no lab containers. No deployment;
  rollback untouched.

## 5. Controller

Executed controller: controller/labctl.py SHA256 fd85a7e8c36f64bffa3798f63ae7aa04ca7169c03fbc386718179833b32e9cc8,
unchanged since iteration 1. Selftest 5/5 passed (evidence/selftest.txt). Cleanup/restore guards
and the SIGKILL/manual-recovery boundary are those reviewed in iteration 1.

## 6. Evidence map

- artifacts/reader-compat.patch, combined-task.patch
- provenance/build.json (configure, targets, hashes), build-recheck.json (foreground incremental
  no-op, explicit exit 0, before/after identical hashes), qualification.json (per-arm metrics and
  gate evaluation), controller.json
- evidence/gguf_reader_test.stdout/.exit, smoke-B16.json/.stdout/.stderr,
  build-recheck.before.sha, build-recheck.after.sha, build-recheck.exit,
  build-recheck.shell-exit, build-recheck.log.txt.txt
- evidence/ids-comparison.json, stop.json, restore.json, final-status.json, final-container.txt,
  setup.json, preflight.json, cleanup-state.json, selftest.txt
- controller/analyze_qual.py, smoke.py

## 7. Git

This iteration is a new commit on branch iq4nl-gfx906-eval-20261111; iteration-1 commits
63bd6697... and 22a134a7... are not rewritten. Push remains blocked by remote write authentication
(no amude HTTPS credentials; control GITHUB_TOKEN has push_allowed:false; no stored gh account).
The local commit and updated bundle are the deliverable; no force push or fallback remote.
