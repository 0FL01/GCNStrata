# IQ4_NL grouped-down reuse experiment (gfx906)

**Current result (iteration 4):** the direct P16/C17/C17/P16 comparison completed. All four
arms reproduced the exact 13,000 known P IDs; PP +0.228% within spread PASS; TG mean +1.273%
(C 42.084 vs P 41.555 tok/s), positive in both pairs but below the 1.368% max within-arm control
spread => TG gate FAIL by 0.095 pp. No deployment; original P restored unchanged. 12/12 long
runs used. The historical executor micro-filter FAIL is retained as history, not a user gate; the
steady decode window is <=2 rows, while T3/T4 are prefill cases. See
[iteration4/README.md](iteration4/README.md), [iteration3/README.md](iteration3/README.md) and
[iteration2/README.md](iteration2/README.md); the sections below describe the historical
iterations 1-3 outcomes, including the retained B53 TG -0.7164% FAIL.

Historical iteration-1 status: **blocked / not measured / baseline provenance blocker**.
That blocker was later repaired; iteration 4 supersedes the overall status as recorded above.
Production was restored to the original container, config and binary.

This is one opt-in experiment, not a general IQ solution and not evidence about the original
private request.

## Decision

The source-built mode16 control B cannot load the deployed model: it exits while parsing the
metadata-only first GGUF shard, before any expert dispatch. The deployed P binary and the
historical source-53e6 build start with the same args. This is a baseline regression
(gguf_reader.hpp lost the zero-tensor metadata-shard clamp), not an effect of the IQ4 patch.
Per the frozen contract, candidate GPU work stopped at the qualification blocker: 0 of the
allowed 8 long runs were used and the 16-vs-17 micro matrix was not started. There is no
performance claim and no deployment.

The task patch is complete and was reviewed: it compiles, the generated ISA/resource comparison
is recorded, and the bench now rejects non-finite outputs independently of memcmp. Compiled static
counts/resources show no reduction; the runtime effect was not measured.

## Contract and scope

Authoritative contract: docs/goals/2026-11-11-strata-iq4-nl-gfx906.md in the control workspace
(the durable goal stays there; this report is the published copy). Change envelope: mode17 = mode16 dispatch plus IQ4_NL down reuse for
NTC>1; default/singleton/arithmetic/layout unchanged; no new CLI, no PP/cache/CPU/IQ2/IQ3/MTP
work; no deployment without all gates.

## Provenance

- Remote repo: /home/radneon/strata, HEAD ab495ec341ec4848cd08aee8a655bf73274de14f, branch
  deploy/hybrid-qualified. The working tree carries a foreign tracked patch
  SHA256 1c1628f405c04f586c9c0e3747f4b3eec6b55d4f36c2687f2ee29826e15f7df7 (17 files) and the
  index is empty. That foreign patch is not part of this deliverable.
- Snapshot S: git archive HEAD + the foreign patch + four untracked build inputs
  (src/kernels/gr_up_exact_check.cpp, src/kernels/kv_append_dma_probe.cpp,
  src/kernels/cpu/q2_unpack_spread_check.cpp, tests/cuda/prefill_mmq_scatter_test.cpp).
  The task patch applies on top of S, not on the clean branch tree.
- Nested vendor: third_party/llama.cpp cloned into S and detached at
  3cf03257f219afbe7334045ff7c6a06ac68c627d, clean tracked status.
- Build image: sha256:bccb7ee7e7a78274519db9a43ba63c34ddd2e74bb60f8764a8f50aaee1f2c646.
  Release, STRATA_HIP_GFX906=ON, CMAKE_HIP_ARCHITECTURES=gfx906, STRATA_ENABLE_HIP=OFF,
  STRATA_BUILD_TESTS=ON, vendored GGML dir, clang/clang++, -j2, out-of-source, network none.
- Build B binaries: strata 734c74ce51f8ec4e589a2fa41c0dbf8f69fa7a442166b7de8302dd93e85e523a
  (22,942,984 B), native_expert_bench ae1ee572174fab55d104097003c7d49090509904557689483355cc9f43d26609
  (4,746,848 B), native_grouped_parity 06f9a5feb96c95519221a0fa6ea076baa973a4af0ca774995878b9968667749f
  (2,135,232 B). Build log and configure log hashes are in provenance/build.json.
- Task patch: task-iq4nl-reuse.patch, SHA256
  08333472de281b86608adf50cb525a66b8678159122d6feaff28c53980ea566a. It was round-trip checked:
  applying it to the pre-edit files reproduces the built source byte for byte.
- Lab controller: labctl.py, delivered SHA256
  fd85a7e8c36f64bffa3798f63ae7aa04ca7169c03fbc386718179833b32e9cc8. The real stop/restore was
  executed by the previous revision ff48b73bc443835ac4ab410a2e75a4f14fb3570991adc6d3f57b729a4a2f6e59;
  the delta is only the CPU selftest's per-case isolation and moving restore preflight reads
  inside the marker-writing try. No guard semantics changed.

## Implementation

- src/kernels/cuda/iq_kernels.cu: native_down_lds_kernel gains a default-false IQ4_REUSE template
  flag. Only TD==20 and NTC>1 load the two Split<20>::W values once per k and apply them across j.
  The accumulation order, dp4a operands, scaling, warp_sum, output writes, Q8_1 layout, singleton
  path and FAST_Q2 path are unchanged.
- native_expert_grouped: raw_mode==17 is normalized to em0==16 before the existing gates and
  selects the reuse specialization only for IQ4_NL (d_type==20) down. Mode16, d_type==42 and all
  other types keep their existing paths.
- src/kernels/native_expert_bench.cpp: after synchronize, every active ref/got element is checked
  with std::isfinite independently of memcmp; non-finite output prints NONFINITE, increments
  failures and exits nonzero. No CLI, no change to the intentionally poisoned rows.

Generated ISA/resource comparison (same pin, -Rpass-analysis=kernel-resource-usage):
both down kernel variants have SGPR 54, VGPR 60, 0 SGPR/VGPR spills, 0 scratch, occupancy 4
waves/SIMD, and identical counts: v_dot4_i32_i8 80, flat_load_dwordx2 8, flat_load_ushort 8,
ds_bpermute_b32 100, ds_read2_b32 20, ds_read_b32 10, ds_write_b32 1, s_waitcnt 143. The reuse
variant's normalized body is 1402 lines versus 1414; the instruction-mix counts are equal but the
bodies are not identical. The static counts show no reduction in this build; timing was not entered
because qualification failed.

## Qualification attempt and blocker

The diagnostic harness used the same isolated container path as the controller: image bccb7ee7,
--network none, stdin/stdout serve protocol, production args minus --vision plus
--eos-ids 2147483647, production env from live inspect plus the config env, fixture prompt-65536
SHA256 63ce3d40.... The full qualification would use the first 22107 input IDs; the two startup
diagnostics used the first 64 IDs and 8 generated tokens only. Production was already stopped and
quiesced.

- P (deployed 67877d40...) mode16: reached READY and emitted
  DONE 8 64 813.8 247.5 length 3 5 0 4460 6660 0 0 0.0 64 0, exit 0, cleanup proven.
- Historical source-53e6 build: reached READY, emitted the analogous DONE 8 64 ..., exit 0,
  cleanup proven.
- B (this build, mode16): exited during startup with
  "strata generate: reading the model's expert shape from
  /models/qwen38-flash-next-ud-q2_k_xl/Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00004.gguf:
  GGUF: data section starts past EOF".

The first shard is GGUF v3 with 0 tensors, 67 metadata entries and 10,946,618 bytes; its aligned
data start is 6 bytes past EOF. The 53e6 source tree has the metadata-only shard clamp in
include/strata/artifact/gguf_reader.hpp (lines 469-475 there). The snapshot has only the
unconditional throw (line 458); the file is tracked and untouched by the foreign working diff
(last changed by commit d11ea857). The task patch touches neither generate.cpp nor the reader, and
mode16 in the failing run does not select the new specialization. Therefore R1 is a provenance
blocker, not an IQ candidate failure.

Exact full qualification (13000 output tokens, exact IDs, native PP/TG, ABBA) and the micro matrix
were not run, because B16 cannot reach READY. No long-run budget was consumed. No exact-ID or
PP/TG claim is made.

Minimal unlock (out of scope): restore the zero-tensor metadata-shard clamp in the baseline,
rebuild B, and rerun P/B16 qualification before any candidate timing.

## Production disposition

- Preflight: production container 2d43d18b75c572eeb3fb69f9f173f0b36dd564722c756c78b0b517e9b4c40f31,
  config /home/radneon/strata/configs/unsloth-q2-k-xl-20261111.json SHA256 55960348... and
  binary .../releases/gfx906-bounds-main-53e6c6a5/strata SHA256 67877d40..., both unchanged.
- Stop at 2026-11-11T12:42:04Z after 3 idle samples (API busy=false, queued=0, in_flight=0;
  gpu_busy 0 on both cards); docker stop --time 120. Quiesced at 12:42:19Z: no 8080 listener,
  no KFD PIDs, container not running, no /qualified-strata process. Only strata-api was touched.
- Restore at 2026-11-11T12:51:40Z after the guards: positive cleanup evidence, successful live
  daemon query with no lab containers, no KFD PIDs, same container ID, config and binary hashes
  unchanged. Post-start recheck and /v1/status health passed (loaded true, context 262144,
  vision enabled). Final inspect: running/healthy; no lab containers.
- No deployment and no change to the rollback assets.

## Controller and tests

labctl.py implements preflight, guarded stop, isolated arm, fail-closed restore, a CPU-only mocked
Docker selftest and status. It stores no secret values: setup has env names only and arm manifests
filter secret-named variables. Cleanup requires docker child exit plus a successful daemon
absence query; a failed query is not absence. Restore refuses to start on unproven cleanup,
unconfirmed child exit, a failed lab query, residual KFD processes, changed container identity,
or changed config/binary hashes, and writes operator_recovery instead. SIGKILL/host/Docker crash
cannot run restoration automatically; that is manual recovery. The maintenance window does not
atomically lock arbitrary external writers of runtime assets; the pre/post hashes are checks.

CPU selftest: 5/5 passed (cleanup success, cleanup failure, config/binary mismatch, daemon query
failure, unconfirmed docker child exit) with per-case isolated hooks and asserted failure reasons.

## Commands (remote amude, lab root /home/radneon/strata-rd/iq4nl-20261111)

The exact configure array and log hashes are in provenance/build.json; the build line below is
abbreviated only in this paragraph.

    git -C /home/radneon/strata archive HEAD | tar -x -C $L/src
    git -C /home/radneon/strata diff > $L/artifacts/foreign-tracked.patch   # 1c1628...
    git clone --no-hardlinks /home/radneon/strata/third_party/llama.cpp $L/src/third_party/llama.cpp
    git -C $L/src/third_party/llama.cpp checkout --detach 3cf03257...
    docker run --rm --network none -v $L/src:/work/source -v $L/build:/work/build       --entrypoint /bin/bash sha256:bccb7ee7... -lc 'cmake ... && cmake --build /work/build -j2       --target strata native_expert_bench native_grouped_parity'
    LABCTL_ROOT=$L python3 controller/labctl.py preflight
    LABCTL_ROOT=$L python3 controller/labctl.py stop
    LABCTL_ROOT=$L python3 controller/labctl.py restore
    LABCTL_ROOT=$L python3 controller/labctl.py selftest

The two 8-token diagnostic smokes used the same container_command/arm_env/arm_args code as the
controller with the fixture's first 64 IDs; their stderr is included. Their stdout DONE lines
were observed in the executor session and are transcribed in evidence/smoke-done-lines.txt;
the stdout files themselves were not retained.

## Evidence map

- provenance/build.json, build-log-tail.txt, configure.log, src-manifest.sha256
- provenance/isa-comparison.json, isa-resource-down.txt, controller.json
- provenance/blocker.md (root cause and minimal unlock)
- evidence/setup.json, preflight.json, stop.json, cleanup-state.json, restore.json,
  final-status.json, final-container.txt
- evidence/smoke-B16-startup-failure.stderr, smoke-P16-success.stderr,
  smoke-source53e6-success.stderr, smoke-done-lines.txt
- labctl.py, labctl-selftest.txt

## Risks and limits

- No GPU parity or timing evidence for mode17; the ISA comparison suggests the source reuse is
  already emitted by the compiler, but that is not a substitute for the unrun micro matrix.
- The qualification blocker is specific to this baseline and metadata-only shard format; it does
  not prove the deployed binary is reproducible from source and does not reject the IQ hypothesis.
- Production external clients were not modified; downtime was authorized. The service was
  restored and verified, not merely assumed.
- No claim is made about live client traffic during the stop beyond the idle gate and the
  post-stop absence proof.

## Git

Branch: iq4nl-gfx906-eval-20261111 (non-force, based at ab495ec). This commit contains only this
experiment directory; the foreign baseline, runtime dumps, logs with credentials and the foreign
patch are not published.

Push status: **blocked by remote authentication**. The commit exists locally; the push to the
existing origin failed with:

    fatal: could not read Username for 'https://github.com': terminal prompts disabled

No credential helper and no gh CLI are configured on the host. Per the contract, the local commit
is preserved, no fallback remote was used and no force push was attempted. The exact commit SHA,
parent and error are recorded in the durable control-workspace goal; the remote ref does not
exist yet.
