# Goal: gfx906 Q4_0 planar repack

Status: complete
Source: user instruction in this session and the complete copied plan below
Last updated: 2026-09-27

## Objective

Implement and qualify an opt-in, lossless-in-weight-space planar Q4_0 GPU layout in the existing `q8_repack` backend for gfx906. Preserve packed 4-bit weights in VRAM, split FP16 scales into a contiguous plane, and make all enabled dense/MoE compute paths mathematically correct via the mandatory `-8 * activation_sum` correction. Finish with correctness, TP2/view, model, performance, and source-delivery evidence; do not promote a candidate unless the required correctness and performance gates pass.

**Downtime llama.cpp доступен: сервис можно останавливать и перезапускать сколько угодно раз для реализации и проверки; пользователь ждёт результат. Перед каждой disruptive-операцией всё равно проверять отсутствие активных запросов и использование GPU, сохранять known-good production config/image и восстанавливать их после кандидатных прогонов.**

## Execution Directive

Complete the frozen Required Outcomes using the listed Change Envelope and Primary Evidence. Work on the smallest unresolved outcome. Do not add requirements from reviews, tests, tools, speculative risks, or optional source text. Finish when every required outcome is resolved and affected constraints remain satisfied.

## Frozen Contract

### Required Outcomes

- R1: Add a lossless planar Q4_0 repack to the existing gfx906 `q8_repack` buffer/layout infrastructure, initially opt-in and disabled by default. Keep nibbles packed, copy scale bits verbatim, preserve the existing global `--no-repack` behavior, and do not retain a second canonical Q4_0 GPU copy.
  - Source: copied plan sections 1–9, 15–17, 22–23, 34–35.
  - Acceptance: host/device repack size, row stride, type dispatch, placement and upload agree; layout tests prove all Q4_0 nibble bytes and FP16 scale bits survive exactly; opt-in off and `--no-repack` preserve canonical behavior.
  - Primary evidence: focused tests/source checks and target gfx906 build.
  - Status: verified
  - Evidence: Lossless host/device serializers and exact-byte/nibble-order tests pass; layout increment `10bf832a9d` was pushed to `origin/master`. Shared compute admits Q4_0 only with `GGML_CUDA_REPACK_Q4_0=1`; default-off/on real-model TP2 loads succeeded. With global `--no-repack`, off/on real-model logits and 192 routing tensors are identical (job `1790527651804-72`). No persistent canonical GPU copy was introduced.

- R2: Extend the shared trait/compute infrastructure and implement correct Q4_0 `MUL_MAT` for single-token, dense narrow widths 2–8, and tiled MMQ32/MMQ64.
  - Source: copied plan sections 2, 6–14, 18, 20, 25, 34–35, 37–38.
  - Acceptance: Q4_0 remains codes 0..15 and every path computes `d4*d8*dot(q,q8) - 8*d4*activation_sum`, using existing Q8_1 and DS4 metadata; canonical-versus-repacked GPU parity passes at representative listed widths/shapes before performance claims.
  - Primary evidence: focused gfx906 GPU parity tests and full relevant build/test output.
  - Status: verified
  - Evidence: Shared Q4 affine/raw-nibble traits, Q8_1/DS4 correction and all dense dispatches built successfully. Canonical/planar parity passed widths 1–9,12,32,64,128,512 at synthetic and real inventory shapes (including 5120x1024); maximum NMSE about 4.28e-14. Workspace cap=4 passed the grouped MMQ 4,4,1 remainder regression.

- R3: Implement the corresponding Q4_0 MoE `MUL_MAT_ID` paths (single-token, narrow 2–8 and tiled 32/64) and correct view/expert-slice scale-plane addressing.
  - Source: copied plan sections 12, 19–20, 22, 24, 28, 34–35.
  - Acceptance: canonical-versus-repacked parity passes for `MUL_MAT_ID`, expert views/slices and TP2 placement, with no canonical/repacked disagreement between lanes.
  - Primary evidence: targeted GPU correctness tests and TP2 exact-model load/run evidence.
  - Status: verified
  - Evidence: MoE single/narrow/MMQ parity passes widths 1–8,12,32,64,1024 with top-1/top-10 IDs and broadcast/per-expert activation channels; row/expert views and async upload pass. TP2 passes 56 column/reduction, equal/1:3, one/two-segment cases. Real TP2 model widths 4/5 now match logits, routing and 16 greedy tokens exactly after stock partial-dot/reduction alignment. Final shared Q8/MX, async and workspace gates pass (job `1790528031332-83`).

- R4: Keep fused up/gate Q4_0 either fully correct or explicitly unavailable until separately qualified.
  - Source: copied plan sections 11–12, 18–22, 35–36.
  - Acceptance: initial A–F implementation does not activate partial Q4_0 fusion; any later enablement requires both up and gate planar layouts and affine correction to pass parity. Until then, dispatch explicitly declines Q4_0 fusion and falls back to a supported non-fused path.
  - Primary evidence: dispatch/support predicate checks and focused fused/non-fused parity if enabled.
  - Status: verified
  - Evidence: Q4_0 is explicitly excluded from the fusion-support predicate; supported unfused dispatches pass parity. No Q4 fusion enablement is included.

- R5: Qualify the candidate on the real Qwen3.8-Flash-Next legacy Q4_0 workload at TP2 and compare opt-in off/on without a material TG regression.
  - Source: copied plan sections 28–35.
  - Acceptance: real-model load/generation has no NaN/corruption and preserves recorded behavioral checks; matched A/B reports PP and TG separately, MTP committed tokens/s and verify-width distribution, output/routing/acceptance checks, and VRAM headroom. If prefill improves but TG materially regresses, tune the planar MMV geometry and repeat; do not declare completion on PP alone.
  - Primary evidence: reproducible model A/B artifacts and runtime/health/GPU evidence.
  - Status: verified
  - Evidence: Uninterrupted same-binary plain/MTP ABBA completed, 24 measured responses (job `1790528450579-101`, exit0). All A/A, B/B and A/B token streams match within each workload; MTP acceptance and actual verify-width histograms are identical. No generation class crosses the predeclared 5% aggregate regression gate. PP/TG/MTP numbers below show no acceleration. Corrected code PPL is exactly baseline (15.6211071619); prose is 6.12152268976 / 5.64316389934. Width4/5 logits/routing are exact; width6 is not universally bit-exact but all 16 tokens match. Final target build, CTests 3/3 and real planar dense/MoE dispatch pass (job `1790531822808-151`).

- R6: Deliver the completed source changes as a small series of commits pushed to `origin`.
  - Source: latest user instruction (“потом правки коммит пуш”) and repository source workflow.
  - Acceptance: each completed implementation increment is validated, committed in the canonical source repository, and pushed to its configured `origin`; final source tree and refs are recorded.
  - Primary evidence: commit IDs, `origin` refs, clean working tree, build/test results.
  - Status: verified
  - Evidence: Pushed series: layout `10bf832a9d`, compute `e2ba23b3c6`, tests/protocol `e474b39462`, telemetry `772ec4b051`, final documentation `99addffa6d`. Canonical source tree is clean; HEAD equals `origin/master` at `99addffa6d271b61ba2ec8b08ed12e990c43db0a` (job `1790531998750-160`, exit0).

### Constraints

- C1: Modify llama.cpp only in canonical source `/home/bench/src/mx-llama.cpp-b10808`, branch `master`; preserve unrelated work and protected `dflash-tensor-b10808`.
- C2: Do not modify GGUF/model weights, do not expand Q4_0 weights to int8 in VRAM, and do not introduce a native INT4 dot8 arithmetic path in this layout experiment.
- C3: Keep Q4_0 opt-in until fully qualified; no consumer may interpret planar storage as canonical. `--no-repack` remains a global opt-out.
- C4: Keep Q8_1 activation quantization and DS4 sum metadata; Q4_0 correction is mandatory, never approximate away `-8 * activation_sum`.
- C5: Before each approved service stop/restart/recreation/standalone benchmark, check active requests and GPU use; save and restore the known-good service config/image, and verify health after restore. The user's downtime approval permits any required number of restarts, not skipping safety checks.
- C6: Never read, print, copy, or commit `.env` secrets; do not modify model artifacts. Latest user instruction explicitly authorizes `disable --now` for ComfyUI; it is disabled/inactive and must not be restored automatically.
- C7: User explicitly prioritizes completion of A–F and obtaining correctness/performance results before fused up/gate work. Geometry tuning follows correctness and A/B evidence.

### Non-goals

- Changing GGUF encoding, requantizing weights, int8-expanded Q4 weights, native `v_dot8` implementation, a separate Q4 backend/kernel forest, scheduler redesign, or unrelated llama.cpp optimization.
- Enabling fused Q4_0 up/gate before it is independently parity-qualified.
- Production rollout beyond the temporary, guarded candidate runtime needed to obtain the required A/B evidence.

## Change Envelope

- Target: the existing `ggml/src/ggml-cuda/q8_repack/` backend and its directly required CUDA/HIP dispatch, backend buffer, meta/TP, and focused test consumers in the canonical source repository.
- Expected paths/symbols: `repack-common.{cuh,cu}`, `repack-kernels.cuh`, `buffer.cu`, `mul-mat.cu`, `mul-mat-id.cu`, `ggml-cuda.cu`, relevant meta backend/quantization consumers, and focused tests; exact symbols/paths must be checked against current HEAD before editing.
- Minimal R5 evidence expansion (2026-09-26): `tools/server/server-{common,context}` for an additive structured speculative verify-width histogram. Existing API exposes only total drafted/accepted tokens, while host-dispatch counters omit graph replays; neither proves the source-required actual verify-width distribution. A manual model oracle uses the existing eval callback for routing IDs and finite-logit/argmax checks.
- Allowed: a minimal trait generalization, Q4_0 planar host/device repack, opt-in dispatch, focused correctness tests, candidate image/build, guarded runtime restarts and benchmark artifacts.
- Forbidden: model/GGUF changes, `.env` changes or disclosure, changes to protected ref, unqualified production rollout, unrelated refactors/dependencies, and keeping duplicate canonical+planar model weights in GPU memory.
- User-approved downtime: llama.cpp may be stopped/restarted as often as necessary, subject to the active-request/GPU-idle gate and restoration/health verification above.

## Current Checkpoint

- Closed: R1–R6. Final closure checks are complete; no next implementation checkpoint.
- Evidence: source `99addffa6d` pushed/clean, uninterrupted ABBA complete, final build and focused CTests 3/3 green, real dense/MoE planar dispatch observed with fusion=0.

## Current State

- Resolved: all required outcomes. Q4_0 is functional and qualified for the recorded workload, but remains opt-in/default-off because the experiment does not show a speedup.
- Last relevant evidence: final checks `1790531822808-151` pass full ABBA validation, build, CTests 3/3 and actual Q4 planar `MUL_MAT`/`MUL_MAT_ID` dispatch (width1/4, fusion=0). Source final push `1790531998750-160` is successful and clean. Shared Q8/MX, async and workspace checks remain green from `1790528031332-83`.
- Blocker: none; target rebooted and management access restored on 2026-09-27.
- Next: none. Candidate containers are removed; original compose remains stopped on its unchanged image and ComfyUI remains disabled. Compose syntax passes; the stopped service was not automatically started.

## Material Decisions

- 2026-09-27: The source does not assign a numeric threshold to “material TG regression.” For this recorded workload, require aggregate committed-generation throughput B/A >= 0.95 separately for code/prose and plain/MTP; report all repeats without a statistical-significance claim. This interpretation is fixed before the final MTP A2 result, and does not permit ignoring a failed class or claiming acceleration from neutral/negative numbers.
- 2026-09-27: Structured actual verify-width telemetry has passed real MTP requests and is pushed as `772ec4b051`; it includes checkpoint replays, unlike committing-step counts.

- 2026-09-26: Latest user identifies the host as a test stand and explicitly requests ComfyUI disable/stop; executed successfully. Preserve the existing stopped compose service state, rather than starting a service the user had already stopped.
- 2026-09-26: Actual Flash-Next weights were discovered in `models-nvme` (about 75.4 GB); host-resident experts are needed on two 16-GB GPUs. The existing dynamic expert cache stores canonical weights, so its work must not be claimed as planar MoE acceleration.

- 2026-09-25: Use current canonical source HEAD, not line numbers or API assumptions from the pasted plan. Keep the source plan intact below as requested, while recording compatibility adjustments here only when evidence requires them.
- 2026-09-25: The explicitly approved downtime is interpreted as authorization for the guarded candidate/test lifecycle, not authorization to skip idle checks or leave an experimental image/config deployed.
- 2026-09-25: The layout-only code is staged but not enabled in `ggml_cuda_repack_tensor_supported()`; this preserves canonical placement while any shared compute dispatch still lacks Q4_0 support.

## Checkpoint History

- 2026-09-27: Completed all eight plain/MTP ABBA loads and 24 measured responses. Corrected report validator to recognize the API's existing enum string `none,draft-mtp` (active drafting is independently verified by counters). Every generation class passes the fixed >=0.95 B/A gate, but all aggregate rates are slightly lower, so no acceleration claim/default enablement. Final build/CTest/real dispatch pass; telemetry/docs are pushed, source clean at `99addffa6d`.

- 2026-09-27: Pushed the qualified shared compute and test increments. Fresh plain ABBA completed; initial A1/B1 code128 and prose512 streams match exactly. MTP A1 completed with structured actual verify widths 2/3/4; remaining MTP B/B/A runs are still active, so no final performance verdict yet.

- 2026-09-27: Fixed the rejected arithmetic association, then aligned MMV/narrow Q4 half-block partial dots and cross-wave accumulation to stock. Code PPL becomes exactly baseline; prose PPL improves on the fixed fixture. Real width4/5 greedy/routing/logits and global no-repack controls pass; final synthetic/shared gates pass. Start fresh qualified ABBA without mixing interrupted pre-reboot results.

- 2026-09-27: Same-input real Q4 projections and random GPU tests pass, but teacher-forced code PPL regresses 40.69%, so candidate is rejected for qualification. Preserve stock scale-after-correction association as the first controlled arithmetic change; do not restart performance or dismiss the regression.

- 2026-09-27: Restored management channel; verified the timed-out fixture patch had applied exactly once. Built fixed-input replay and teacher-forced PPL oracle. Real Q8 SSM projection replay and wide model A/A repeat pass; wide A/B still differs substantially. Continue with real Q4 fixed-input replay and PPL instead of excusing the model discrepancy as an ULP-only difference.

- 2026-09-27: User restored/rebooted remote; direct inspection confirms old drivers absent and source diff intact. Manual token-fixture build exposed that `common_json::parse` accepts a string, not an input stream; corrected using the project's wrapper API. Qualification resumes without assuming old jobs completed.

- 2026-09-26: External tunnel loss interrupted management while ABBA was running. Safe alternatives checked: bridge SSH works, GOST endpoint active, all target-created reverse listeners absent, journal records connection closure and timeout. R1/R3/R5/R6 cannot be closed or source changes committed/pushed without target access. New manual-oracle full-logit snapshot and structured token-fixture support are saved remotely; latest token-fixture addition and MoE width7/explicit Q4 test selector still need build/run. An attempted additional wide-oracle driver patch failed before application. Do not treat intermediate benchmark results as qualification.

- 2026-09-26: Actual 75.4-GB Flash-Next loads and generates at TP2 with Q4 opt-in off/on. Plain A1/B1 are complete; preliminary PP/TG differences are small but greedy streams differ, so same-input logits/routing comparison is queued rather than assuming behavioral parity. Read-only GPU telemetry records clocks, power, temperatures and VRAM during the entire interleaved run.

- 2026-09-26: Shared compute and opt-in implemented; corrected canonical-view coordinate translation, grouped-MMQ one-column remainder dispatch and direct CUDA dimensional admission. Layout/GPU/TP tests pass; Q4 fusion remains off. Real-model qualification started.

- 2026-09-25: Created the goal after checking normal goal locations and target source status. Began with R1 layout-only implementation; no runtime disruption has yet been performed.
- 2026-09-25: R1 layout serializer increment added exact host byte-preservation coverage, passed the host test and full ROCm 7.14 gfx906 build, and was committed/pushed as `10bf832a9d`. Q4_0 is still not eligible for repack placement pending compute correction/dispatch.

## Completion

- Resolved outcomes: R1–R6 verified.
- Commands and artifacts: target `build-q4-qualification/run-abba.py`, `summarize-qualified.py`, `final-checks.py`; `qualified-summary.json`, 24 request/response JSON records, command JSON, server logs, `qualified-gpu-samples.jsonl`, `final-build.log`, `final-ctest.log`, `final-dispatch.{jsonl,stderr}`. Source reproduction clients/tests and `ggml/src/ggml-cuda/q8_repack/Q4_0-qualification.md` are committed.
- Constraint and diff-scope check: packed weights/scale bits preserved; no GGUF/secret/protected-ref changes; no canonical GPU duplicate or native dot8; Q4 fusion off; no-repack and canonical consumer gates preserved; known runtime config/image/state preserved. Source clean and HEAD=origin/master. Final changes after functional checks are documentation/comments only.
- Final status: complete. Finish line met as an opt-in functional qualification, not as a demonstrated performance optimization.

## Recorded Qualification Results

Actual Flash-Next TP2, CPU experts in 36 layers / GPU experts in 12 layers,
context 8192, batch/ubatch 512, FA on, Q4_0 KV, 16 CPU threads. MTP depth3.
Fixed code/prose tokens; temp0/seed42; no prompt cache reuse; A/B/B/A per mode
on one binary with diagnostics off. Aggregates divide summed tokens by summed
time; generation uses the server's `predicted_n-1` timing convention.

| Workload | A canonical Q4 tok/s | B planar Q4 tok/s | Change |
|---|---:|---:|---:|
| PP512 | 13.983 | 13.683 | -2.14% |
| PP4096 | 13.901 | 13.801 | -0.72% |
| Plain code TG128 | 6.404 | 6.371 | -0.51% |
| Plain prose TG512 | 6.577 | 6.460 | -1.78% |
| MTP code TG128 | 5.654 | 5.460 | -3.42% |
| MTP prose TG512 | 4.202 | 4.029 | -4.11% |

All repeats and A/B token streams agree within each workload. MTP code
acceptance is 154/212 = 72.64%, histogram `2:12,3:10,4:78`; prose acceptance
is 482/940 = 51.28%, histogram `2:86,3:74,4:382`, identically for A and B.
Counts aggregate two repeats per variant and include checkpoint replays;
committing verify steps are separately 72/314. Plain versus MTP baseline
streams are not asserted identical.

Sampled VRAM peaks: 14,727,696,384 / 14,198,525,952 bytes; aggregate free
margin: 2,435,395,584 / 2,964,566,016 bytes. No OOM. These are sampled peaks,
not exact transient peaks or largest contiguous free blocks. The workload
reaches about 4K occupied context; 16K/64K were not measured. Two repeats per
variant do not establish statistical significance or a universal quality bound.
**Ускорения в этом смешанном CPU/GPU workload не получено; default остаётся off.**

---

# Copied source plan

The following is the technical plan supplied by the user, copied into this durable goal so later sessions can resume without relying on chat history.

## TL;DR

**Да: Q4_0 planar repack для твоего `mx-llama.cpp` выглядит как очень логичный следующий эксперимент.** Самый чистый путь — не писать ещё один отдельный Q4 kernel stack, а **обобщить существующий `q8_repack` по образцу `mxxm-t/mx-llama.cpp` и добавить Q4_0 как trait с packed nibble-plane + FP16 scale-plane + обязательной коррекцией `-8 * activation_sum`.**

Ниже — готовый технический контекст/ТЗ для LLM-агента. Его можно отдавать целиком.

# Задача: реализовать Q4_0 planar repack для gfx906 в 0FL01/mx-llama.cpp

Нужно модифицировать:

https://github.com/0FL01/mx-llama.cpp

Целевая архитектура — AMD gfx906 / Vega20 / MI50. Основная целевая модель — Qwen3.8-Flash-Next в legacy Q4_0 GGUF. Основная конфигурация — 2× gfx906 по 16 GiB, поэтому **нельзя расширять Q4_0 weights до int8 в VRAM**.

Главная цель:

> Добавить lossless-in-weight-space Q4_0 repacked GPU layout, где packed 4-bit payload остаётся packed, а FP16 scales вынесены в отдельную contiguous plane.

Не менять GGUF. Не реквантизировать веса. Repack выполняется только при загрузке на GPU.

Основные цели производительности:

1. prefill;
2. MoE `MUL_MAT_ID`;
3. MTP/speculative verify на ширинах примерно 2–8;
4. обычный batch=1 decode.

Нельзя принимать ускорение prefill ценой крупной деградации TG.

---

# 1. Сначала прочитать существующую архитектуру

В текущем форке уже есть полноценный gfx906 repack backend:

```text
ggml/src/ggml-cuda/q8_repack/
    buffer.cu
    mul-mat.cu
    mul-mat-id.cu
    repack-common.cu
    repack-common.cuh
    repack-kernels.cuh
    repack.cuh
```

Он уже поддерживает:

```text
Q8_0
MXFP4
```

На момент исследования публичный `0FL01/mx-llama.cpp` имел именно эти типы в:

```cpp
#define RP_FOREACH_TYPE(X) \
    X(GGML_TYPE_Q8_0)      \
    X(GGML_TYPE_MXFP4)
```

Не делать отдельный backend для Q4_0.

Нужно расширить существующий repack backend.

Перед редактированием перечитать текущий HEAD, потому что line numbers могут уже отличаться.

Особенно изучить:

```text
ggml/src/ggml-cuda/q8_repack/repack-common.cuh
ggml/src/ggml-cuda/q8_repack/repack-common.cu
ggml/src/ggml-cuda/q8_repack/repack-kernels.cuh
ggml/src/ggml-cuda/q8_repack/buffer.cu
ggml/src/ggml-cuda/q8_repack/mul-mat.cu
ggml/src/ggml-cuda/q8_repack/mul-mat-id.cu
ggml/src/ggml-cuda/ggml-cuda.cu
```

Как референс архитектуры взять текущую реализацию:

https://github.com/mxxm-t/mx-llama.cpp

Особенно его те же файлы в:

```text
ggml/src/ggml-cuda/q8_repack/
```

`mxxm-t` уже обобщил эту инфраструктуру на:

```text
Q8_0
MXFP4
IQ4_NL
Q6_K
Q4_K
Q5_K
Q5_1
```

Очень полезные части оттуда:

```text
slot_t
split_scales
affine
raw_lds
block_q8_1_mmq_ds_h
rp_x_sub_from_mmq_group_ds()
rp_slot_keep()
trait-level expand_raw()
sXs activation-sum LDS plane
affine handling in narrow MMV
affine handling in tiled MMQ
```

Не cherry-pick'ать вслепую весь `mxxm-t/q8_repack`. Нужен минимальный структурный перенос этих механизмов, после чего добавить Q4_0.

Ещё один референс для Q4_0 correctness:

https://github.com/iacopPBK/llama.cpp-gfx906/blob/master/ggml/src/ggml-cuda/gfx906/matmul/mmvq-q4_0.cuh

Там хорошо видна правильная Q4_0 арифметика на gfx906.

---

# 2. Почему Q4_0 нельзя реализовать как IQ4_NL/MXFP4 один-в-один

Canonical GGML Q4_0:

```cpp
#define QK4_0 32

typedef struct {
    ggml_half d;
    uint8_t qs[QK4_0 / 2];
} block_q4_0;
```

Один block:

```text
2 bytes FP16 scale
16 bytes packed nibbles
-----------------------
18 bytes / 32 weights
= 4.5 bpw
```

Но nibble `q` — это не непосредственно signed weight.

Q4_0 представляет:

```text
w = d * (q - 8)
```

где:

```text
q ∈ [0, 15]
```

Следовательно:

```text
dot(w, x)
=
d * dot(q - 8, x)
=
d * dot(q, x) - 8*d*sum(x)
```

Это критично.

Нельзя сделать:

```cpp
acc += d * dx * dot(q, q8);
```

Это будет неправильно.

Правильная stock CUDA/HIP формула уже существует в `vecdotq.cuh`:

```cpp
return d4 * (
    sumi * ds8f.x
    - (8*vdr/QI4_0) * ds8f.y
);
```

Для полного 32-value блока смысл такой:

```text
result =
    d4 * d8 * sum(q4_code * q8_code)
    - 8 * d4 * s8
```

где `s8` — block sum, уже сохранённый внутри `block_q8_1.ds.y`.

Это не опциональная numerical tweak.

Без этого модель будет математически неверной.

---

# 3. Целевой planar layout

Не распаковывать nibbles при хранении.

На GPU одна 2D Q4_0 matrix должна выглядеть концептуально так:

```text
+---------------------------------------------+
| packed nibble plane                         |
|                                             |
| row 0: qqqqqqqqqqqqqqqq ...                 |
| row 1: qqqqqqqqqqqqqqqq ...                 |
| ...                                         |
+---------------------------------------------+
| FP16 scale plane                            |
|                                             |
| d(row0, block0), d(row0, block1), ...       |
| d(row1, block0), d(row1, block1), ...       |
+---------------------------------------------+
```

Для каждого 32-weight sub-block:

```text
packed qs = 16 bytes
scale     =  2 bytes
```

То есть payload остаётся:

```text
18 bytes / 32 values
```

Никакого Q4 -> Q8 expansion.

### Важная оговорка про VRAM-neutral

Существующий repack использует row de-alias padding:

```cpp
if (row_stride % 128 == 0) {
    row_stride += 16;
}
```

Поэтому repack будет почти, но не буквально byte-for-byte равен canonical size.

Например для:

```text
ne0 = 5120
```

canonical row:

```text
5120 / 32 * 18 = 2880 bytes
```

planar:

```text
packed qs     = 2560
dealias       = +16
scale plane   = 320
------------------
total         = 2896
```

То есть:

```text
+16 bytes/row
≈ +0.56%
```

Это нормально для первого варианта.

"Без расширения весов" здесь означает прежде всего:

```text
4-bit weights остаются 4-bit packed weights
```

Если 2×16 GiB окажутся на самом VRAM cliff, потом отдельно измерить вариант без `+16` de-alias для Q4_0.

Не убирать padding заранее: на gfx906 он существует не случайно.

---

# 4. Изменения в repack-common.cuh

## 4.1. Q4_0 должен считаться nibble-packed

Сейчас примерно:

```cpp
template <typename T>
static __host__ __device__ inline T repack_qs_row_stride(
        const ggml_type type,
        const T ne0) {
    return repack_qs_stride(
        type == GGML_TYPE_MXFP4 ? ne0 / 2 : ne0);
}
```

Нужно:

```cpp
template <typename T>
static __host__ __device__ inline T repack_qs_row_stride(
        const ggml_type type,
        const T ne0) {
    const bool packed_nibbles =
        type == GGML_TYPE_MXFP4 ||
        type == GGML_TYPE_Q4_0;

    return repack_qs_stride(packed_nibbles ? ne0 / 2 : ne0);
}
```

То же для:

```cpp
repack_qs_bytes()
```

Q4_0:

```cpp
16 bytes per 32-value subblock
```

Например:

```cpp
static __host__ __device__ inline int repack_qs_bytes(
        const ggml_type type) {
    switch (type) {
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q4_0:
            return 16;

        default:
            return 32;
    }
}
```

---

# 5. repack_gcn_nbytes()

Добавить:

```cpp
case GGML_TYPE_Q4_0:
    return (size_t) ne1 *
        (
            (size_t) repack_qs_stride(ne0 / 2)
            +
            (size_t) (ne0 / 32) * 2
        );
```

Это:

```text
packed nibble plane
+
FP16 scale plane
```

Та же геометрия по байтам, что у planar `IQ4_NL`.

Но вычислительная семантика другая.

---

# 6. Q4_0 nibble unpack helper

Canonical Q4_0 layout:

```text
byte 0:
    low nibble  = weight 0
    high nibble = weight 16

byte 1:
    low nibble  = weight 1
    high nibble = weight 17

...
```

Нам нужен:

```text
lo = byte-wise q[0..15]
hi = byte-wise q[16..31]
```

Для dp4a.

Добавить gfx906 helper:

```cpp
#if defined(GGML_USE_HIP) && defined(__gfx906__)

static __device__ __forceinline__ void rp_q4_0_expand(
        const uint4 raw,
        uint4 & lo,
        uint4 & hi) {

    constexpr uint32_t M = 0x0F0F0F0Fu;

    lo = make_uint4(
        raw.x & M,
        raw.y & M,
        raw.z & M,
        raw.w & M
    );

    hi = make_uint4(
        (raw.x >> 4) & M,
        (raw.y >> 4) & M,
        (raw.z >> 4) & M,
        (raw.w >> 4) & M
    );
}

#endif
```

Важно: не subtract 8 здесь.

Оставить коды:

```text
0..15
```

И сделать correction через activation sum.

Так мы можем использовать unsigned-looking byte values с существующим:

```cpp
ggml_cuda_dp4a()
```

точно так же, как canonical Q4_0 kernel.

---

# 7. Обобщить rp_traits

Лучше перенести из `mxxm-t` следующий interface:

```cpp
using slot_t = ...;

static constexpr bool split_scales = ...;
static constexpr bool affine       = ...;
static constexpr bool raw_lds      = ...;
```

Для текущих типов:

```cpp
template <>
struct rp_traits<GGML_TYPE_Q8_0> {
    using slot_t = uint16_t;

    static constexpr bool split_scales = false;
    static constexpr bool affine       = false;
    static constexpr bool raw_lds      = false;

    ...
};
```

```cpp
template <>
struct rp_traits<GGML_TYPE_MXFP4> {
    using slot_t = uint16_t;

    static constexpr bool split_scales = false;
    static constexpr bool affine       = false;
    static constexpr bool raw_lds      = true;

    ...

    static __device__ __forceinline__ void expand_raw(
            const uint4 raw,
            uint4 & lo,
            uint4 & hi) {
        rp_mxfp4_expand(raw, lo, hi);
    }
};
```

Название `affine` здесь используется в смысле:

```text
kernel needs activation-sum correction
```

Для Q4_0 математически это offset-coded symmetric quant, но он может использовать тот же generic affine epilogue.

---

# 8. Добавить rp_traits<Q4_0>

Стартовая реализация:

```cpp
template <>
struct rp_traits<GGML_TYPE_Q4_0> {
    using slot_t = uint16_t;  // FP16 d

    static constexpr bool split_scales = false;

    // We need:
    //
    //   d * dx * dot(q, q8) - (8*d) * activation_sum
    //
    // so reuse generic sum-correction path.
    static constexpr bool affine = true;

    // Keep packed nibble payload in registers and only expand when needed.
    static constexpr bool raw_lds = true;

    struct geom {
        uint32_t rs;
        uint32_t rs_u4;
        uint32_t n_sub;
        size_t   dplane_off;

        __host__ __device__
        geom(uint32_t ne0, uint32_t ne1)
            : rs(repack_qs_row_stride(GGML_TYPE_Q4_0, ne0)),
              rs_u4(rs >> 4),
              n_sub(ne0 >> 5),
              dplane_off((size_t) ne1 * rs) {
        }
    };

#if defined(GGML_USE_HIP) && defined(__gfx906__)

    static __device__ __forceinline__ void load_w(
            const uint8_t * __restrict__ wbase,
            const geom & g,
            uint32_t wrow,
            uint32_t sb,
            uint4 & lo,
            uint4 & hi,
            uint16_t & d) {

        const uint4 * qsp =
            reinterpret_cast<const uint4 *>(wbase);

        const uint4 raw =
            rp_ldcs_u4(
                qsp + (size_t) wrow * g.rs_u4 + sb
            );

        rp_q4_0_expand(raw, lo, hi);

        d = reinterpret_cast<const uint16_t *>(
                wbase + g.dplane_off
            )[(size_t) wrow * g.n_sub + sb];
    }

    static __device__ __forceinline__ void load_w_raw(
            const uint8_t * __restrict__ wbase,
            const geom & g,
            uint32_t wrow,
            uint32_t sb,
            uint4 & raw,
            uint16_t & d) {

        const uint4 * qsp =
            reinterpret_cast<const uint4 *>(wbase);

        raw =
            rp_ldcs_u4(
                qsp + (size_t) wrow * g.rs_u4 + sb
            );

        d = reinterpret_cast<const uint16_t *>(
                wbase + g.dplane_off
            )[(size_t) wrow * g.n_sub + sb];
    }

    static __device__ __forceinline__ void expand_raw(
            const uint4 raw,
            uint4 & lo,
            uint4 & hi) {
        rp_q4_0_expand(raw, lo, hi);
    }

    static __device__ __forceinline__ float2 scale2(
            const uint16_t slot) {

        const float d =
            __half2float(
                *reinterpret_cast<const __half *>(&slot)
            );

        // generic affine path computes:
        //
        //   scale.x * dx * idot
        // - scale.y * activation_sum
        //
        // For Q4_0:
        //
        //   d * dx * dot(q, q8)
        // - 8*d * s8
        //
        return make_float2(d, 8.0f * d);
    }

#endif
};
```

Это центральная идея implementation.

---

# 9. RP_FOREACH_TYPE

После появления полного compute support добавить:

```cpp
#define RP_FOREACH_TYPE(X) \
    X(GGML_TYPE_Q8_0)      \
    X(GGML_TYPE_MXFP4)     \
    X(GGML_TYPE_Q4_0)
```

Не добавлять сюда Q4_0 до того, как все dispatch branches умеют его выполнять.

Иначе loader начнёт складывать Q4_0 tensors в non-canonical layout, а пропущенный compute path прочитает их как canonical и выдаст corruption.

---

# 10. DS4 activation metadata для tiled MMQ

Это один из наиболее важных моментов.

Существующий stock `mmq.cuh` уже специально знает, что Q4_0 требует activation sums.

Там:

```cpp
case GGML_TYPE_Q4_0:
case GGML_TYPE_Q4_1:
    return MMQ_Q8_1_DS_LAYOUT_DS4;
```

`block_q8_1_mmq` содержит:

```cpp
union {
    float d4[4];

    half2 ds4[4];

    ...
};
```

Для Q4_0 quantizer пишет:

```cpp
ds4[i] = half2 {
    activation_scale,
    activation_sum
};
```

То есть необходимые данные **уже вычисляются upstream-кодом**.

Не добавлять новый quantization pass.

Нужно только перестать интерпретировать header как `float d4[4]` для Q4_0.

Добавить аналог `mxxm-t`:

```cpp
struct block_q8_1_mmq_ds_h {
    half2  ds4[4];
    int8_t qs[QK8_1_MMQ];
};

static_assert(
    sizeof(block_q8_1_mmq_ds_h)
        == sizeof(block_q8_1_mmq),
    "Unexpected block_q8_1_mmq_ds_h size"
);

static_assert(
    offsetof(block_q8_1_mmq_ds_h, qs)
        == offsetof(block_q8_1_mmq, qs),
    "block_q8_1_mmq_ds_h qs offset mismatch"
);
```

И helper:

```cpp
__device__ __forceinline__
rp_x_sub rp_x_sub_from_mmq_group_ds(
        const block_q8_1_mmq_h * __restrict__ group,
        const uint32_t col,
        const uint32_t lk,
        float & s) {

    const block_q8_1_mmq_ds_h & m =
        *reinterpret_cast<
            const block_q8_1_mmq_ds_h *
        >(group + col);

    const uint4 * mq =
        reinterpret_cast<const uint4 *>(
            m.qs + lk * QK8_1
        );

    rp_x_sub out;

    out.q0 = mq[0];
    out.q1 = mq[1];

    const float2 ds =
        __half22float2(m.ds4[lk]);

    out.d = ds.x;
    s     = ds.y;

    return out;
}
```

---

# 11. Single-token MMV correction

Текущий generic code примерно:

```cpp
int idot =
    mmvq_dp4a_u4(
        lo,
        x32[0],
        x32[1],
        x32[2],
        x32[3]
    );

idot +=
    mmvq_dp4a_u4(
        hi,
        x32[4],
        x32[5],
        x32[6],
        x32[7]
    );

acc +=
    rp_traits<WT>::scale(ds)
    * dx
    * (float) idot;
```

Для Q4_0 нужен generic correction path.

После переноса `affine` mechanism:

```cpp
if constexpr (rp_traits<WT>::affine) {
    const float sx =
        __high2float(xb->ds);

    const float2 dd =
        rp_traits<WT>::scale2(ds);

    int idot =
        mmvq_dp4a_u4(
            lo,
            x32[0],
            x32[1],
            x32[2],
            x32[3]
        );

    idot +=
        mmvq_dp4a_u4(
            hi,
            x32[4],
            x32[5],
            x32[6],
            x32[7]
        );

    acc +=
        dd.x * dx * (float) idot
        - dd.y * sx;
}
```

Для Q4_0:

```text
dd.x = d4
dd.y = 8*d4
dx   = d8
sx   = s8
```

получаем:

```text
d4*d8*idot - 8*d4*s8
```

То есть stock formula.

Gate lane в fused FFN должен делать такую же correction независимо.

---

# 12. Narrow 2–8 token path

Это особенно важно для Qwen MTP.

В `mxxm-t` уже есть правильная generic реализация.

В:

```text
mul_mat_vec_repacked_nc_impl()
```

используется:

```cpp
const float dx =
    __low2float(xb->ds);

const float sx =
    __high2float(xb->ds);
```

Для каждого weight row:

```cpp
if constexpr (rp_traits<WT>::affine) {
    acc[r][c] +=
        dw2[r].x * dx * (float)(ilo + ihi)
        - dw2[r].y * sx;
}
```

Для gate:

```cpp
if constexpr (rp_traits<WT>::affine) {
    accg[r][c] +=
        dg2[r].x * dx * (float)(glo_d + ghi_d)
        - dg2[r].y * sx;
}
```

Для Q4_0:

```text
dw2.x = d
dw2.y = 8*d
```

Этот narrow path может оказаться одним из главных выигрышей для Qwen3.8 MTP.

В текущем canonical gfx906 `MUL_MAT_ID` у Q4_0 существует интересная граница примерно около widths 5/6: Q4_0 GCN MMVQ threshold не совпадает с более широкими tiled paths.

Repacked path может позволить эффективно держать mat-vec-подобный execution через:

```text
2
3
4
5
6
7
8
```

Но `8` нельзя считать автоматически оптимальным.

Нужно benchmark sweep:

```text
1, 2, 3, 4, 5, 6, 8, 12
```

и отдельно подбирать crossover для:

```text
dense MUL_MAT
MoE MUL_MAT_ID
```

---

# 13. Tiled GEMM / prefill correction

Для Q4_0 это важнее всего для PP.

В `mmq_gemm_repacked_impl()` нужно создать activation-sum LDS storage только для типов с correction:

```cpp
__shared__ float sXs[
    rp_traits<WT>::affine ? BN : 1
][MMQ_RP_Q8_BK + 1];
```

При global -> register загрузке activation:

```cpp
if constexpr (rp_traits<WT>::affine) {
    px[i] =
        rp_x_sub_from_mmq_group_ds(
            x_grp,
            xcol,
            lk,
            px_s[i]
        );
} else {
    px[i] =
        rp_x_sub_from_mmq_group(
            x_grp,
            xcol,
            lk
        );
}
```

При register -> LDS:

```cpp
sXd[sXr][lk] = px[i].d;

if constexpr (rp_traits<WT>::affine) {
    sXs[sXr][lk] = px_s[i];
}
```

При consume:

```cpp
float dx[TN_];
float sx[TN_];

...

dx[n] = sXd[xcol][kk];

if constexpr (rp_traits<WT>::affine) {
    sx[n] = sXs[xcol][kk];
}
```

А accumulation:

```cpp
int idot = 0;

idot = ggml_cuda_dp4a(
    (int) wlo.x,
    xq32[n][0],
    idot
);

idot = ggml_cuda_dp4a(
    (int) whi.x,
    xq32[n][4],
    idot
);

idot = ggml_cuda_dp4a(
    (int) wlo.y,
    xq32[n][1],
    idot
);

idot = ggml_cuda_dp4a(
    (int) whi.y,
    xq32[n][5],
    idot
);

idot = ggml_cuda_dp4a(
    (int) wlo.z,
    xq32[n][2],
    idot
);

idot = ggml_cuda_dp4a(
    (int) whi.z,
    xq32[n][6],
    idot
);

idot = ggml_cuda_dp4a(
    (int) wlo.w,
    xq32[n][3],
    idot
);

idot = ggml_cuda_dp4a(
    (int) whi.w,
    xq32[n][7],
    idot
);

if constexpr (rp_traits<WT>::affine) {
    acc[r][n] +=
        dlo * dx[n] * (float) idot
        - dhi * sx[n];
} else {
    acc[r][n] +=
        d * dx[n] * (float) idot;
}
```

Для Q4_0:

```text
dlo = d4
dhi = 8*d4
```

---

# 14. Raw nibble staging

В текущем `0FL01` код для `raw_lds` местами предполагает, что raw type == MXFP4.

Например встречается hardcoded:

```cpp
rp_mxfp4_expand(...)
```

Это необходимо исправить **до** включения Q4_0.

По образцу `mxxm-t`:

```cpp
if constexpr (RAW_REG) {
    uint4 lo;
    uint4 hi;

    rp_traits<WT>::expand_raw(
        pw_lo[i],
        lo,
        hi
    );

    sW_lo[lr][lk] = lo;
    sW_hi[lr][lk] = hi;
} else {
    ...
}
```

То есть kernel не должен знать:

```text
MXFP4
Q4_0
IQ4...
```

Он знает только trait.

---

# 15. Host repack Q4_0

Добавить в `repack-common.cu`:

```cpp
void repack_q4_0_host(
        const block_q4_0 * blocks,
        uint8_t * dst,
        const int64_t ne0,
        const int64_t ne1) {

    GGML_ASSERT(ne0 % 32 == 0);

    const int64_t n_blocks =
        ne0 / 32;

    const int64_t qs_str =
        repack_qs_row_stride(
            GGML_TYPE_Q4_0,
            ne0
        );

    const size_t qs_len =
        (size_t) ne1 * qs_str;

    memset(
        dst,
        0,
        qs_len
            + (size_t) ne1
            * n_blocks
            * 2
    );

    for (int64_t row = 0;
         row < ne1;
         ++row) {

        for (int64_t blk = 0;
             blk < n_blocks;
             ++blk) {

            const block_q4_0 * b =
                &blocks[
                    row * n_blocks
                    + blk
                ];

            memcpy(
                dst
                    + (size_t) row * qs_str
                    + (size_t) blk * 16,
                b->qs,
                16
            );

            memcpy(
                dst
                    + qs_len
                    + (size_t)(
                        row * n_blocks
                        + blk
                    ) * 2,
                &b->d,
                2
            );
        }
    }
}
```

И:

```cpp
void repack_host(...) {
    switch (type) {
        ...

        case GGML_TYPE_Q4_0:
            repack_q4_0_host(
                (const block_q4_0 *) blocks,
                dst,
                ne0,
                ne1
            );
            break;

        ...
    }
}
```

Это lossless.

Ни один nibble не изменяется.

FP16 scale bits тоже копируются verbatim.

---

# 16. Device-side upload repack

В `buffer.cu` лучше делать repack непосредственно GPU-side, как уже сделано для Q8_0/MXFP4 async loader.

Canonical Q4_0 block:

```text
byte 0..1  = FP16 d
byte 2..17 = packed qs
```

Kernel:

```cpp
static __global__ void repack_q4_0_kernel(
        const uint8_t * __restrict__ src,
        uint8_t * __restrict__ dst,
        const int64_t ne1,
        const int64_t n_blocks,
        const int64_t qs_str,
        const int64_t qs_len,
        const int64_t src_stride,
        const int64_t dst_stride,
        const int64_t total) {

    for (int64_t i =
             (int64_t) blockIdx.x
             * blockDim.x
             + threadIdx.x;
         i < total;
         i += (int64_t) gridDim.x
              * blockDim.x) {

        const int64_t blk =
            i % n_blocks;

        const int64_t row =
            (i / n_blocks) % ne1;

        const int64_t e =
            i / (n_blocks * ne1);

        uint8_t * d_qs =
            dst
            + e * dst_stride
            + row * qs_str
            + blk * 16;

        uint8_t * d_d =
            dst
            + e * dst_stride
            + qs_len
            + (row * n_blocks + blk) * 2;

        const uint8_t * sb =
            src
            + e * src_stride
            + (row * n_blocks + blk) * 18;

#pragma unroll
        for (int k = 0; k < 16; ++k) {
            d_qs[k] = sb[2 + k];
        }

        d_d[0] = sb[0];
        d_d[1] = sb[1];
    }
}
```

В async upload switch:

```cpp
case GGML_TYPE_Q4_0:
    repack_q4_0_kernel<<<grid, block, 0, stream>>>(
        st.scratch,
        (uint8_t *) tensor->data,
        ne1,
        n_blocks,
        qs_str,
        ne1 * qs_str,
        (int64_t) src_str,
        (int64_t) dst_str,
        n_out
    );
    break;
```

Можно позже объединить Q4_0/IQ4_NL device repacker в один generic nibble+f16 kernel.

Сейчас лучше минимальный diff.

---

# 17. tensor_supported()

Добавить Q4_0, но **сначала opt-in**.

Например:

```cpp
static bool repack_q4_0_enabled() {
    static const bool enabled = [] {
        const char * v =
            getenv(
                "GGML_CUDA_REPACK_Q4_0"
            );

        if (v == nullptr) {
            return false;
        }

        return strcmp(v, "0") != 0;
    }();

    return enabled;
}
```

И:

```cpp
bool ggml_cuda_repack_tensor_supported(
        const ggml_tensor * t) {

    if (t->view_src != nullptr) {
        return false;
    }

    if ((ggml_n_dims(t) != 2 &&
         ggml_n_dims(t) != 3) ||
        !ggml_is_contiguous(t)) {
        return false;
    }

    switch (t->type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
            return
                t->ne[0] % 32 == 0;

        case GGML_TYPE_Q4_0:
            return
                repack_q4_0_enabled()
                &&
                t->ne[0] % 32 == 0;

        default:
            return false;
    }
}
```

Причина opt-in:

если один dispatch case забыт, после загрузки layout уже non-canonical и ошибка будет тяжёлой для диагностики.

После полного qualification можно сделать Q4_0 default-on на gfx906 и добавить opt-out.

`--no-repack` должен по-прежнему глобально отключать всё.

---

# 18. mul-mat.cu

Найти **все** switch'и:

```cpp
switch (src0->type)
```

где сейчас есть:

```text
Q8_0
MXFP4
```

и провести Q4_0 через все соответствующие execution paths.

Это минимум:

```text
single token
dense narrow 2..8
32-wide MMQ
64-wide MMQ
fused narrow FFN
bias-fused MMV
```

Пример single token:

```cpp
case GGML_TYPE_Q4_0: {
    const dim3 grid(
        (ne01 + 15) / 16,
        1,
        1
    );

    mul_mat_vec_rp<
        GGML_TYPE_Q4_0,
        16,
        16,
        false
    ><<<grid, 1024, 0, stream>>>(
        w,
        xq,
        dst_d,
        (uint32_t) ne00,
        (uint32_t) ne01,
        nullptr,
        1,
        0,
        0,
        0
    );
} break;
```

Это стартовая geometry, не финальная tuning recommendation.

Для Q4_0 обязательно потом benchmark:

```text
LANES 16
LANES 32
LANES 64
```

на реальных shapes.

---

# 19. mul-mat-id.cu

Аналогично провести Q4_0 через:

```text
single-token MoE
2..8 token narrow MoE
32-wide tiled MoE
64-wide tiled MoE
fused up/gate MoE
```

Особенно важно не пропустить narrow:

```cpp
mul_mat_vec_repacked_id1<
    ...,
    GGML_TYPE_Q4_0
>
```

Это потенциально очень важно именно для Flash-Next + MTP.

---

# 20. Activation quantization

Не делать отдельную Q8 activation quantization реализацию.

Использовать существующее:

```cpp
quantize_row_q8_1_cuda()
```

для MMV/narrow paths.

Для tiled MMQ:

```cpp
quantize_mmq_q8_1_cuda(
    ...,
    src0->type,
    ...
);
```

Ключевое:

```text
src0->type == GGML_TYPE_Q4_0
```

заставит существующий:

```cpp
mmq_get_q8_1_ds_layout()
```

выбрать:

```text
MMQ_Q8_1_DS_LAYOUT_DS4
```

То есть activation sums уже будут доступны.

Не заменить случайно `src0->type` на Q8_0.

---

# 21. Fused FFN

После того как generic narrow kernel корректно поддерживает `affine`, разрешить Q4_0 в:

```cpp
ggml_cuda_repack_mmv_fusion_supported()
```

Например:

```cpp
return (
    t->type == GGML_TYPE_Q8_0 ||
    t->type == GGML_TYPE_MXFP4 ||
    t->type == GGML_TYPE_Q4_0
) &&
ggml_cuda_repack_mul_mat_should_fire(src0);
```

Но только после проверки fused gate/up correctness.

И up, и gate должны быть repacked.

Никогда не передавать canonical gate pointer в kernel, который считает layout planar.

---

# 22. Views / MoE slices

Не забыть:

```cpp
repack_view_get_cached()
```

Он вычисляет отдельно:

```text
QS-plane range
scale-plane range
```

Для Q4_0 должно автоматически стать правильно, если корректны:

```cpp
repack_qs_row_stride()
repack_scale_row_bytes()
repack_gcn_nbytes()
```

Для Q4_0:

```text
QS row bytes = ne0 / 2 (+ possible padding)
scale bytes  = ne0 / 32 * 2
```

Обязательно проверить view/expert slice path.

Это очень опасное место: wrong scale-plane offset может давать внешне нормальные, но математически неправильные logits.

---

# 23. ggml-cuda.cu

В идеале direct type-specific изменений здесь почти не должно понадобиться.

Текущая архитектура уже dispatch'ит:

```cpp
if (ggml_cuda_repack_mul_mat_should_fire(src0)) {
    ggml_cuda_mul_mat_repacked(...);
    return;
}
```

и то же для:

```text
MUL_MAT_ID
fusion
```

Проверить и сохранить важный invariant:

> repacked tensor может быть использован только как src0 у поддерживаемого MUL_MAT/MUL_MAT_ID.

Нельзя позволить:

```text
GET_ROWS
COPY
другому canonical-layout consumer
```

читать planar Q4_0.

Это особенно важно, если Q4_0 GGUF содержит embeddings или другой tensor с несколькими типами потребителей.

Существующий `device_supports_op` gate уже защищает repack Q8/MXFP4; не ослаблять его.

---

# 24. Multi-GPU / meta backend

Проект использует custom meta/tensor-parallel backend.

Нужно проверить:

```text
ggml/src/ggml-backend-meta.cpp
```

или актуальный аналог.

Repack buffer type уже проходит через meta wrapper для Q8_0/MXFP4.

Q4_0 должен пользоваться тем же механизмом.

Не должно появиться ситуации:

```text
GPU0 slice = planar
GPU1 slice = canonical
```

или:

```text
meta tensor считает bytes canonical,
lane tensor считает bytes planar
```

Особенно проверить:

```text
get_alloc_size
set_tensor_async
view offsets
TP lane slices
expert_stride
```

Для двух 16-GB карт это обязательный qualification gate.

---

# 25. Не делать сразу native INT4 dot8

gfx906 имеет:

```text
v_dot8_u32_u4
v_dot8_i32_i4
```

Но это отдельный второй эксперимент.

Сначала Q4_0 planar repack должен использовать уже проверенную архитектуру:

```text
packed Q4 storage
      ↓
register unpack 0..15
      ↓
Q8_1 activation
      ↓
v_dot4_i32_i8 / dp4a
      ↓
-8 * activation_sum correction
```

Почему:

это изолирует эффект **memory layout** от эффекта изменения arithmetic kernel.

После того как planar Q4_0 квалифицирован, можно независимо A/B native INT4 path.

---

# 26. Почему planar layout вообще может помочь

Canonical Q4_0 каждый block хранит:

```text
[d][16 packed bytes]
[d][16 packed bytes]
[d][16 packed bytes]
...
```

То есть hot weight stream постоянно чередует:

```text
2-byte scale
16-byte payload
```

Для широкого tiled MMQ это не очень удобный memory stream.

Planar:

```text
[q q q q q q q q q q q ...]
[d d d d d d d ...]
```

позволяет:

```text
uint4 aligned nibble loads
independent scale loads
better coalescing
less ugly per-block scale gather
software pipelining
better reuse in LDS
```

На gfx906 нет MFMA, поэтому качественная организация HBM/LDS/register pipeline очень важна.

Но не считать заранее, что decode обязательно станет быстрее.

Самый вероятный большой выигрыш:

```text
prefill
multi-token verify
MoE grouped work
```

Обычный TG=1 может дать:

```text
positive
flat
или небольшой regression
```

до отдельного tuning.

---

# 27. Geometry tuning после correctness

После корректной реализации сделать micro sweep.

Для single-token Q4_0 интересен donor:

```text
iacopPBK/llama.cpp-gfx906
gfx906/matmul/mmvq-q4_0.cuh
```

Там используется концептуально:

```text
32 lanes per row
2 rows per 64-thread block
```

Это не значит, что такую geometry надо просто скопировать.

В repacked layout scale access и row stride другие.

Но обязательно сравнить варианты:

```text
16 lanes / row
32 lanes / row
64 lanes / row
```

и:

```text
1
2
4
8
```

rows per local scheduling group, если register pressure позволяет.

Для exact Flash-Next expert shapes tuning может отличаться от Qwen3.8-27B.

Не оптимизировать только synthetic square matrix.

---

# 28. Критические correctness tests

Нужен отдельный test mode, прежде чем full model benchmark.

Сделать CPU-side host-layout roundtrip/reference test.

Для random Q4_0 blocks:

```text
canonical d bits == planar d bits
canonical qs bytes == planar qs bytes
```

после logical addressing.

Проверить nibble ordering:

```text
q0..q15 -> lo
q16..q31 -> hi
```

Отдельно заполнить один block кодами:

```text
0,1,2,...,15,0,1,2,...,15
```

и убедиться, что unpack exact.

Потом GPU matmul parity.

Сравнивать canonical Q4_0 vs repacked Q4_0 на одних и тех же F32 activations.

Ширины:

```text
1
2
3
4
5
6
8
12
32
128
512
```

Обязательно:

```text
MUL_MAT
MUL_MAT_ID
```

и:

```text
fused=false
fused=true
```

где применимо.

Проверить несколько shapes из **реального GGUF inventory**, а не только произвольные matrices.

---

# 29. Не требовать blind bit-exactness от всех paths

Weights должны быть lossless:

```text
100% identical quantized values
100% identical FP16 scale bits
```

Но GPU output может чуть различаться из-за:

```text
different accumulation order
different float association
different wave reduction order
```

Поэтому qualification:

```text
max abs error
max relative error
argmax agreement
perplexity
greedy generation
routing IDs
MTP acceptance
```

Для temp=0 желательно проверить долгие идентичные token streams.

Но не отклонять автоматически хороший kernel только потому, что FP reassociation изменила один ULP, если PPL и behavioral checks нормальны.

---

# 30. Особое внимание MTP

Это один из главных потенциальных wins.

Проверять не только:

```text
draft acceptance %
```

а end-to-end:

```text
committed tokens / second
```

Нужны фиксированные prompts как минимум двух классов:

```text
code
prose
```

и одинаковый:

```text
temperature=0
seed/config
context
draft depth
```

Собрать статистику фактических verify widths:

```text
2
3
4
5
6
...
```

Если 80% времени реально приходится на width 3–4, бессмысленно тратить неделю на width 8.

Особенно внимательно измерить границы:

```text
4 -> 5
5 -> 6
```

потому что canonical gfx906 Q4_0 dispatch около этих размеров меняет характер kernel selection.

---

# 31. Полный benchmark protocol

Делать A/B на **одном binary**, если возможно, через:

```text
GGML_CUDA_REPACK_Q4_0=0
GGML_CUDA_REPACK_Q4_0=1
```

Это лучше двух разных commits/binaries.

Сохранять одинаковыми:

```text
model
prompt/token IDs
context occupancy
KV type
FA
GPU clocks
power limit
GPU temperatures
tensor split
MTP config
batch
ubatch
```

Использовать interleaved:

```text
A / B / B / A
```

а не:

```text
AAAA then BBBB
```

На Vega20 thermal/power drift вполне способен создать ложные несколько процентов.

Для текущих 2×16 GiB обязательно проверить:

```text
VRAM per card
peak allocation
largest free block / OOM margin
```

---

# 32. Минимальная benchmark matrix

После micro tests:

```text
PP512
PP4096
TG128
TG512
```

Далее реальные occupied contexts:

```text
~16K
~64K
```

Если используемый workload туда доходит.

На твоём стандартном:

```text
-sm tensor
-tps 2
```

и отдельно, если реально используешь:

```text
-sm layer
```

MTP прогонять отдельно.

Не смешивать PP improvement с TG improvement.

---

# 33. Логировать выбранный path

Добавить временную diagnostics переменную, например:

```text
GGML_CUDA_REPACK_Q4_0_STATS=1
```

Она должна показывать хотя бы суммарно:

```text
Q4_0 MMV width=1 calls
Q4_0 narrow width=2 calls
...
width=8
MMQ32 calls
MMQ64 calls
MUL_MAT_ID calls
fused calls
```

Не печатать на каждый kernel launch.

Собирать counters и периодически/при shutdown печатать summary.

Benchmark с diagnostics выключать.

Это позволит понять, что тестируемый kernel вообще используется.

---

# 34. Важный VRAM invariant

Не хранить одновременно:

```text
canonical Q4_0 GPU copy
+
planar Q4_0 GPU copy
```

Это убивает смысл на 2×16 GiB.

CPU/DIO canonical source может существовать только в loader/staging механизме, как уже делает текущий repack.

На GPU должен быть только planar representation.

Поэтому runtime toggle должен действовать **до placement/loading**.

Нельзя переключать canonical/repacked kernel после загрузки без соответствующего layout.

---

# 35. Что считать первой успешной версией

Первая версия считается удачной, только если одновременно выполнено следующее:

1. Q4_0 tensors load через repack buft только при opt-in; `--no-repack` и выключенный Q4 env возвращают старый canonical path.
2. Packed nibbles и FP16 scales копируются losslessly; никаких Q4→Q8 весов в VRAM.
3. Single-token `MUL_MAT` математически учитывает `q-8`.
4. Single-token `MUL_MAT_ID` учитывает `q-8`.
5. Narrow dense 2–8 учитывает activation sum.
6. Narrow MoE 2–8 учитывает activation sum.
7. Tiled MMQ использует DS4 activation metadata для Q4_0 и корректно применяет sum correction.
8. Fused up/gate либо корректно поддерживает Q4_0, либо остаётся явно выключен для него; не должно быть half-working fusion.
9. Views/expert slices используют правильный scale-plane offset.
10. TP2 на двух gfx906 проходит correctness и не имеет canonical/repacked layout mismatch.
11. Full Qwen3.8-Flash-Next работает на фиксированных prompts без NaN/corruption.
12. Есть A/B PP/TG/MTP numbers.
13. Если prefill ускорился, а TG упал, не объявлять задачу законченной: сначала tune Q4 planar MMV geometry.
14. Любой оптимизационный commit должен иметь env/revert knob до qualification.

---

# 36. Конкретный suggested implementation order

Делать в таком порядке:

```text
A. Layout only
   repack_qs_row_stride(Q4_0)
   repack_gcn_nbytes(Q4_0)
   host repack
   device upload repack
   unit tests

B. Trait infrastructure
   slot_t
   affine
   raw_lds
   trait expand_raw
   DS4 view/helper

C. Q4_0 single-token dense
   correctness first

D. Q4_0 single-token MoE
   correctness

E. narrow 2..8 dense/MoE
   affine correction

F. tiled MMQ
   DS4 activation sum
   sXs LDS plane
   affine accumulation

G. fusion
   up/gate
   bias if appropriate

H. views + TP2 qualification

I. benchmark/tune geometry
```

Не начинать с fusion.

Не начинать с native INT4 dot8.

Не начинать с переписывания scheduler.

---

# 37. Формула, которую надо держать как correctness oracle

Для каждого 32-value Q4_0 block:

```cpp
float reference_q4_0_q8_1(
        const block_q4_0 & w,
        const block_q8_1 & x) {

    int idot = 0;

    for (int i = 0; i < 32; ++i) {
        const int q4 =
            i < 16
                ? ((w.qs[i]     ) & 0x0f)
                : ((w.qs[i - 16] >> 4) & 0x0f);

        idot +=
            q4 * (int) x.qs[i];
    }

    const float d4 =
        GGML_FP16_TO_FP32(w.d);

    const float2 ds8 =
        /* convert x.ds */;

    return
        d4 *
        (
            (float) idot * ds8.x
            -
            8.0f * ds8.y
        );
}
```

Любой planar kernel должен быть эквивалентен этому с учётом floating-point association.

---

# 38. Почему я рекомендую trait/affine путь, а не Q4-specific kernel forest

В родственном `mxxm-t/mx-llama.cpp` уже доказано, что существующий repack backend можно превратить в type-parametric backend.

Он использует одни и те же:

```text
MMV
narrow MMV
MMQ32
MMQ64
MoE
fusion
```

для нескольких layouts, а различия сосредоточены в:

```text
rp_traits<T>
```

Q4_0 идеально подходит под эту архитектуру.

Его уникальность:

```text
packed nibble layout
FP16 d
zero-code offset 8
```

Все три свойства легко выразить trait'ом.

Если вместо этого написать:

```text
q4-repack-mmv.cu
q4-repack-mmq.cu
q4-repack-moe.cu
...
```

получится второй backend, который потом придётся отдельно поддерживать при каждом scheduler/MTP/TP изменении.

Не надо.

---

# 39. Где ожидается реальный выигрыш

Гипотеза, а не заранее гарантированный результат:

Prefill — наиболее вероятный выигрыш.

Причина:

```text
canonical Q4:
[d][packed][d][packed][d][packed]

planar:
[packed packed packed ...]
[d d d d ...]
```

Это лучше подходит под tiled global -> register -> LDS pipeline.

MTP verify — второй главный кандидат, особенно MoE narrow paths.

TG=1 может потребовать отдельного tuning.

Если generic planar MMV оказывается хуже canonical Q4_0 MMVQ, не откатывать сразу весь planar design.

Сначала профилировать:

```text
HBM BW
VGPR
occupancy
waves/CU
lane width
number of K-loop iterations
scale access
reduction cost
```

и сделать tuned planar Q4 MMV.

---

# 40. Возможный второй этап после planar Q4_0

Только после qualification planar variant исследовать native gfx906 INT4 instruction:

```text
v_dot8_u32_u4
```

Не переходя обязательно на lossy W4A4.

INT8 activation code `x` можно точно представить:

```text
u = x + 128
lo = u & 15
hi = u >> 4

x = lo + 16*hi - 128
```

и получить exact integer term через два u4 dot products + correction.

Но это отдельная ветка.

Не смешивать её с planar-repack PR/commit.

---

# Итоговое требование к реализации

Нужна небольшая, хорошо изолированная серия commits, а не один огромный patch.

Первый production candidate должен работать так:

```text
GGUF canonical Q4_0
        |
        | loader
        v
gfx906 repack buft
        |
        +--> packed nibble plane
        |
        +--> contiguous FP16 d plane
        |
        v
rp_traits<GGML_TYPE_Q4_0>
        |
        +--> batch 1 MMV
        +--> narrow 2..8
        +--> MUL_MAT_ID
        +--> MMQ32/MMQ64
        +--> fused FFN after qualification
```

Arithmetic:

```text
Q4 payload stays q = 0..15

dot =
    d4 * d8 * dot(q, q8)
    - 8 * d4 * activation_sum
```

Do not pre-subtract 8 into an int8 weight plane in VRAM.

That would expand 4-bit weights to 8-bit and defeat the layout goal.

Use existing Q8_1/DS4 activation sums.

The first thing after implementation is correctness/parity; the second is PP/TG/MTP A/B; only the third is kernel geometry tuning.

**От себя добавлю один приоритет:** я бы попросил агента сначала довести до конца **A–F без fusion**, получить числа, и только потом трогать fused up/gate. Самая интересная зона для твоего Flash-Next — скорее всего сочетание **planar Q4_0 + `MUL_MAT_ID` narrow 2–8 + DS4 MMQ**, особенно вокруг verify widths **4/5/6**.
