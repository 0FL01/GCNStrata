# Qwen4 gfx906 Prefill Frontier — public journal

Status: final combined prefill milestone; source integration complete. The
published source combines HC SMALL+HPA, asynchronous MTP prefill scheduling and
cooperative QSA selection. These controls remain opt-in with generic defaults off.

The final scope covers combined qualification under the existing release
contract and stabilization of the best qualified configuration, or retention of
the qualified baseline. The former throughput targets are not completion criteria.
Further kernel and scheduling research is deferred. Installation, live identity
and production closure are tracked separately in the private owner journal.

The HC qualified-production checkpoint below remains the latest installation
evidence published here; source integration does not update that evidence. The
original request and earlier checkpoint queues are historical and do not extend
the final milestone. Their published measurements and receipts are retained.

## Original request (verbatim; scope superseded by the final milestone)

# Goal: Qwen4 gfx906 Prefill Frontier. Agressive Optimization, be brutal

## Цель

Максимально поднять реальный single-stream prefill в GCNStrata на Qwen4-35B-A3B UD-Q4_K_M, 4×gfx906 16 GiB.

Мягкий ориентир: sustained 4000 PP на 32–64K cold context, далее исследовать 5000+ PP. Это направление исследования, не критерий остановки и не требование получить цифру любой ценой.

Decode не является целью этой итерации, но не допускай его существенной регрессии.

## Контекст

Изучи последние коммиты, актуальный runtime, AGENTS.md, goal map, hypothesis ledger и предыдущие R&D receipts.

На момент постановки цели main — `2a8a0972c1e86223309b088d11ec6aef7b48ec1f`.

Текущий QSA prototype: 2000,5 PP на 32K и 2293,5 PP на 64K. Оптимизация opt-in, production qualification открыта. Установи актуальный baseline самостоятельно.

Геометрия Qwen4: 40 trunk layers, hidden 2048, 256 experts top-8, FF512, HC4 rank256, 30 GDN / 10 QSA, GQA8.

Реальные routed quant pairs:
- 24 слоя Q4_K/Q5_K.
- 8 слоёв IQ4_XS/Q5_K.
- 8 слоёв Q5_K/Q6_K.

Все 10240 экспертов резидентны. INT8 KV, 350K context capacity. Между GPU PCIe.

## Начальный вектор P1: Native GCN GEMM

Исследуй специализированные kernels под реальные Qwen4 shapes:

- Native SDOT4, K-quant tile-8, resident grouped MoE.
- FP16 GEMM, rocBLAS/Tensile, собственные GCN kernels.
- HC down+inject, fusion, устранение лишних materialization/conversion.
- LDS, VGPR pressure, occupancy, spills, memory traffic, wave64.

Это мягкий вектор, а не предписанная реализация.

Учитывай, что webzone использует другой bulk MoE backend (`STRATA_PREFILL_MMQ=OFF`). Перенос переключателей сам по себе не доказывает dispatch или performance gain. Глобальный `STRATA_HIP_PROMPT_F16=1` у донора приводил к нарушению качества Qwen4.

Если Native GCN GEMM не даёт достаточного E2E профита, выясняй причины и свободно переходи к другим векторам: GDN, QSA, scheduling, owner balance, pipeline bubbles, phase-adaptive execution или собственным находкам. PP4/PP2 и способы распределения вычислений выбирай по измерениям.

## RECON и планирование

Приступай к реальному профилированию.

Во время планирования пиши временные benchmarks, probes и прототипы, чтобы на уровне отдельных kernels и их зависимостей обнаружить, где теряется производительность.

Изучение кода и доноров — только часть RECON. Основной профит должен идти из собственных измерений на текущей реализации, фактических весах, shapes и routing distribution.

Исследуй критический путь PP, достижимый roofline, compute/memory efficiency, GPU idle, межстадийные ожидания и причины недозагрузки железа. Не принимай сумму перекрывающихся GPU intervals за wall time.

Итеративно углубляй исследование: измерение → гипотеза → эксперимент → рефлексия → уточнение гипотезы.

По результатам сформируй план и переходи к реализации без ожидания отдельного подтверждения.

## Исполнение

Работай автономно длинными циклами:

Профилирование → гипотеза → временный прототип/benchmark → измерение → анализ → реализация → E2E qualification.

План — GPS, а не рельсы. План мнём как глину. Свободно меняй приоритеты, если новые доказательства показывают более перспективный путь.

Не зацикливайся на одном направлении. При неудаче выясняй механизм, из-за которого ожидания не подтвердились, и исследуй следующий вектор.

Детерминированно подтверждённые E2E улучшения интегрируй в main, commit/push, квалифицируй production binary по действующему operational contract. Закрепляй результат как новый baseline для следующих итераций.

После существенных улучшений перепрофилируй бинарник: bottleneck может переместиться.

## Критерии результата

- Воспроизводимый прирост реального cold PP и append prefill на одинаковых входных token IDs; clean E2E измерения без profiler overhead.
- Проверка коротких, средних и длинных контекстов, включая реальные AgentOps workloads.
- Сохранение модели, квантования, полной expert residency, 350K context capacity и численных/runtime-инвариантов. Qualification согласно AGENTS.md.
- Каждый принятый результат подтверждён измерениями, привязанными к source commit, ELF и resolved configuration.

## Источники

GCNStrata:
- https://github.com/0FL01/GCNStrata/tree/main
- https://github.com/0FL01/GCNStrata/blob/main/docs/goals/2026-12-08-qwen4-35b-a3b-gfx906.md
- https://github.com/0FL01/GCNStrata/tree/main/bench/results/2026-12-08-qwen4-pp-pattn-gfx906
- https://github.com/0FL01/GCNStrata/blob/main/docs/goals/ledger.md

Основной донор:
- https://github.com/webzone/strata-gfx906/blob/57471502fcea7db6c958c67e86915ee92ab50b7d/docs/GFX906.md
- https://github.com/webzone/strata-gfx906/tree/57471502fcea7db6c958c67e86915ee92ab50b7d/engine

Дополнительные доноры:
- https://github.com/Niko1221/Strata
- https://github.com/ggml-org/llama.cpp

Самостоятельно ищи новые доноры, включая специализированные GCN GEMM, quantized MoE и gfx906 kernels. Используй nc-lab для RECON с открытым egress, amude для аппаратных измерений. После RECON очищай созданные временные артефакты, сохраняя значимые доказательства.

## Goal journal

Сделай копию этого промпта и начального плана в отдельную цель в `docs/goals/`.

Документ цели — глина. Мни её по ходу исследований. Записывай гипотезы, измерения, удачи, неудачи, причины решений и актуальный baseline.

Продолжай исследование и реализацию, пока остаются перспективные проверяемые гипотезы.

В финале покажи накопительный PP gain, результаты каждого принятого изменения, отвергнутые подходы, оставшиеся bottlenecks, commit identities и квалифицированную сборку бинарника.


---

## Initial plan and decision rules (public copy)

1. Establish source/ELF/model identity and the actual logical execution policy.
2. Freeze inputs; measure cold short/medium/32K/64K and append requests without
   performance observers. Keep request elapsed time separate from GPU intervals.
3. Profile the critical path and probe actual shapes, quantization and routing.
4. Evaluate exact native MMQ/GDN/HC and scheduling hypotheses with component
   oracles, then matched clean E2E and lifecycle qualification.
5. Accept only reproducible model-preserving E2E gains. Record failures, publish
   appropriate compact evidence and re-profile after an improvement.
6. Preserve model/quantization/residency/context and decode policy. Qualified
   production releases become the baseline for subsequent research; lifecycle
   and recovery guards remain mandatory.

## Public research progression

The initial QSA prototype numbers were not treated as a clean production
baseline. Matched clean controls established the reference used for later
screens. Code inspection and donor comparisons were followed by actual-weight,
activation and shape probes; a backend switch alone was not dispatch evidence.

Native resident MMQ and measured full-group scheduling, exact GDN head
recurrence and exact HC down/injection survived component and E2E checks.
Global fixed tile selection, compact launch grids and several direct/fused HC
variants did not justify inclusion. Donor SDOT4/I8 or global prompt-FP16 paths
cannot be substituted without their own representation and numerical proof.
The model, routed quant pairs, all-expert residency and INT8 KV remain unchanged.

Prefill-only MTP grouping8 was separated from decode spec4/max_t4. The prototype
keeps the original skip frontier and written KV cells. It passed the separate
legacy raw-MTP observer comparison on 36 comparable cases. One partial-prefill
STOP has no state frame; its reset/continuation followups remain covered.

Qualification exposed two observer defects: stdout DONE and the ordered stderr
summary can arrive in either transport order, and a legacy 48-layer diagnostic
admission skipped the 40-layer trunk. The fixes require both completion
boundaries and admit the exact target geometry while retaining every readback
comparison. No numerical gate was relaxed.

## Native R1 checkpoint

Canonical runtime source: `20f1deab2a8a4a180417363cc766913a901f1d10`. Qualified native ELF SHA256:
`5884471adc7c97cd26f26bbf8cde046ffcb5ad921cd4d569b21f1783d81523ce`.

The matched native A/B/B/A suite passes 96 requests. At 32K, PP changes from
1953.83 to 2326.91 (+19.10%);
at 64K, 2214.78 to 2628.44 (+18.68%).
Each cold case produces 512 exactly matched output tokens. The separate long
suite passes through 349000 input tokens: 2031.18 to 2295.81 PP
(+13.03%), with exact 128-token trajectories, full expert residency
and context capacity 350000. These long decode cases are screens.

The 17 recorded append requests per sequence aggregate to
808.01 → 994.46 fresh-token PP
(+23.08%) across two repetitions. Raw AgentOps-derived identities
and inputs are retained privately. This evidence is fixed-input replay and
does not establish live agent task-completion time.

The diagnostic suite separately passes 111 requests, four-owner committed
state/readback gates, park/restore, PP4 disk-snapshot refusal and STOP recovery.
No complete-physical-state or first-logit claim is inferred from observer hashes.
The [public native receipt](../../bench/results/2026-12-08-qwen4-prefill-frontier/public-r1/README.md)
contains per-length PP/TG, control values, aggregation rules and claim limits.

## Policy and remaining release boundary

The native comparison fixes startup prefill-pipe at 512 and omits the request
override. This is a pipeline cost ratio, not a fixed 512-token chunk. It uses
the qualification cache profile. The production-policy comparison must account
for the prior implicit pipe0/cache0 profile explicitly; native matched-policy
gains are not automatically HTTP production gains.

An all-one-token HTTP fixture proposal was rejected before measurements because
it would concentrate MoE routing. Service comparison uses varied public source
and documentation, the actual renderer/tokenizer, fixed IDs across variants and
only a small calibration tail. HTTP policy inheritance/reset and a real image
request are distinct pending service gates. Publication does not imply they ran.

After those gates, the qualified gain is to be deployed and verified against
the exact live binary and logical policy, then used as the new recovery and
research baseline. The operational admission and rollback contract is retained
privately and remains unchanged. A laboratory result is not a deployment claim.

## Historical next hypotheses and deferred AgentOps milestone

The 4000 PP direction is not yet demonstrated and remains active. Investigate
independent GU/down tiles, resident launch grouping, dense projections,
pipeline fill/drain and prefill-only MTP scheduling with new measurements.
Do not trade model invariants or decode policy for an arbitrary speed target.

After the first qualified release, a permanent `tools/agentops/` harness remains
planned: bounded isolated live agent tasks, independent correctness oracles,
time-to-correct-result plus supporting PP/TG/TTFT, and a separate exact replay
mode. It does not postpone this prefill release. Historical private harness
locations and operational details are intentionally absent from this copy.


## Subsequent service qualification and new baseline

The isolated HTTP comparison passes with the actual prior pipe0/cache0 policy
and R1 explicit512/cache0. The two-observation PP medians are
1819.5 → 2269.1 at 32K
(+24.71%) and 2217.8 → 2629.8
at 64K (+18.58%). These service results combine executable
and startup-policy changes; the earlier native comparison isolates the fixed
policy. Varied public corpus inputs, response/usage and draft counters match.
The separate decode guard actually completes 1024 tokens in each variant.

R1 then passes the actual production gates against its isolated reference:
eight HTTP requests, the 512→0→512 policy controls and one real synthetic-image
request. The live primary PP medians are 2279.4 at 32K and
2628.1 at 64K. All paired responses and draft counters match;
the 1024-token decode guard passes. Full expert residency, INT8 KV and capacity
350000 remain verified, with zero streamed expert blobs in the measured suite.

The running executable matches the qualified source 20f1 and ELF already named
above. R1 is selected as the new production/research baseline; the previous
qualified Qwen4 baseline remains retained for explicit recovery. The earlier
pending entries describe the historical native checkpoint, now superseded by
the [completed service and production result](../../bench/results/2026-12-08-qwen4-prefill-frontier/public-r1/HTTP_VISION.md).
The 4000 PP direction remains active and requires further measured work.

## R2 native checkpoint: resident bucket, hidden batch and wide QSA

R1 remains the production baseline at this checkpoint. The new options are
default-off. Native source `5c23dd4cd0268a639a48a4f81e25bed8bd0d91da` builds ELF
`64aa6dddcf11132beb965f6a5a9f67aab1e29f0f68fc705c7c1d5dd7cba77710`.
Later bench and documentation commits leave runtime `src/` and `include/`
unchanged; canonical public source/build linkage is a separate requirement.

Ten mirrored clean arms, 90 requests and two samples per variant compare the
same input token IDs and generation trajectories. R1 to the combined candidate:
32K 2328.757830 to 2479.611108 PP (+6.477843%); 64K 2627.420456 to
2787.092795 PP (+6.077152%). The incremental new-ELF OFF to resident bucket
gain is +2.050518%/+1.250112%, then hidden MTP batch adds
+1.662479%/+0.974708%, then wide QSA adds +2.913519%/+3.623323%, respectively
32K/64K. These sequential ratios must not be added as independent gains.
Actual dispatch proves the executed backend and balanced QSA batches: 366
queries at logical T2560 and 373 at T4096. Merely setting a flag is insufficient.

Append with 1462 fresh/970 reused tokens improves 912.696661 to 943.165620 PP
(+3.338345%); 2017 fresh/978 reused improves 1053.759594 to 1085.700619 PP
(+3.031149%). Native state/lifecycle checks pass 110 requests. Eight hidden
capture requests match full captured hn/h2 tensors at early and late 32K/64K
calls. The legacy owner observer is not a replacement for the additional full
canonical GDN gate. The complete clean numeric screen and exact resolved policy
are in [the R12 receipt](../../bench/qwen4_frontier/receipts/round12-native-screen.json).

The first cold 256-token request is 1.99% slower than R1. Most of that difference
is already present in the new ELF with every new option OFF (1.81% slower).
Retain this first-use cost in qualification rather than attributing it to the
opt-in arithmetic. The 128-token native decode screen is limited; sustained
decode, long context and live AgentOps remain separate gates.

The current diagnostic 64K wall interval is 23.475174 seconds: last-owner fill
3.085424, service 18.541582, MTP callback 1.672021 and inter-chunk gaps 0.175631,
plus a small tail. Owner service intervals overlap and are not added as wall
time. Owners 1 and 3 remain near the critical path; the earlier split model must
be updated after these kernels changed the balance.

### Further experiments and rejected mechanisms

Full captured dense FP16 probes did not beat the installed hipBLAS kernels:
the custom candidates were 1.44 to 2.08 times slower on the tested real shapes.
BF16 indexer-Q K16 is a smaller positive component result, pending integration.
Earlier pipe192/128 trials lost 6.83%/4.23% at 64K; their smaller actual chunks
also leave the HC fast path. A standalone exact HC shape screen now separates
that arithmetic penalty from scheduling effects. No runtime shape admission is
expanded by the benchmark alone.

Exact HC half-mixed full-input and weights-only variants are component probes.
The complete 80-down-matrix CPU scan admits all 320 weight slabs; activation
admission remains value-dependent. No BF16 underflow or small value is dropped.
QSA D2/D1 value prototypes reduce static VGPR allocation from 114 to 83/54
without spills, but introduce inter-wave barriers; only device measurements
can establish a gain. Guarded wave8 MoE trials retain real routing, mixed
quantization, full output comparisons and input/guard checks. These experiments
carry no automatic PP or production claim.

The permanent AgentOps harness now has bounded isolated tasks and independent
oracles. Its R1 reference completes two repetitions of all four task families
and a 28-request exact replay. Candidate live time-to-correct-result, actual
renderer witnesses and the same replay are still required for promotion.


## R13–R15: source identity, component results and revised hypotheses

Public runtime source `b0af266c2c57eb0e437160dfd5ec2ea390767917` was rebuilt
after touching all 457 tracked runtime inputs. The resulting 36,503,624-byte
ELF has the exact R12 SHA256:
`64aa6dddcf11132beb965f6a5a9f67aab1e29f0f68fc705c7c1d5dd7cba77710`.
The original device receipts keep their actual source `5c23dd4` identity. The
[public source/ELF bridge](../../bench/qwen4_frontier/receipts/public-r2-elf-bridge.json)
records the independent rebuild. R1 remains production.

The first canonical80 attempt exposed a decode-STOP summary parser mismatch:
native writes `of planned` only for incomplete prefill. The helper was fixed
without a runtime change. The second attempt found one differing raw MTP hash
between control and recovery requests with different preceding histories;
outputs, counters and committed state matched. The hash covers the target-length
prefix. Its last one or two MTP cells can retain prior-history bytes after the
target finishes before the final drafter catch-up. Source/address witnesses
establish those bounds, not the actual differing device addresses.

The [history-aware helper](../../bench/qwen4_frontier/MTP_HASH_HISTORY.md)
keeps raw equality strict for matched request histories and explicitly reports
self-recovery and unproven-STOP scopes. The fresh
[canonical80 receipt](../../bench/qwen4_frontier/receipts/round13d-canonical80.json)
now closes all four 20-request arms. Each comparison covers 19 completed logical
states; the reference/candidate canonical comparison includes all GDN state for
those 19 states. Raw MTP equality remains strict in 17 matched-history cases,
including decode-STOP and its subsequent recovery. The prefill-STOP response and
two subsequent reset/follow-up requests retain explicit unproven-history scopes;
the prefill-STOP itself has no completed logical-state observation. Failed earlier
attempts are preserved and are not counted as completed matrices. The lease exits
zero and restores healthy R1. Live AgentOps/replay, sustained decode and long
contexts remain separate release gates.

### HPA and wave/QSA discriminators

The [component receipt](../../bench/qwen4_frontier/receipts/round13c-components.json)
contains four HPA cases, fourteen guarded actual-routing wave8 processes and
balanced QSA query prefixes 366/373. These measurements do not establish model PP.

Weights-only HPA reduces complete HC-down time by 6.61–6.66% at T2560 and
9.53–9.87% at T4096, with exact output and full input/guard checks. It retains
BF16 weights and only stores per-slab admission metadata; conversion to half
occurs at LDS load. No persistent full FP16 weight copy was measured. All
measured weight slabs are admitted. Dynamic W/X conversion costs about
2.7–18.0% more complete-chain time. Its T4096 controls also drift about 2–3%,
so small GEMM-only changes are not treated as stable wins. Next: a default-off
weights-only runtime prototype, including initialization cost and exact fallback,
then actual device and E2E qualification.

Wave8 passes all integrity/oracle gates but increases complete-chain time by
9.95–9.96% in both routing orders. Full-order stock is 15.436640 ms and wave8
is 16.9722405 ms. The separate current bucket bracket is 13.937360 ms; no
bucket+wave8 combination was measured. Per-GU/down timings are unavailable.
Lower per-thread VGPR use does not establish occupancy: the workgroup doubles
from 256 to 512 threads. Reject this variant and test distinct Q4 unpacking
hypotheses with the complete chain, including preparation.

QSA D2/D1 preserve all full-word oracles but lose to production D4. The complete
score+value pair costs 4.21–4.49% more with D2 and 14.36–14.63% more with D1.
Value-only increases are 9.82–10.34% and 34.08–34.27%, respectively. Additional
waves/barriers are source and static-ISA facts; occupancy and stall attribution
were not measured. Keep D4.

### HC fallback at smaller chunks

The [shape matrix](../../bench/qwen4_frontier/receipts/round14b-hc-shapes.json)
passes eight library-selection diagnostics and sixteen clean attention/FFN
cases at T512, T1024, T1792, T2047, T2048, T2560, T4095 and T4096. Every output
word matches, all input/guard/lifetime checks pass, and no shape is rejected.
Inputs are actual layer0 W/Wi and prefixes of captured X4096; they are not
new smaller-chunk runtime captures. Control T2560 also uses that prefix, not
the independent earlier X2560 trajectory.

At T2048, down+inject falls from 5.5894 to 3.8849 ms for attention and from
5.5528 to 3.9091 ms for FFN. T1792 falls from 4.8980 to 3.3000 ms and from
4.8823 to 3.3010 ms. T512/T1024 and both tested tails also improve. The installed
library solution families stay the same at all eight T. Next: admit only the
six new measured sizes behind a separate opt-in mode1 gate; qualify actual
runtime inputs/state before revisiting the smaller pipeline experiment.

Owner balance remains independent. Replay calibrated on the current R12 trace
predicts +5.70% at 32K and +1.39% at 64K for cut `10,20,31`. Adverse transfer-cost
sensitivity nearly removes the 64K benefit. This is a scheduling hypothesis,
not measured E2E improvement; its planned native matrix changes only the cut.


## R16: exact Q4 unpacking variants rejected

The [actual Q4 chain receipt](../../bench/qwen4_frontier/receipts/round16b-q4k-components.json)
closes nineteen owned processes on real layer8 Q4_K GU/Q5_K down weights and
routing. Prefixes 1/33/257, every GU/down output word, immutable inputs, outer
guards and complete 512 MiB staging poison/decoded-word checks all pass.

Global expansion takes 18.80744 ms versus same-ELF stock 15.43840 ms; LDS
unpacking takes 16.64432 ms versus its stock 15.44504 ms. The current bucket
path is 13.93904 ms, so global and LDS cost 34.93% and 19.41% more full-chain
time. The bucket before/after bracket differs by only -0.0023%. Reject these
variants. Global preparation is inside the measured chain; neither allocating
the extra buffer nor reducing an isolated instruction count is a performance
result. Static resource/traffic observations do not prove occupancy causality.
These results do not test upload-once persistent planar layouts.

The initial Q4 attempt was stopped before kernel execution by an overly broad
container environment guard. The corrected packet admits only four exact
fixed control maps and checks all nineteen generated commands through the real
lifecycle validator. The separate API attempt also stopped before inference:
installed Compose omitted explicit false booleans in its normalized JSON. The
[worker correction](../../bench/qwen4_frontier/receipts/agentops-compose-normalization-cpu.json)
now proves the explicit read-only/no-host-path-creation policy from the pinned
source and matches the complete resolved mount map. Twenty-one CPU cases and
an actual eight-mount Compose preflight pass. Prior failed attempts and healthy
R1 recoveries remain evidence; neither counts as live qualification.

Current direction: finish R2 live AgentOps/replay and natural cap512 128K/349K
qualification, then measure the production-linked HC-small/HPA prototypes and
the independent split10/20/31 experiment. The architecture research map also
opens persistent compressed planar down weights (Q5_K/Q6_K), upload-once
preparation and MTP/virtual-stage scheduling. Those are hypotheses. A replay
that removes only bubbles/callbacks cannot by itself reach 4000 PP while the
current last-owner service remains 18.542 seconds per 64K prompt.


## Production-linked HC prototypes and R2 API interruption

Two independent default-off controls now have production-linked qualification
helpers: `STRATA_Q4_HC_SMALL_ROWS=1` admits only the six measured mode-1 row
counts, and `STRATA_Q4_HC_HPA_WEIGHTS=1` prepares owner-local weight metadata
before READY and uses the exact-order weights-only fold at T2560/T4096. The
original BF16 matrices remain resident; no converted-weight device allocation or
activation scan is introduced. The HPA descriptor is passed by value. Device
errors are fatal, while host allocation refusal before any enqueue retains the
original path. Both serving controls remain disabled by default.

The new component helper calls the actual production object for full-word
parity and complete down-plus-injection ABBA timing. Separate untimed checks
cover dead-lo lifetime, graph replay, changed and restored actual inputs, nine
adverse numeric cases, and a test-only same-source MODE set/read/restore witness.
The MODE compilation is never linked into the serving executable. Its per-wave
predicate records are not instruction-retirement measurements. Host qualification
passes 9 component, 11 HPA and 6 small-row groups. New HIP compilation, device
parity, all-owner preparation accounting, native state/long/decode and live
AgentOps remain pending; prior standalone gains do not qualify the new ABI.
See [HC component contract](../../bench/qwen4_frontier/HC_COMPONENT.md),
[HPA runtime contract](../../bench/qwen4_frontier/HPA_RUNTIME.md) and
[small-row contract](../../bench/qwen4_frontier/HC_SMALL_ROWS.md).

The subsequent R2 live API attempt passes stream-usage and admission, then
records a cache-audit TimeoutError with incomplete request accounting. The
window remains failed; it supplies no completed task-suite or replay claim.
The supervisor's SSH channel also exits255 before its final recovery receipt.
The owned candidate reports complete cleanup, and an independent inspection
under both installed locks confirms the selected R1 identity, healthy/idle
state and the recovery log's authenticated smoke plus unauthenticated rejection.
No new service lifecycle action is needed. The original failure receipt remains
unchanged. The timeout mechanism is under investigation; R2 promotion is held.

## R18: native long-context and sustained decode qualification

The [long native receipt](../../bench/qwen4_frontier/receipts/round18-native-long.json)
closes four fresh ABBA processes and sixteen requests on the independently
rebuilt public R2 executable. Both candidate observations beat both R1
observations in all four cases. Rates below divide the combined token count by
combined phase time; they are not medians or sums of overlapping GPU intervals.

- Cold 131072: **2637.14 -> 2781.29 PP (+5.47%)**. Each request actually
  generates 512 tokens. Decode is 54.5586 -> 54.5575 t/s (-0.0021%).
- Cold 349000: **2296.04 -> 2395.25 PP (+4.32%)**. Each request actually
  generates 512 tokens. Decode is 50.2653 -> 50.2937 t/s (+0.0565%).
- Actual AgentOps first turn, 974 input tokens: 809.17 -> 837.27 PP (+3.47%).
- Actual AgentOps append, 2432 total/1462 fresh/970 reused tokens:
  913.52 -> 947.14 PP (+3.68%). The two short requests generate 32 tokens each;
  they do not provide an additional sustained-decode claim.

All output IDs, generated counts, reuse and draft acceptance/offered counts
match. All eight long requests finish naturally at the 512-token limit without
EOS suppression or padding. All 10240 experts remain resident, no expert blobs
stream, and INT8 KV capacity remains 350000. The longest tested cold input is
349000. The unchanged lease exits zero and recovers the selected healthy R1
with authenticated smoke. The original summary remains untouched; the separate
review accepts its native long and sustained-decode scope. Live task/replay and
HTTP/vision deployment gates remain separate. The R12 first-use cold256
regression remains recorded.

The interrupted API attempt now has a bounded postmortem. Its thirteen saved
responses match the R1 reference message and usage exactly. Response fourteen
was not persisted. A CPU reproduction of the actual frozen harness shows that
a metrics GET timeout after POST can lose that response and produce the same
incomplete-accounting pattern. This is a possible mechanism, not proof that
the real fourteenth POST completed: the original exception has no phase stack.
The later supervisor SSH failure is independent of the harness failure.
Neither failure is erased or counted as a completed task suite. A fresh attempt
keeps the same task manifest, budgets, timeout settings and candidate ELF.

## Next falsifiers: actual production HC, Q5 tiles and persistent Q6 down

The production-linked HC helper and native executable at public source
`6a9d326bc2dbf5e52d28d6a436cabd4428495e70` compile on the installed gfx906
toolchain. Native ELF is
`f78908ac11dcafd5f9c3579fc3f30bcd973df15c9ff0fda8a90dafd7d3dedc8d`;
component ELF is
`d4e59f2848cd52f54684803b41d05d5d3435eef24e7fb69e61334def811fe730`.
Their five production HC symbols share the same extracted code object. HPA
uses 38 VGPR, 24 SGPR, 3072 LDS bytes and zero private bytes in this build.
The test-only MODE object is separate. This is a static compilation/binding
result; device parity, actual occupancy and runtime PP are not established.

Three bench-only targets preserve native quantization and arithmetic:

- [Q5 DOWN tiles](../../bench/qwen4_frontier/Q5_DOWN_TILES.md) isolate the
  J64 I128/512-thread control against I64/256 and I64/512. Original J-selection
  pricing remains fixed. Less LDS can help; doubled output-row CTAs and repeated
  activation work can offset it. CPU compilation and 46 positive/negative mock
  processes pass. No HIP or speed result is claimed.
- [Compressed Q6 planes](../../bench/qwen4_frontier/NATIVE_Q6_PLANAR.md)
  change only native-code addresses/alignment at a once-per-load cost, retaining
  the canonical weights and all original numeric folds. Auxiliary storage is
  218 MiB per layer. Actual sampled weight/scalar and literal loader/LDS CPU
  oracles pass; GPU behavior remains unmeasured.
- [Signed-byte Q6 planes](../../bench/qwen4_frontier/NATIVE_Q6_BYTES.md)
  remove repeated bit unpacking while retaining scales, d and original integer
  dot/FP32 fold. This is lossless representation conversion, not requantization.
  Auxiliary storage is 282 MiB per layer. Its separately compiled stock object
  never sees the candidate shadow headers. Full-chain time, down-consumer time
  and once-per-load conversion/upload are explicit separate measurements. The
  original weights stay resident; a full-runtime peak-memory check is still due.

The [MTP scheduling model](../../bench/qwen4_frontier/MTP_SCHEDULING_RECON.md)
reproduces all retained R12 chunk boundaries exactly, but counterfactual gains
are not PP results. A one-slot same-owner asynchronous prototype must first show
that hiding the host wait outweighs snapshot cost and GPU contention, while
completed MTP state, STOP, checkpoint and append semantics remain exact. One
slot already matches two in the calibrated model; no unbounded queue is needed.

## R2: live AgentOps, HTTP/vision and production qualification complete

The fresh [AgentOps C receipt](../../bench/qwen4_frontier/receipts/r2-agentops-c.json)
passes all eight live tasks and twenty-eight frozen request replays. Tasks,
application trajectories, final artifacts, sampling and low/4096 budgets match
the retained qualified R1 window D. Aggregate time to correct result is
609.036 -> 602.129 seconds (-1.13%); one of eight observations is 0.59% slower.
This is a completed matched qualification, not a broad statistical TTCR claim
or an interleaved ABBA comparison.

Replay processes the same 90331 fresh input and 12993 output tokens with no
prefix reuse. Weighted PP is **1391.21 -> 1438.10 (+3.37%)**; weighted decode
is 70.2829 -> 70.2189 t/s (-0.091%). Draft acceptance is exactly 7888/15315
(51.505%) in both arms, with zero reasoning recoveries. Input identity is
checked by CPU rendering through the actual selected source/config/tokenizer;
this HTTP evidence does not claim a native token-buffer dump. Attempts A and B
remain explicitly failed records with their original causes and unknowns.

The [HTTP/vision and production receipt](../../bench/qwen4_frontier/receipts/r2-production.json)
then closes a separate fresh isolated comparison. Both arms use pipe512 and
the same fixed inputs; only the three R2 optimization flags differ in policy.
All eight HTTP requests per arm and the actual vision request pass identical
input/output, usage and draft-counter comparisons. The two cold observations
are:

- 32K: 2199.0 -> 2341.2 and 2328.7 -> 2482.9 PP (+6.47% / +6.62%).
- 64K: 2632.4 -> 2802.4 and 2622.7 -> 2801.7 PP (+6.46% / +6.83%).
- The decode guard actually produces 1024 tokens; both arms report 69.5 t/s.

Explicit promotion selects runtime source
`b0af266c2c57eb0e437160dfd5ec2ea390767917`, native ELF SHA256
`64aa6dddcf11132beb965f6a5a9f67aab1e29f0f68fc705c7c1d5dd7cba77710`,
configuration SHA256
`cf73c3b395da1ec0f581e8a4e157705858bdb407caae2c5d24d12f148b25a9aa`.
The independent R15 rebuild establishes that this public source produces the
exact executable measured earlier at source `5c23dd4`. Later default-off
research commits are not relabelled as the source of the selected executable.

Actual selected production repeats all eight HTTP and one vision request
against isolated R2. Cold32K reports 2357.3 and 2483.7 PP; cold64K reports
2796.3 and 2795.4 PP. The 1024-token decode guard reports 69.4 versus 69.5 t/s
in isolated R2. This repeat verifies deployment and is not another optimization
gain. The authenticated, loaded service is healthy and idle; unauthenticated
requests are rejected. The unchanged CPU vision encoder produces 49 embeddings
for the fixed 224-square fixture and the exact expected response.

The production qualification receipt SHA256 is
`d1c590b079ed6889c58f47558d9e6301e094e4bec3e3d060eedab4dfd2e68aa6`.
All 10240 experts remain resident, INT8 KV capacity remains 350000, and the
service reports no expert streaming or prefix reuse in these cold tests.
The retained R18 longest cold input is 349000 with 512 actual generated tokens.
R1 is retained as an explicit rollback identity. Subsequent research leases
bind and recover the now-selected R2 source/ELF/configuration and qualification.

R2 is the new baseline for the next experiments. The cold256 first-use
regression remains a limit. R1 and R2 gains from separate windows are not
multiplied into a purported directly measured cumulative gain. Current
priorities are complete production HC down+inject pairs, native Q5/Q6 down
discriminators, current R2 phase/owner profiling and the bounded MTP snapshot
falsifier. Component and scheduling-model improvements still require clean
native E2E evidence before any further promotion.

## Production-linked HC components: both families pass the admission rule

The [HC16 receipt](../../bench/qwen4_frontier/receipts/hc16-production-components.json)
closes sixteen fresh component processes on the compiled R17 helper/native
pair. All four HPA and twelve SMALL cases improve the complete down+inject
pair in both reversed rounds on both GPU and wall clocks. This was the fixed
family admission rule; no subset of winning shapes is selected after timing.

HPA reduces complete-pair GPU time by **8.64–11.45%** at the two actual large
shapes (2560 and 4096, attention and FFN). For example, the 2560 attention
pair is 4.3253 -> 3.9518 ms. SMALL reduces it by **16.42–37.42%** over the
fixed 512/1024/1792/2047/2048/4095 cases. Every fullword output, guarded
allocation and original input check passes. The test-only MODE witness remains
separate from the shared production code object.

These are physical-GPU0 component results. SMALL uses prefixes of the retained
4096 capture; it does not claim naturally captured small-row model activations.
The full runtime still needs all-owner HPA preparation, actual dispatch on
natural chunk/tail shapes, strict state/history parity, clean cold/append PP,
startup costs and the broader release gates. The selected service remains R2.
The component lease closes with exit0, authenticated healthy/idle R2 and all
selected source/ELF/configuration/qualification pins unchanged.

The first native HC wrapper is withheld before hardware after source review
finds two evidence bugs. Checkpointed AgentOps requests finish a three-row
suffix through short verify windows, outside `Prefill::run`; expecting PFTRACE
to cover that suffix would reject correct execution. Aggregate HC counters
also need to be tied to each observed request/owner/extent. A new frozen wrapper
will derive the actual batched and verify-window coverage without changing
the inputs, short-read policy or full DONE accounting. Component success is
not relabelled as native qualification.

## R19: native Q5/Q6 build and actual Q6 component results

The [R19c build receipt](../../bench/qwen4_frontier/receipts/round19-native-down-build.json)
binds all six component ELFs to source `451b51f` and the complete 2099-file
inventory verified before and after compilation. Five unfiltered static
resource audits and the actual generated-header recipes are retained. The
Q5 J64 I64 variants reduce VGPR use from 115 to 79/86; they also change the
row grid. Static LDS metadata is not total dynamic launch LDS, and these facts
alone establish neither actual occupancy nor a performance gain.

The [Q6 component receipt](../../bench/qwen4_frontier/receipts/native-q6-components.json)
then completes all twenty-two fresh processes on actual layer32 Q5_K/Q6_K
inputs and routes, with fullword GU/down equality, original input/auxiliary
integrity, guards and a separate full-Hq down-consumer check. The two old
bucket controls report 24.8982 and 24.8878 ms per complete 4096-token chain.

- Compressed planes report 24.9355 and 24.9504 ms: **0.20% slower** than
  the old bucket median. The address/alignment change has no useful gain at
  this measured shape. It adds 218 MiB per layer and 183–187 ms preparation.
- Signed native bytes report 24.4912 and 24.4902 ms: **1.62% less chain
  time** than the old bucket median, with both observations below all
  same-ELF and old controls. The separate down-only reduction is **5.20%**.
  Preparation costs 1007–1008 ms and auxiliary storage is 282 MiB per layer;
  original quantized weights remain allocated in both same-ELF arms.

The measured benefit survives controls, but removing Q6 unpacking is only a
small part of the complete routed chain. At this single measured shape, the
bytes variant needs about 2506 chunks to amortize its measured preparation
against the old bucket; this arithmetic is not a timed first-use request.
No whole-model memory or PP qualification is claimed. Defer runtime integration
of both layouts and test the no-auxiliary Q5 tile alternative next. A different
Q6 implementation can be reconsidered if it changes this cost/benefit picture.

The earlier v2 Q6 window remains a failed record: twelve prefix processes pass,
then an incorrect expected `whole=0/0` string rejects the original bucket's
correct `whole=0/1` header. Source and actual-output replay establish that this
field describes the library's all-J geometry predicate, not bucket dispatch.
The corrected frozen v3 preserves the numerical and dispatch gates and reruns
the entire twenty-two-process matrix. Its owner and recovery lease both exit0;
the authenticated selected R2 service returns healthy, loaded and idle with
unchanged executable, configuration and qualification pins.


## Current R2 phase budget and selected QSA compiler resources

The [fresh R2 phase receipt](../../bench/qwen4_frontier/receipts/r2-current-phase-profile.json)
binds two fresh processes and four matched 32K/64K requests to the selected
`b0af266` source, `64aa6ddd…` ELF and unchanged configuration. Both arms use
identical trace/state observers and explicit qualification cache4; TIMING
adds only the existing phase timer. All committed owner states, the complete
same-history raw MTP hash range, request trajectories and counters match.
The selected 10240-resident-expert, INT8/350000 profile and authenticated R2
recovery close successfully. Production cache0 is not relabelled as cache4.

At 64K, the last owner's shared host wall closes exactly as **3095.891 ms
fill + 18596.882 ms service + 1668.059 ms callbacks + 0.219 ms other chunk-tail
work + 113.684 ms between chunks + 0.354 ms final drain = 23475.089 ms**.
Owners 0/1/2 have service totals of 18192.702/18389.645/17584.715 ms. Their work
overlaps; those totals are not added into wall time. Owner0's remaining
4244.420 ms is pipeline drain, not proof of idle GPUs.

On owner3, printed stream intervals allocate 3491 ms to HC, 3822 ms to routed
GU+down and 4650 ms to QSA projection/selection/attention. GDN input
projections take 2629 ms, convolution/gates 96 ms, recurrence **plus output
normalization** 816 ms and output projection 880 ms. A recurrence optimization
cannot claim the whole 4421 ms GDN-family budget. QSA selection is 985 ms at
64K versus 314 ms at 32K; context and chunk shape both change between these
observations. The last eight large callbacks are consistent with the source
MTP suffix clipping rule, but their 1668 ms is not isolated MTP GPU time.

These are stream-event and host intervals, including queue/host waits where
the emitter charges them. Router synchronization is not CPU routing time;
owner0 embedding intervals can contain pipeline backpressure. The one paired
CONTROL/TIMING observation differs by 19.458/12.341 ms at 32K/64K, but both arms
already have observers. It establishes neither profiler overhead nor a new
clean PP baseline. The public [reader](../../bench/qwen4_frontier/prefill_phase_report.py)
and its nine CPU groups replay the actual completed native records, reject
missing/misordered phase and companion records, and preserve rounding bounds.
The [source/method note](../../bench/qwen4_frontier/GDN_PARALLELISM_RECON.md)
keeps actual GDN/BLAS launch names explicitly unobserved.

The failed earlier acquisition remains recorded: its owner wrapper rejected
an absent-container inspection before starting an experimental native process.
The exact original stderr was not persisted. A later same-host replay showed
that generic inspection and typed container inspection use different message
capitalization/wording. The new frozen wrapper uses typed inspection, validates
the exact requested name and rejects unknown responses. The complete four-
request matrix was then run afresh; the failed attempt contributes no timing.

A separate [static QSA audit](../../bench/qwen4_frontier/receipts/r2-qsa-static-resources.json)
reads the exact selected ELF without executing it. Eleven score/top-k symbols
share one extracted code object. The counted reg33 top-k has 432 private bytes
per thread, compiler-reported SGPR/VGPR spills 215/189 and 8654 static instructions;
the compiled wide counted alternative has private0 and 883 instructions. These
are compiler resources, not retired work, traffic or occupancy. They motivate
an exact streaming top-k discriminator on actual captures, including the
selection-to-current-wide4 attention chain. Existing native wide4 host dispatch
at rows 2560/4096 remains proven by the phase run; a different switch alone is
not evidence of selection dispatch or a gain.

Priorities now follow the measured budgets: finish native HC SMALL/HPA,
measure bounded MTP overlap, test QSA selection, and examine pipeline scheduling.
Even eliminating the entire measured fill cannot by itself meet 4000 PP while
the last-owner service interval alone remains 18.597 seconds. The selected R2
production baseline and its decode qualification remain unchanged.


## Q5_K down/J64 I64 screen: numerical PASS, performance rejected

The fixed 28-process component screen rejects both smaller output-row tiles.
The original bucketed implementation remains the baseline. These measurements
cover the complete routed MoE chain on one gfx906 GPU; they do not establish a
model-level PP or decode change.

### Actual result

- **Q4_K/Q5_K, T=2560, 230 active experts:** original bucket 13.939925 ms;
  rebuilt control 13.942085 ms; I64w4 14.976246 ms (**+7.434% time**);
  I64w8 16.010406 ms (**+14.853%**).
- **IQ4_XS/Q5_K, T=4096, 247 active experts:** original bucket 22.937930 ms;
  rebuilt control 22.931769 ms; I64w4 24.499529 ms (**+6.808% time**);
  I64w8 26.095372 ms (**+13.765%**).

Each candidate lost to every full control process in both reversed runs.
Original-bucket before/after drift was +0.0517% and +0.0153%; the rebuilt
controls differed from the bracket medians by +0.0155% and -0.0269%.
The loss is substantially larger than those observed control differences.
The estimator is the helper's upper order statistic of 12 event samples per
process, followed by the median of the two process medians. The JSON receipt
preserves each process median and the exact comparison arithmetic.

The full-chain event interval includes activation quantization and routing,
GU, SwiGLU, hidden quantization and Q5 down. There is no prepack or persistent
conversion hidden outside this interval. All 28 processes passed poisoned
fullword GU/down oracles, finiteness, original-input checks, 13 allocation
guards and Q8 guard bytes after timing and replay. Prefixes 1/33/257 add 12
numerical/dispatch cases; ten are genuine no-J64 negative controls. The two
Q4 prefix-257 cases exercise the changed specialization. Across all processes
there are 228 retained event samples. Independent CPU replay revalidated the
raw records, actual routing, fixed order, image/mount/environment identities,
child/container exit codes and owned cleanup. The outer lease and supervisor
closed successfully, with authenticated recovery of the unchanged qualified R2.

### What the tile change actually did

The [isolated header generator](https://github.com/0FL01/GCNStrata/blob/451b51f3419e9fb98d14cd19079f62d2ad726a9c/bench/qwen4_frontier/prepare_q5down_tile_headers.py)
changes only Q5_K down at J=64, preserving original J pricing, GU and numerical
tile-loader/dot/fold headers. The
[bucketed probe](https://github.com/0FL01/GCNStrata/blob/451b51f3419e9fb98d14cd19079f62d2ad726a9c/bench/qwen4_frontier/mmq_bucketed_probe.cu) launches N/I row tiles.
Changing I128 to I64 therefore doubles the selected J64 row CTAs. On the
actual Q4 route this raises total down CTAs from 9,392 to 14,432; on IQ4 from
12,992 to 20,608. Other J widths retain their original CTAs, and the six
down launches per full case remain six. GU CTAs remain 4,312 and 6,624.

Static resources improve in one dimension: VGPRs fall from 115 to 79 (four
waves/CTA) or 86 (eight waves/CTA). All three have zero private storage and
zero reported register spills. Requested dynamic LDS, **derived from the
pinned launch formula**, falls from 46,416 B to 27,432 B / 28,456 B. The formula
includes row IDs, the quantized-weight tile and the 9,216-B activation tile,
with padding to nthreads*4. Static group-segment size zero does not mean that
these kernels use no LDS.

Smaller row tiles repeat per-CTA activation staging, lookup/setup and control
work. I64w4 keeps the same total wave count for selected J64 work, while
I64w8 doubles it. The unchanged 9,216-B activation slab is associated with
each smaller row tile; the weight slab halves. This supports a specific
explanation to test: reduced register/LDS demand failed to repay the extra
tile setup and repeated activation work. It does **not** measure occupancy,
HBM traffic, dynamic instruction counts or the causal share of each cost.
The retained timings cover the whole chain, so no isolated GU/down latency
is inferred from them.

### Decision and next falsifier

Reject both I64 variants for runtime integration at these captured shapes.
Keep the default I128/512-thread specialization and pursue the independently
measured bottlenecks. Reopening this direction would require a materially
different way to reduce register demand while preserving output-row reuse.
A minimal falsifier for the explanation would separately time the actual
J64 down work and measure activation/issue behavior under the same routing;
repeating the rejected full-chain matrix without such a change adds little.

Build/source/ELF and static resource identities are in
[the Q5 receipt](../../bench/qwen4_frontier/receipts/q5down-fixed28.json). Original captures, routing/input hashes, operational
bindings and raw receipts remain private. No serving source or selected
production profile was changed by this component screen.


## HC native85: replicated gain, broader qualification open

The completed R17 HC candidate `6a9d326bc2dbf5e52d28d6a436cabd4428495e70`,
ELF `f78908ac11dcafd5f9c3579fc3f30bcd973df15c9ff0fda8a90dafd7d3dedc8d`,
passed its fixed five-arm, 15-process/85-request native screen against qualified
R2 and same-source OFF. SMALL and HPA are independently controlled; BOTH enables
`STRATA_Q4_HC_SMALL_ROWS=1` and `STRATA_Q4_HC_HPA_WEIGHTS=1`. The full
[native85 receipt](../../bench/qwen4_frontier/receipts/hc-native85.json) preserves
all arm samples, including negative/noisy individual-arm cases.

For BOTH, two fresh-process observations in each of five matched clean cases
exceed both observations of both controls. Throughput is total actual read tokens
divided by total native prefill time, not an average of rounded t/s values:

- Cold513:368.707 ->378.626 PP, +2.6902% versus R2.
- Cold32768:2485.465 ->2519.859 PP, +1.3838%.
- Cold65536:2796.060 ->2827.936 PP, +1.1400%.
- Actual AgentOps974-token first turn:827.282 ->847.767 PP, +2.4763%.
- Actual append1462 fresh/reused970:946.309 ->956.963 PP, +1.1258%.

All arms use the same explicit qualification cache4, startup pipe512 and no
request-level pipe override. Production cache0 remains a separate comparison.
The clean50 requests have no state/route/event/BLAS observers. Diagnostic35
proves exact committed owner states, full legacy raw-MTP history, token/output/
finish/counters, routed distributions and actual HC owner/request/root scopes,
including natural2048 admission and2049 fallback boundaries. All80 original
BF16 weight payloads,335,544,320 bytes, remain unchanged.

HPA preparation admits all320 slabs, requests zero additional device allocation
and reads320 MiB to host once per fresh model process. Actual clean launch-to-
READY medians are16637.307 ms for R2 and17090.810 ms for BOTH:453.503 ms added.
Owner initialization intervals are not summed into a wall-time claim, and this
is not OS-page-cache-cold startup. The first513-token prompt emits8 tokens;
BOTH TG577.8/536.0 ms versus R2537.5/538.4 ms retains a first-use outlier for the
longer decode gate. It is not evidence of a sustained decode regression or pass.

Root accepted progression to canonical state/STOP qualification. Full runtime
qualification and production promotion are still open. The selected production
and recovery identity remains qualified R2. Owner and lease exit0, exact owned
cleanup and authenticated R2 recovery have closed this native85 window.

## Scheduling falsifier: fill does not disappear with a short ramp

The new [chunk scheduling study](../../bench/qwen4_frontier/PHASE_CHUNK_RECON.md)
uses current R2 CONTROL/TIMING traces and exact source dependencies. Its CPU
replay reconstructs every owner start/end and all four root walls with zero
microseconds of calibration error. Future schedules remain counterfactuals;
calibration is not hardware prediction or clean PP evidence.

A smaller initial chunk followed by unchanged4096 bulk moves most of the fill
wait to a later chunk. On the measured64K histories its optimistic zero-new-cost
benefit is only a few milliseconds, and positive per-chunk overhead makes tested
ramps worse. A second successor credit saves only4.258/11.803 ms at64K in the
conditional model; third/unlimited credits add nothing. These mechanisms do not
justify a new queue or ramp implementation at the current exposure.

Uniform logical2560 is still a useful separate hypothesis: a zero-fixed-cost
model saves1.214/1.231 s, while an assumed512-token-equivalent per-chunk cost
turns this into a0.195/0.208 s loss. That cost is not measured. Existing knobs
cannot isolate the hypothesis: the actual planner never selects2560 at65535
rows/allocation4096 for any positive admitted ratio; setting allocation2560
also disables the qualified QSA-wide arena. A real falsifier needs an explicit
logical-chunk policy with persisted plan/resume identity and allocation4096.
HC improvements can change that optimum; they do not prove this modeled gain.

The next priority after HC qualification is combined scheduling, exact QSA
selection and exposed MTP work. Evaluate interactions on the actual baseline;
local phase savings are not independent wall-time gains. The4000/5000PP research
direction remains open, with no change to model, mixed quantization, residency,
INT8 KV or350000 capacity.


### HC canonical40 completed; production remains R2

The next actual two-process, 40-request gate has now passed. Both R2 and BOTH
completed the exact retained cold/AgentOps/park/remount/reset/STOP history.
The [canonical40 receipt](../../bench/qwen4_frontier/receipts/hc-canonical40.json)
records 19 logical-state and 19 canonical-GDN comparisons, including matched
STOP during decode, and all 17 strict matched raw-MTP comparisons. Prefill STOP
and its two following histories retain the prior explicitly unproven raw-MTP
scope; exact reset/follow logical-state gates remain required and passed.

Both unsupported SAVE/RESTORE commands were refused, all four owner/MTP park
readbacks passed, and refusal directories remained empty. Both attached clients
and actual containers exited zero. Root replayed both closed histories from
persisted raw logs before collection. Owner/lease exit zero, exact owned cleanup,
authenticated healthy idle R2 recovery and unchanged installed pins close the
hardware window. This is a state gate using cache4 and inherited observer
neutrality; it introduces no clean timing or full physical-state claim.

Production-cache0 long/context/decode, HTTP/vision and live AgentOps are next.
Source inspection confirms cache0 disables prefix resume: the same append-shaped
974-to-2432 input history has reused0/fresh2432 in production, distinct from the
cache4 reused970/fresh1462 measurement. Qualification keeps these meanings
explicit instead of borrowing the shorter cache4 token denominator.


## HC production-cache0 long16 and HTTP gates completed

Four fresh processes R2/BOTH/BOTH/R2 completed all16 fixed requests with
production cache0, allocation4096, startup pipe512 and no profiler/state
observers. Input IDs, generated IDs, counters and finish reasons match exactly.
The [long16 receipt](../../bench/qwen4_frontier/receipts/hc-long-cache0.json)
retains both raw timing samples for every arm and input hashes. Weighted PP is:

- Cold131072:2781.605 ->2803.277 PP, +0.7791%.
- Cold349000:2395.144 ->2403.726 PP, +0.3583%.
- Actual AgentOps974 first turn:919.432 ->937.440 PP, +1.9586%.
- Actual AgentOps2432 append-shaped full reread:1286.194 ->1302.659 PP, +1.2802%.

Both HC samples beat both interleaved R2 controls in all four cases. At each
long context, all four processes actually generate512 tokens. Their weighted
TG changes are -0.0809% and -0.0609%, respectively. Median model-process startup
adds356.228 ms; that cost remains explicit and is not included in native PP.
This does not claim cold OS page caches. Cache0 makes every request reused0;
the2432 denominator cannot be replaced by the1462 fresh-token cache4 result.
No model, mixed quantization, expert residency, KV format or350000 capacity
was changed. Root reclosed raw native wires and exact owned cleanup/recovery.

The [HTTP/vision/1024 gate](../../bench/qwen4_frontier/receipts/hc-http-vision-1024.json)
also passes: eight HTTP requests and one actual red224 image per fresh arm.
Matched cold32K PP gains are +1.3590%/+1.1705%, and64K +0.9840%/+1.0669%.
The1024-token decode case measures69.4 versus69.5 t/s; all eight HTTP outputs,
input/request hashes, usage and draft counters match. Both vision results
match. Three retained smoke cases verify pipe inheritance, explicit zero and
reset behavior. All16 HTTP and two vision response/native records were reclosed
from collected evidence, along with the original comparison functions.

Selected production remains qualified R2 source b0af266, ELF64aa6ddd,
config cf73c3b3. Candidate6a9d326/ELFf78908ac/config24a11209 is not yet promoted;
live AgentOps TTCR and exact replay remain. These are separate measurement
windows, not a multiplied cumulative speedup claim.

### Reusable AgentOps reference preserves executed request bytes

The generic candidate-window supervisor can now use a completed candidate run
as the next reference. Actual prior live runs provide TTCR; exact replay uses
the immutable package that prior replay actually executed. A live run can
generate different tool-call IDs, so substituting its newly generated package
would change24 follow-up requests in the retained reference history.
Neither request stream is normalized or rewritten.

The supervisor validates the completed window, original measured source and
an exact public-source/ELF bridge, input witnesses, cleanup/recovery and all
eight live task outcomes. New receipts pin the actually executed package and
finished request count; subsequent windows round-trip that explicit pin.
Missing/wrong pins, partial replay and stale receipt errors are refused.
Seven new CPU groups plus21 retained groups pass, including the actual prior
reference. Worker/container/harness behavior and execution budgets are
unchanged; this CPU/source result does not count as a new live qualification.


## HC qualified production checkpoint

The SMALL+HPA profile is now selected and qualified: runtime source
`6a9d326bc2dbf5e52d28d6a436cabd4428495e70`, native ELF
`f78908ac11dcafd5f9c3579fc3f30bcd973df15c9ff0fda8a90dafd7d3dedc8d`,
resolved config `24a11209df5557c685870457b2e017285ca03f15214db528f15b02f22b765276`.
Only the two opt-in HC flags are added to the qualified R2 profile. The
model, mixed quants, full 10240 expert residency, INT8 KV, capacity 350000,
PP4 ownership and pipe512 remain fixed. Generic defaults remain off.

The [live AgentOps receipt](../../bench/qwen4_frontier/receipts/hc-agentops.json)
closes eight successful live tasks and 28 exact frozen replay requests.
All live application trajectories and final artifacts match the retained R2
reference. Total TTCR is 602.128540→604.069733 s, **0.322% slower**; no live TTCR
gain is claimed. Exact replay PP is 1438.096315→1448.248109, **+0.706%**;
TG is 70.218920→70.252597, **+0.048%**. MTP counts stay 7888/15315
(51.505%). Actual renderer witnesses, original C-live/D-executed package,
owned cleanup and authenticated R2 recovery were independently reclosed.

The [selected production receipt](../../bench/qwen4_frontier/receipts/hc-production.json)
records guarded selection and another eight HTTP requests, real vision and
actual 1024-token decode. Both cold 32K requests yield 2403.2/2521.0 PP;
both cold 64K requests yield 2824.8/2822.2 PP. The 1024-token decode is 69.5 t/s
versus isolated HC 69.4 t/s. Inputs, outputs, usage and draft counters match.
These are reproduction measurements of the same HC candidate, not another
optimization increment. All 82 release checksum entries and the actual
healthy, loaded, authenticated, idle selected instance were rechecked.

The accepted incremental prefill evidence remains the balanced native85
comparison: weighted 32K **+1.384%**, 64K **+1.140%** versus R2. Production-cache0
long16 gives 131K **+0.779%**, 349K **+0.358%**, and fresh AgentOps 2432
**+1.280%**. Cache4 append fresh 1462/reused 970 is a different measured
case. Startup scanning still costs time: long16 median penalty 356.228ms;
the native85 first-use eight-token TG outlier remains recorded. No startup
or decode cost is hidden in the prefill claim.

The actual qualified HC recovery lease is materialized from the reviewed
contract. Subsequent hardware work must bind this selected HC identity;
the former R2 recovery lease is retained as historical evidence.

The research queue at this HC checkpoint is superseded by the final milestone
below. Its proposed hardware falsifiers were the frozen 18-request HC
pipe512/192/128 matrix and the 24-request MTP callback scheduling matrix.
QSA streaming top-k has no measured gain yet: its first build failed an
inappropriate executable-size heuristic; the corrected build linked but
failed strict containing-code-object identity. All 26 original kernel bodies,
descriptors and resource fields match; raw objects differ. Compiler CUID
symbol/hash-table attribution and a reproducible compiler-supported build
remain separate work. No failed build has been admitted to GPU timing.

The final milestone below replaces the open research direction. Distinct
historical windows are not multiplied into a directly measured cumulative gain.

## Final combined milestone — source integration and bounded scope

Published integration source:
[`f7b51137a13adf3c8f0203f83111ac3c10702c7b`](https://github.com/0FL01/GCNStrata/commit/f7b51137a13adf3c8f0203f83111ac3c10702c7b).
The same source tree contains the HC SMALL row admission and weights-only HPA,
asynchronous MTP prefill scheduling, and cooperative QSA prefill selection.
Their controls remain independent:

- HC uses `STRATA_Q4_HC_SMALL_ROWS` and `STRATA_Q4_HC_HPA_WEIGHTS`.
- `STRATA_QWEN4_MTP_PREFILL_PIPE=2` selects asynchronous snapshot scheduling.
- `STRATA_QSA_TOPK_PREFILL_COOP=1` requests cooperative prefill selection.

Leaving these controls unset keeps each feature off. Existing admission and
fallback paths remain in the source; integration does not enable them globally
or select an installed profile. See the [HC row gate](../../src/prefill/hc_qwen4_rows.hpp),
[HPA admission](../../src/prefill/hc_qwen4_hpa_state.hpp),
[MTP scheduler](../../include/strata/program/mtp_prefill_schedule.hpp) and
[QSA admission](../../include/strata/kernels/qsa_topk_prefill.hpp).

The final scope is combined qualification, selection of the best qualified
configuration, production closure and cleanup under the existing release
contract. Correctness, state/STOP behavior, decode, context capacity and expert
residency remain requirements. New research directions are deferred; the original
throughput aspirations do not determine completion.

This source entry adds no measurement or production-qualification claim.
Installation evidence and the final operational decision remain separate from
source publication and are recorded in the private owner journal.
