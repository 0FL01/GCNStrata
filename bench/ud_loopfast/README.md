# UD LoopFast discriminators (gfx906)

These probes separate independent runtime changes from checkpoint quality.
They do not change the original GGUF or add a production default.

## CPU expert roles

Build the opt-in `ud_cpu_role_probe` target with
`-DSTRATA_UD_CPU_ROLE_PROBE=ON`. It links the same
`strata_kernels_cpu` used by the engine. For a CPU-only build, retain
`STRATA_NATIVE_EXPERTS=ON`, point `STRATA_GGML_DIR` to the pinned
GGML checkout, and disable CUDA/HIP. No GGML download is required.

Example invocation:

~~~sh
./ud_cpu_role_probe --arm both --experts 32 --threads 16 --reps 4
~~~

The paired probe compares contiguous copied blobs with independent read-only
gate/up/down mappings, including a null blob pointer. W1/W2 and four groups of
eight rows are checked by full output memcmp. `--roles DIR --pair GU:DOWN
--experts 1` reads original `gate.bin`, `up.bin`, `down.bin` extracts.
The JSONL includes output hashes, copied bytes, phase times and page faults.
Synthetic random blocks have finite scales; they are not a quality checkpoint.

In the LOOP engine, `STRATA_LOOP_CPU_ROLE_VIEW_IQ=1` extends the existing
`STRATA_LOOP_CPU_ROLE_VIEW=1` path to admitted IQ3_XXS/IQ2_S/IQ4_XS gate/up
and IQ4_NL/Q5_0/Q2_0 down formats. Scale-tail formats are excluded.
Original row kernels, activation quantization and FP32 arithmetic remain
unchanged. Immutable source pointers remain alive through synchronous pool
dispatch. Default-off admission falls back to the original blob path.

MI50 AVX2 qualification on 2026-12-03: 84 paired component cases passed,
including real mixed formats, cross-shard layer38 and legacy Q4.
Whole-model C0/C1/C1/C0 used identical UD+slider weights, placement and ELF:
tokens, finish, resume and MTP accepted/offered matched in all four arms.
The 725-token C04 response had mean TG25.742s →17.625s; it remained incorrect
on two frozen edge cases, so this is an exact runtime result, not tests-pass
success. Correct append32 lookup wall3.684s →3.061s.

## Q5_0 prefill MMQ

Use `STRATA_HIP_GFX906=ON`, `STRATA_ORCA_Q4KS_MMQ=ON` and
`STRATA_UD_Q5_MMQ_PROBE=ON` to build `ud_q5_mmq_probe`.
On gfx906 the compiled Q5 instance additionally requires
`STRATA_Q5_0_MMQ=1`; it remains disabled otherwise.

~~~sh
STRATA_Q5_0_MMQ=0 ./ud_q5_mmq_probe --support-only
STRATA_Q5_0_MMQ=1 ./ud_q5_mmq_probe --device 0 --screen-only
STRATA_Q5_0_MMQ=1 ./ud_q5_mmq_probe --device 0 --experts 16   --rows 1 --rows 8 --rows 80 --reps 9
~~~

This path is numerical relative to dequant→FP16 GEMM. The probe distinguishes
same-activation-code FP64 oracle error from activation quantization error.
It checks empty experts, zero blocks, native K640 down and finite outputs.
It does not enable direct-resident UD pointer tables.

A same-ELF Q0/Q1/Q1/Q0 model discriminator with CPU role views enabled in
both arms measured PP6144 mean21.082s →17.783s and correct append32 PP2.635s
→1.784s. I01/I06 output tokens matched; C04 output lengths differed and both
policies failed the same two cases. Cache slots remained15887, direct0/48.
Do not infer a pure decode gain from a shorter numerical response.

## Reproducing the qualification

The existing `dequant_wide_parity --bench` target passed 360 bitwise cases
on gfx906. `STRATA_DEQUANT_WIDE=1` then passed W0/W1/W1/W0 with identical
output tokens, finish, resume and MTP accepted/offered on the UD+slider model.
Mean PP241 was 3.559s →2.933s; PP6144 17.775s →17.018s;
cached append32 PP1.785s →1.164s and correct lookup wall2.216s →1.595s.
This existing fast path changes neither checkpoint bytes nor HBM allocation.
`analyze_wide_abba.py RUN --out RESULT.json` requires the complete frozen
sequence and component qualification before summarizing its measurements.

- `analyze_cpu_abba.py` validates exact output/protocol fields before reporting
  component/runtime timings.
- `analyze_mmq_abba.py` treats Q5 comparisons as numerical and separates prompt
  and generation latency.
- `check_c04.py` pins the pre-existing43-case oracle; it reports one-shot
  requirement success separately from AgentOps.
- `prepare_long_context.py` freezes retrieval fixtures at10K/64K/128K/256K;
  these are context tests, not broad coding quality scores.
- `prepare_pack.py` and `native_screen.py` preserve explicit source provenance
  and original routed expert bytes.

The goal document at
`docs/goals/2026-12-03-ud-loopfast-t2.md` records the running baseline,
checkpoint pins, receipts and promotion gates. Raw research artifacts live
under `artifacts/ud-loopfast-20261203` on nc-lab; they are not automatically
staged into Git. A passing component probe alone never authorizes a quality
claim or checkpoint promotion.


## Signed Q6 dense W2

The gfx906 serving opt-in `STRATA_GFX906_Q6_DENSE=1` reuses signed
Q6 unpacking across two verifier tokens. For K2560/N6144,10240,12288 it
uses two weight rows per wave; K2560/N512,640 and K6144/N2560 retain one.
W1, other widths/shapes, head/Inkling, LDS and non-gfx906 paths retain
their existing dispatch. Original weights, FP32 expression boundaries,
K loop and XOR reduction remain unchanged. There is no extra workspace.

Build `ud_q6_dense_probe` with `STRATA_HIP_GFX906=ON` and
`STRATA_UD_Q6_DENSE_PROBE=ON`, retaining the qualified baseline flags.
The probe target is excluded from the default build. Prepare immutable
actual-weight extracts outside the original checkpoint directory:

~~~sh
python3 bench/ud_loopfast/q6_fixture.py --weights ORIGINAL_UD_DIRECTORY --out NEW_FIXTURE
python3 bench/ud_loopfast/q6_fixture.py --verify NEW_FIXTURE
python3 bench/ud_loopfast/q6_probe.py --binary BUILD/ud_q6_dense_probe --fixture NEW_FIXTURE --out NEW_RESULTS --device 0 --runtime-dense 1 --signed-arms
~~~

`q6_fixture_plan.json` pins 24 real matrices and their bounded GGUF ranges,
source header hashes and payload hashes (302,131,200 bytes total).
The original files are read-only. Default inputs are deterministic
synthetic finite FP32 values quantized once to Q8_1, not captured model
activations. N/N-1/N-3, W1/W2, canaries, input immutability, independent W1
columns and changed-input graph replay are checked. `--captured-q8-dir`
can supply separately captured Q8 inputs; preserve their provenance.
Component measurements use rotating weight copies larger than L2.

On MI50 owners0/2, all 1728 strict and 1168 graph checks passed per run.
The broad X/R1 candidate regressed W2 by1.28–2.05x and was rejected.
The selected signed policy reduced component graph time by roughly10–16%;
this does not imply the same model gain.

Same-ELF D0/D1/D1/D0 qualification on UD+slider had identical token,
finish, resume, MTP and frozen-input fields, plus unchanged15887 slots
and CPU expert workload. The493-token C04 TG median was11.73865s →
11.32840s (−3.495%,41.998→43.519tok/s). The same response still failed
two one-shot requirements; this is not an AgentOps success score.
Prefill/TTFT did not improve materially. A separate diagnostic H0/H1/H2
run matched committed LOOP/GDN/PLE/index/KV/MTP state. Diagnostic wall
times are excluded from performance results.

`analyze_q6_abba.py RUN --reference I1_REQUESTS --state-run STATE_RUN
--out RESULT.json` requires the frozen ABBA, direct-state and same-work
gates before summarizing model timings. Real repository tests-pass
qualification is recorded separately in the goal document.
