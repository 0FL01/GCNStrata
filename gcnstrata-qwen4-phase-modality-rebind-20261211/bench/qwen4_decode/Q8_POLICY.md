# Qwen4 native Q8 dispatch experiment

`STRATA_Q4_Q8_POLICY=1` selects measured wave64 row-reuse and activation-LDS
variants for full native Q8 matrices on a Qwen4 gfx906 build. The default is
off. It changes neither the Q8 weight bytes nor activation quantization: every
output row retains its original lane/K assignment, FP32 expression and XOR64
reduction. The existing explicit component API supplies the kernels.

The selector admits measured full shapes at T1–T8. It uses R2 with LDS for
K4096→2048 at T1/T2 and R2 global at T3–T8. K512→2048 uses R2 global at T2–T5
and R1 LDS at T6–T8. K2048→4096 uses R2 global at T2/T3 and R2 LDS at T4–T8;
K2048→8192 uses R2 global at T2 and R2 LDS at T3–T8. K2048→512 uses R1 LDS at
T2–T8. The K2048→248320 head uses R1 LDS at T1 and R2 LDS at T2–T8. Other
shapes and depths retain the old dispatch. Small noisy T1 component gains are
not selected. At K2048→8192/T5 the LDS/global difference is below1%; LDS is
retained consistently with nearby widths rather than encoding that noise.

Packed-weight dispatch runs first. Explicit `STRATA_MMVQ_WAVE=0`, global
`STRATA_MMVQ_WAVE_LDS=1`, non-exact multi-column mode, an unsupported device or
an unaligned LDS activation retain the existing path. The distributed
quarter-row API and MMQ/prefill operators are unchanged. A native T1 head call
at the prompt/decode boundary can use the head rule; this experiment does not
claim zero prefill latency impact. No allocations or new synchronization are
introduced. A single activation marker is emitted after the first admitted
launch.

## Evidence and limits

[q8-policy-component.json](receipts/q8-policy-component.json) pins the source,
probe ELF, configuration, raw log hashes and selected timing rules. The probe
used the current target's actual dense, shared and head weights on layer0 and
layer3. Its activation fixture is captured MoE X, tiled across K/T; these are
component measurements, not actual intermediate attention activations or
end-to-end model results.

All six R1/R2/R4 × global/LDS variants passed 720 arithmetic cases and
114,130,944 full-word comparisons across T1–T8, including odd disjoint row
shards, padded output stride, eager and graph outputs, inactive tails and
weight/input guards. Timing uses warm 16-kernel graphs and two ABBA repeats.
Measured selected component ratios range from about1.09× for narrow T2
projections to about8.90× for the K512/T2 shared-down projection. These ratios
must not be summed or described as engine speedups.

[q8-policy-allwidth-component.json](receipts/q8-policy-allwidth-component.json)
adds actual T3/T5/T6/T7 timing with the same six arithmetic variants, actual
target matrices and captured MoE fixture. The repeated 720-case GPU closure
again compared114,130,944 words. All selected intermediate rules have measured
gains; the K512 shared-down change at T5→T6 is a measured dispatch cliff.

The preceding T1/T2/T4/T8 policy also passed a same-ELF fixed-depth screen on
two actual AgentOps requests:256 emitted IDs, A159/O288 and98 windows matched
exactly; TG63.3930→73.5738t/s, verifier36.9671→31.2606ms/window. This is a
bounded screen for that preceding policy, not a full-workload or new-policy
qualification. Full AgentOps, state and production gates remain separate.

The host `qwen4_q8_policy_test` checks shape/depth admission, LDS capacity and
the measured T-dependent choice changes. This is separate from the GPU
arithmetic evidence. Runtime same-ELF off/on raw IDs, committed state,
STOP/reset/reuse, actual AgentOps pooled TG/TTCR and prefill gates remain
required before production enablement. The first comparison should keep
distributed dense peers disabled so their transfer/setup cost cannot obscure
this operator change.
