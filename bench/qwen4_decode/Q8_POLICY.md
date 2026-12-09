# Qwen4 native Q8 dispatch experiment

`STRATA_Q4_Q8_POLICY=1` selects measured wave64 row-reuse and activation-LDS
variants for full native Q8 matrices on a Qwen4 gfx906 build. The default is
off. It changes neither the Q8 weight bytes nor activation quantization: every
output row retains its original lane/K assignment, FP32 expression and XOR64
reduction. The existing explicit component API supplies the kernels.

The selector admits only T1, T2, T4 and T8. It uses R2 with LDS for K4096→2048
at T1/T2, and R2 with global activation loads at T4/T8. K512→2048 uses R2 global
at T2/T4 and R1 LDS at T8. K2048→4096/8192 uses R2 global at T2 and R2 LDS at
T4/T8. K2048→512 uses R1 LDS at T2/T4/T8. The K2048→248320 head uses R1 LDS at
T1 and R2 LDS at T2/T4/T8. All other shapes and depths retain the old dispatch.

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
must not be summed or described as engine speedups. Intermediate T3/T5/T6/T7
remain stock because they have no timing evidence.

The host `qwen4_q8_policy_test` checks shape/depth admission, LDS capacity and
the measured T-dependent choice changes. This is separate from the GPU
arithmetic evidence. Runtime same-ELF off/on raw IDs, committed state,
STOP/reset/reuse, actual AgentOps pooled TG/TTCR and prefill gates remain
required before production enablement. The first comparison should keep
distributed dense peers disabled so their transfer/setup cost cannot obscure
this operator change.
