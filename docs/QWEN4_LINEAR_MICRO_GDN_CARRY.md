# Linear MICRO GDN carry

`STRATA_Q4_MICRO_GDN_CARRY=1` is an optional, default-off GDN dataflow for
the admitted Qwen4 MICRO2/MICRO4 pipeline. It preserves native linear QSA,
the existing accepted-prefix commit, and the original T1/T2/T3 dispatch.
It requires the exact value `0` or `1` and an admitted MICRO pipeline.

Each owned GDN layer has one recurrent checkpoint. Group zero starts from
canonical state. Later groups resume this checkpoint; the final group skips
the checkpoint write. Canonical state and convolution history stay read-only
through verification. A fresh window always starts from canonical state, so
the checkpoint does not belong to session export, restore, reset, or commit.
The production PP4 split owns 8/7/8/7 GDN layers, requiring 16/14/16/14 MiB
of additional scratch (60 MiB total). Checkpoints are allocated with the
verifier arena and are released with it.

The recurrence retains the existing arithmetic and fused Q8_1 image. The
new kernel specialization processes only the current group, while the
original specialization remains the default. At T8/MICRO4 the recurrence
count falls from 20 to 8 per layer. This operation count is not a measured
runtime speedup: checkpoint writes and reads must also be paid.

`STRATA_QWEN4_MICRO_GDN_PROBE=ON` builds
`qwen4_micro_gdn_carry_probe`. Its device gate compares outputs, all local
Q8_1 bytes, and checkpoints against native full-window output and native
accepted-prefix state. It interleaves three distinct layers over A/B/A
payloads, widths 2–8, both group limits, fused and standalone quantization,
future-input poisoning, canonical-state immutability, and allocation guards.
The timing section measures convolution, recurrence, and quantization in
matched GPU graphs; projections and PP communication remain outside it.

R11 component hardware gate passed 84 cases and 168 groups, checking
2,382,815,232 bytes. Fused convolution/recurrence/Q8_1 graph medians for three
layers changed from 141.452 to 126.103 microseconds at T4, 247.543 to 193.458
at T6, and 370.335 to 260.926 at T8. These are component savings of 10.85%,
21.85%, and 29.54%; they do not include projections or communication.
See `bench/qwen4_decode/receipts/20261210-linear-micro-gdn-carry-r11.json`.

Model timing and qualification are pending. Promotion requires matched real
AgentOps timing, the full lifecycle/state gate, and preservation of the
supported 350K capacity. The named qualification transition adds only the
carry control to an already selected MICRO2/MICRO4 profile. Its actual-T1
state reference removes drafter and MICRO controls; forced-B8 rejection
retains carry to exercise speculative state disposal. The native prefix
path is the baseline; the owner's quality and deterministic numerical-profile
policy remains controlling.
