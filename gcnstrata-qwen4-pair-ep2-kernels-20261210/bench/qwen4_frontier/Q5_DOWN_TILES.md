# Q5 down J64 tile falsifier

Status: source prototype; HIP/ISA, actual device parity and timings are pending.
There is no serving flag or runtime integration.

R12 actual ALL dispatch uses I128/J64, 512 threads and 46,416 dynamic LDS bytes
for Q5_K down. The retained code object reports 115 VGPRs and no private bytes.
LDS alone allows one such group per 64-KiB CU. This is a resource constraint,
not measured achieved occupancy. At 64K, J64 accounts for about 85% of the
Q5-down padded row work on owners 0/1/2. Q6 down already uses I64/256 threads
and is not part of this experiment. The earlier Q4 GU I64 failure does not
measure this format, shape or bucketed schedule.

Three explicit targets preserve the same complete-chain probe and actual
gathered full-word reference:

- `qwen4_mmq_q5down_control_probe`: original I128/512.
- `qwen4_mmq_q5down_i64w4_probe`: I64/256.
- `qwen4_mmq_q5down_i64w8_probe`: I64/512.

Only the unique non-fallback Q5_K/J64 config entry changes. Original pinned
load, dot and process-tile headers remain byte-identical. The bucket selector
still prices J64 at the original I128/512 LDS cost, so the J distribution stays
fixed. The smaller I doubles the output-row tiles; retaining eight waves may
reduce per-thread accumulator demand, while four waves may retain similar
register pressure. Both are hypotheses until static compilation and timings.

The targets admit only actual Q4_K/Q5_K or IQ4_XS/Q5_K shapes, resident
bucketed execution, and reject Q5 GU and unrelated experimental switches.
All Q4/IQ4 GU configs, Q5 widths other than64, routing, accumulation order,
quantization, input readbacks and poisoned-output checks remain unchanged.
The existing exact guarded GU/down reference is mandatory. Use fixed full-order
actual captures, matched ABBA fresh processes, prefix/tail guards, actual J64
dispatch counts and clean event timings. Compare complete chains against this
matched bucket control, not only the older rectangular baseline.

LDS/register changes do not establish a gain. Retain negative results and
consider the extra CTA count, repeated activation loads and instruction count.
Any positive component result still needs native state, STOP/reuse, short/long
decode and live AgentOps qualification before production selection.
