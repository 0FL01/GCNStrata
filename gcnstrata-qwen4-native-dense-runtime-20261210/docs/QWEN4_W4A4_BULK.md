# Complete W4A4 bulk weight reuse

## R11 implementation and measured result

Source `6262854852d43f5df51b69e7a0dbcabc302f3bc5` adds explicit four-row
LDS consumers for both GU and down. The original entries remain available.
The numerical target remains `qwen4-expert-affine-w4a4-midpoint-v1`; native
DOT8 integer dots, affine FP32 operations and the per-row reduction are retained.
GU uses eight output-row warps per CTA and down uses sixteen. Four activation
rows share each retained weight tile, with uniform barriers and explicit tails.

Four parallel device-local shards pass the same independent GU/down/A4/combine
oracles, graph replay, tail canaries and reset checks. Actual T512/198-expert
complete time is3.762 ms versus4.480 ms for paired selected MMQ. The retained
v1 result was4.238 ms in a different frozen run; this is not a direct
v1/bulk4 paired trial. Root review rehashes eight raw files and independently
recomputes all eight complete-operator timing comparisons.

T2/T3 bulk4 time76.701/84.235 us is worse than retained v1 narrow timing
64.464/76.824 us. A runtime candidate therefore keeps narrow v1 and first
evaluates bulk4 only in prefill. Hot repeated-route T4096 improves from
retained39.924 to27.367 ms but remains slower than paired MMQ18.402 ms. The
original all-shape cost gate stays negative. Component speed does not qualify
64K model cost, state/capacity or real AgentOps quality.

[Hardware receipt](../bench/qwen4_decode/receipts/20261210-w4a4-bulk4-r11.json).
