# T1/T2-THINK inference speed, CPU research line

Branch `research/d12-think-cpu`, base `19318231` (d12-release2). Local commits only. No GPU, no deployment, D12 trees untouched.
**Everything here is a CPU measurement or a model prediction. Nothing is a confirmed MI50 speedup.**

## Position
- Receipts (`baseline.py`): every arm pays ~4.05 ms per accepted and ~9.7 ms per rejected ID; rejections are ~59% of decode, decode is 82-88% of wall.
- T2's second expert query is ~6 us/ID (D11 paid control), 0.1%. Not a lever.
- `sim.py` + `fit.py`: fluid model fitted to D5-D8 timings, mean error 1.9%. Held out: stage-2 split optimum reproduced.
- `arch.py`, `flow.py`: routed MoE on another card (XR), memory neutral: about -5..-9% decode; barrier-free pipeline about -2..-3%; together about -9%.
- `prefill.py`: checkpoint-grid replay is 0.2-1.1% of wall. Closed.
- `tiles.py`: 16-row tiles for warm suffixes <=192 save ~18-34% of such a call, ~0.4% of wall.

## Next
1. Certified one-round-trip draw (exact IDs). 2. XR patch, compile for gfx906. 3. Symbolic replay of the real host code on a mock HIP runtime. 4. Combined estimate and GPU plan.

## Reproduce
`python3 -B tools/think_cpu/{baseline,calibrate,arch,flow,prefill,tiles}.py`; compiler: `~/ai/strata-attic/think-cpu-toolchain/hipcheck.sh`.
