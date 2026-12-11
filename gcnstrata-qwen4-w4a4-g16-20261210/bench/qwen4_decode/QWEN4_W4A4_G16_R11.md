# W4A4 per16 component — R11/047

The candidate is `qwen4-expert-affine-w4a4-g16-midpoint-v2`, source
`aac72694580233bd46635c5cacab76fae54114fa`, ELF SHA-256
`1d5e6237ebfcccbc24b007aab7b4acb3d9c1f0ad393dc7e9f00010464d482a3e`.
It retains the original W4 weight payload and native DOT8, but independently
quantizes each 16-value activation group in both GU and Down. Its own FP32
partial ordering is explicit. The profile includes its own bulk4 dataflow.

All four GPU child probes exited zero and passed the independent host oracle,
full GU/SwiGLU/Down/combine, poison guards, capture and repeated A/B/A checks.
The original worker returned **1** because the frozen Python parser still
expected the per32 activation extent. Its failed receipt remains immutable.
`recompute_w4a4_g16.py` reuses that exact parser with only the per16 byte-count
formula corrected: input rows 1408 -> 1792 bytes, hidden rows 352 -> 448 bytes.
This separate CPU closure is not another hardware execution or a retroactive
change of the original job result.

## Paired complete-operator measurements

Times include activation preparation, grouped plans, GU, SwiGLU, hidden
quantization, Down and combine. Each pair is measured on its own GPU; rates
are not summed and four concurrent component probes are not a clean runtime
single-stream measurement.

- T1: selected 77.830 us -> candidate 72.379 us.
- T2: selected 119.608 us -> candidate 67.205 us, ratio 0.561880.
- T3: selected 161.347 us -> candidate 81.701 us, ratio 0.506371.
- T4: selected 201.952 us -> candidate 95.685 us.
- T8: selected 366.648 us -> candidate 155.251 us.
- Repeated-capture T64: production bucket MMQ 0.597072 ms -> 0.767744 ms.
- Repeated-capture hot-expert T4096: MMQ 18.350184 ms -> 34.373648 ms.
- Actual captured T512 / 198 experts: MMQ 4.509577 ms -> 4.723265 ms,
  **+4.74%**. The common combine scaffold is synthetic; original activation
  and route data are actual prefill captures.

Narrow T2/T3 and the T1 bound pass. Actual T512 and synthetic bulk screens
fail, so **all-screen positive is false**. Tensor NRMSE is descriptive and is
not a task-quality gate. Coverage is 76,890,112 GU words, 153,780,224 Down
words, 19,222,528 combine words, 50,770,944 prepared-image bytes and
3,245,106,176 checked bytes in total.

The next experiment is a distinct whole-model G16 profile with G16 arithmetic
in every affected decode, verifier and prefill call. It must pass its own
state/rollback checks and unchanged real AgentOps tasks; the per32 runtime's
6/8 quality failure does not qualify G16 or prohibit testing it. Actual 64K
cost and supported 350K capacity remain explicit gates. There is no runtime,
quality, capacity or promotion claim in this component receipt.

The [machine-readable receipt](receipts/w4a4-g16-r11-component.json) retains
all paired samples, phase diagnostics, exact original and recomputed hashes,
negative screens and source-review binding. Private access details and raw
model/request artifacts are outside Git.

## Explicit runtime opt-in

`STRATA_Q4_W4A4=g16` selects the complete per16 profile. `0` keeps the
original runtime and `1` keeps the separately identified per32 W4A4 profile.
The affine W4A8 GU control remains mutually exclusive. Process-immutable
resolution selects preparation, GU, SwiGLU and Down together, with the same
per16 arithmetic in ordinary T1, speculative verification and prefill.
Only prefill slices of at least16 tokens use the per16 bulk4 entry; shorter
slices and verifier groups use its narrow entry. No call under the G16
identity uses per32 activation quantization.

Packed resident weights are byte-identical to per32 W4A4, with the same
2,818,572,288 additional bytes across the four owners and the same complete
replacement-bank readback. The input scratch grows to 1792 bytes per token
and hidden scratch to448 bytes per expert entry, each allocation rounded to
256 bytes. Both remain within the admitted native Q8_1 arenas. The distinct
math identity participates in native session fingerprints and bank witnesses.
CPU cache/profile checks cover default, affine Dot4/Dot8, per32 and per16
modes, including malformed/conflicting controls, full packed payloads,
scratch bounds, owner inventories and incomplete/corrupt-bank refusals.
These are source and CPU storage checks; whole-model hardware gates remain
separate from the component evidence above.

The subsequent [R12 whole-runtime native gates](QWEN4_W4A4_G16_R12.md)
pass own state/rollback and actual 350K capacity, but fail the declared
complete 64K prefill cost bound. They do not qualify real AgentOps quality.
