# Agnes A1: BF16 to SQ3-G8-A1S1 on gfx906

This **text** target has independent state for 56 logical layers and one copy
of each of the 48 physical banks. Never put model files, prompt traces or live
credentials in Git. For the decision record and limits see the
[goal](../../docs/goals/2027-01-02-agnes.md). The pack is for GCNStrata, not
GGUF or Shifter runtime bytes. No upstream checkpoint code runs at load time.

## Inputs and preparation

Use a new private experiment on `amude` and a **fresh** SATA SSD destination
under `/home/radneon/models`. Keep at least 40 GiB spare on that filesystem.
The original is `/mnt/data-hdd/models/agnes-3.1-pro-bf16` (139 safetensors).
Draft: `Dyluhn/Agnes-3.1-Pro-DFlash2` HF revision
`192efa07c2bf435f97929196131a57e446f7c0c6` (`config.json` and `model.safetensors`),
placed in the experiment's `scratch/draft`. The example paths correspond to
experiment `agnes-a1`, not authorization to overwrite any artifact. From the
experiment root, with the files in this directory installed in `scratch/prep`,
use an isolated CPU Python with NumPy, CPU PyTorch, Jinja2 and tokenizers.
The first run used NumPy 2.3.5 / torch 2.16.0+cpu, AVX2/FMA, 16 physical cores.

```sh
src=/mnt/data-hdd/models/agnes-3.1-pro-bf16
out=/home/radneon/models/agnes-a1
mkdir -m 700 "$out"
g++ -std=c++17 -O3 -mavx2 -mfma -fno-math-errno -fopenmp -fPIC -shared \
    scratch/prep/fit.cpp -o scratch/prep/u3cpu.so
python3 -B scratch/prep/aliases.py "$src" evidence/aliases.json
python3 -B scratch/prep/ple.py "$src" "$out" > evidence/ple.log
python3 -B scratch/prep/ple_probe.py gather "$src" scratch/rows.npz
python3 -B scratch/prep/ple_probe.py compare "$out/ple.bin" scratch/rows.npz
```

Run the executable `scratch/prep/convert` as a single `stratactl lab run` job
with this working directory and the foreground `ops/lab-owner`. Allow for
rotational-disk bandwidth, **not** just the CPU fitter time. Inspect the first
and last completed layers and `evidence/reference/`. Do not overlap multiple
large cold mmap readers on this HDD. PLE and aliases do not require GPUs.
`lattices.py "$src" 0 20 55` is a small, independent distortion diagnostic.

After all three producers succeed, run `python3 -B scratch/prep/seal.py "$out" evidence`
exactly once. Alternatively append `--stream` during conversion: the sealer
processes new indices on close, measures the packed planes and holds read leases
until publication. It writes `evidence/storage.jsonl` and does not grant release
approval. Do not start a second sealer. This freezes `recipe.json`, every file and the BLAKE3 manifest.
The guard verifies all model bytes under live read leases before admission;
no stat-only identity and no fallback to another hash. A locally produced BLAKE3
inventory is not a claim about a comparison to all upstream LFS objects.

## Layout

* `embed.bin`: raw BF16 `[248320,2560]`. `ple.bin`: 35 signed little-endian
  int64s (three multipliers, sixteen head sizes, sixteen offsets), then 128 ×
  2500012 rows, five `(int8[32],FP16)` groups each. Expose both through
  read-only mappings; require `--lock-host` in production. The PLE convolution
  lives in block 1 (zero based), with an independent dilation-three history.
* `layerNN`, `head` and `draft` use `.bin` plus ASCII `.idx` lines
  `key bits rows columns offset length`, aligned to 256 bytes. Vec32s are
  expanded exactly, no implicit norm bias. Routers, block injection, delta
  rates and shared gates are BF16. Dense Q8 is all signed byte rows followed
  by all FP32 scales (one per 64 columns). The drafter uses its BF16 source,
  Q8 projections and **full** target head, not an approximate selector.
* Routed rows: little-endian planes documented in `src/agnes/moe.hpp`, BF16
  output scales. Each `.transform` entry records its rotation size in `bits`
  and explicit signed multipliers. Before the natural-order normalized block
  Hadamard, divide weights by these factors and multiply activations by them.
  Identity is legal. No padding of 640 to 1024 and no rotation through SiLU.
  All three logical visits contribute to calibration of the four reused banks.
* Reference arithmetic is FP32 on the original BF16 words. `oracle_cases.json`
  contains synthetic calibration and held-out data, not client captures. Its
  short sequences always fit the dense portion of QSA. Score the test positions
  with full-vocabulary KL, top-1 and ΔNLL separately from free task completion.

## Hardware checks

Build from a GCNStrata worktree using `tools/lab/push-build agnes-dev --agnes --probes`.
Under the guarded lab lease, use the built `src/tools/agnes/components STEM` with
the experiment as cwd. Run `scratch/py/bin/python -IB .../src/tools/agnes/bench.py`
with `--reference evidence/reference --check --profile --variants --out evidence/NAME.jsonl`.
Use `--length 8192 --generate 256 --drafts 0 3 5 7` for a matched draw comparison.
An in-process test of nine accepted-prefix boundaries compares canonical states
and terminal logits, not abandoned scratch. All diagnostic requests cap prompt
plus generation at 128000, even with 500000 allocated. The guarded-only
`lab_api.py` uses a private Unix socket, nonce and 128000 admission ceiling for
OpenCode Solo. `--diagnostics` is never a service switch. The release build must
be clean, without `--probes`, with independent qualification of its exact ELF.
