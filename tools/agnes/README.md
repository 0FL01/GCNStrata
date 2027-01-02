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
with `--reference evidence/reference --check --profile --sparse --out evidence/NAME.jsonl`.
Use `--length 8192 --generate 256 --drafts 0 3 5 7` for a matched draw comparison.
An in-process test of nine accepted-prefix boundaries compares canonical states
and terminal logits, not abandoned scratch. All diagnostic requests cap prompt
plus generation at 128000, even with 500000 allocated. The guarded-only
`lab_api.py` uses a private Unix socket, nonce and 128000 admission ceiling for
OpenCode Solo. `--diagnostics` is never a service switch. The release build must
be clean, without `--probes`, with independent qualification of its exact ELF.

## A2: conditional DFlash2

A1's full unary head is a **control**, not the complete drafter. Add the three
original BF16 selector matrices after sealing A1, with the original Dyluhn
checkpoint and the A1 manifest digest returned by the sealer:

```sh
scratch/py/bin/python -B scratch/prep/selector.py /home/radneon/models/agnes-a1 \
    /home/radneon/models/agnes-a2 scratch/draft "$a1_manifest_blake3"
```

This creates a different versioned directory on SATA SSD with its own manifest.
Unchanged files share immutable inodes; no duplicated bank scans and no HDD
inputs. Verify the selected version in full under read leases before release. Never modify
hard-linked weights. A3 (mixed SQ3/SQ4, below) is the selected target; A2 is
its control. The conditional
walk starts from the actual anchor, and at each step augments its 16 highest
unary scores with a rank-256 predecessor/projection/successor product. Only
the target sampler decides which IDs to emit.

## Additional assistant-only holdout

`panel.py` constructs twelve separate bilingual xhigh conversations, including
15 deterministic tool invocations. Each synthetic turn goes through the same
pinned template; score the next token only inside the assistant spans (not
system, template, user text or tool replies). `panel_ref.py prepare` gathers
sparse original BF16 PLE rows into the lab's private SATA scratch; the CPU
reference checks every address independently. Run `panel_ref.py reference`
with the experiment CPU Python under `lab run` before `bench.py --reference
evidence/panel ...`. The reference needs the original BF16 HDD, not the
running service. Neither prompts nor assistant completions enter calibration.
The conditional observations within a turn are not independent trials.

## A3 mixed bank experiment

Use the A2 manifest pinned by `mixed.py`. Build the same CPU extension with
both `fit.cpp` **and** `rank.cpp`, then run `fit.py`, `mixed_test.py` and
`oracle_test.py`. Place the tracked inputs (including `src/agnes/gdn.hip`,
`serve/agnes` and `tools/agnes`) under the experiment's `scratch/mixed` with
that extension beside `fit.py`. Gather additional sparse rows with
`ple_probe.gather(src,Path('scratch/sparse-cal.npz'),calibration.cases(chat))`
where `chat` uses A2's tokenizer. The `panel-run` job performs the original
FP32 reference and A3 production of candidate files in a **single** logical
layer pass instead of loading the checkpoint twice. `evidence/panel/` contains
per-projection losses, the frozen A3 manifest ID and the BF16 logits. `bench.py
--reference evidence/panel` replays each held-out prompt from empty state.
`panel_stats.py a2.jsonl a3.jsonl` compares the two against that same source.

A bank with bits=4 stores three planes, states and scales as usual, followed
by 512 signed int32 slots: −1 retains SQ3; other slots index dense fourth
planes `[hot,rows,in/32]`. For SQ4 expert rows the four planes' high and low
nibbles carry consecutive signed bases for `[8j:8j+4]` and `[8j+4:8j+8]`.
Same A1S1 semantics. Unchanged files such as PLE and the drafter are immutable
hard links, not extra copies. Never modify a sealed pack in place.


Use the sealed author sampler (T=1, top-k 20 then top-p .95). Record the
full-vocabulary teacher-forced loss, plus `sampling_tv` on that distribution
**after** masking padding and applying the filters. For a finite distribution
the latter is 1 minus the sum of the shared probability mass. It is not a
speculative acceptance estimate: neither arm here uses draft logits. For the
private kernel comparisons and prior `--variants` and `--handoff` options,
see the diagnostic source at `ff0863d7`; these are not serving options.

Native `draft rounds` is the count of steps with at least one proposal;
`first_hit` counts accepted first proposals. `offered` is the total proposal
count before seeing the verifier. `verified` excludes the suffix abandoned
after the first rejection. `accepted` is the exact common prefix, excluding
EOS (emitted as the new anchor). API `draft_n` and `draft_n_accepted` refer to
all offers and accepts, respectively. Generated tokens per step excludes the
first predicted ID of each request. End-of-request fallback steps can have
no proposal; include them in decode timing. Timings are wall seconds, not
a sum across overlapped GPUs.
