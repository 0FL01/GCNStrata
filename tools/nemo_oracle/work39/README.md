# bridge39 — cold GPU prefix, three autonomous ds4 steps

Lab only. Linux little-endian, gfx906 ×4, one unchanged full **MC Fidelity** GGUF (55,168,915,904 bytes) shared by both processes. Not an engine release, checkpoint interchange format, benchmark, speculative verification test or proof of the prefix. Use only public prose, private scratch directories, no production prompts. Keep the executable, state and dumps out of Git. Reserve ~200 MiB disk for the run, plus build scratch. The host test separately needs ~230 MiB temporary disk.

## Build and run

Place `bridge39.patch` alongside the `work39/` directory. From **inside `work39`**, with `SRC` the pristine GCNStrata-nemo `584d45ae7fb9175fd20d3d3a682397fc004349a0` tree, `DS4` the ds4 `0454c459cdbdb96d93840a2940fce86502085d61` tree and `MC` the GGUF (absolute paths):

```bash
set -euo pipefail
umask 077
bash build_gpu.sh "$SRC"   # patch -o temporary main.hip, hipcc gfx906 -O3, no checkout edits
bash build.sh "$DS4"       # SHA-pinned ds4.c + sed observers + ref.c | GCC, DS4_NO_GPU
python3 -B test_layout.py "$DS4"   # optional model-free fixture; GCC + NumPy
sha256sum bridge39 ref39 ../bridge39.patch
```

Use the existing `IDS=../work36/prose.ids` if available on the lab host (whitespace-separated decimal IDs; first 2050 only). Or generate once with the pinned Tekken tokenizer from a fixed UTF-8 public book (`BOOK`, Python `regex`, no added BOS or template):

```bash
IDS=prose39.ids
PYTHONPATH="$SRC" python3 -B - "$MC" "$BOOK" "$IDS" <<'PY'
import sys
from itertools import islice
from pathlib import Path
from serve.nemo.tekken import Tekken
ids = list(islice(Tekken(Path(sys.argv[1])).encode(Path(sys.argv[2]).read_text(encoding='utf-8')), 2050))
if len(ids) != 2050: raise ValueError('short corpus')
with open(sys.argv[3], 'x') as out: print(*ids, file=out)
PY
```

Under the normal isolated lab GPU lock and recovery procedure, after checking devices and traffic, run with four visible GPUs. Start from known Nemo options; record the chosen arithmetic and micro/chunk flags. Disable split projection and overlapping MTP append for this diagnostic. Do not define `NEMO_TRACE` even as an empty string. No server protocol; `bridge39` takes a **new output directory**, not a context length. Example:

```bash
run=$(mktemp -d run.XXXXXXXX)
sha256sum "$IDS" > "$run/input.sha256"
env -u NEMO_TRACE -u NEMO_SPLIT_HEAD -u NEMO_PIPE_KV -u NEMO_RAW_Q8 \
    NEMO_MTP=1 ./bridge39 "$MC" "$run/gpu" < "$IDS"
# GPU producer has exited. No GPU or concurrent model process required below.
sha256sum "$run/gpu/state.bin" > "$run/state.sha256"
./ref39 "$MC" "$run/gpu/state.bin" "$run/cpu"
sha256sum -c "$run/input.sha256" -c "$run/state.sha256"
python3 -B compare.py "$run/cpu" "$run/gpu" "$IDS" | tee "$run/report"
grep -E 'top1=|overlap=|^max_relL2|^complete:' "$run/report"
```

Both executables need the same physical GGUF; validate against the lab's pinned digest. The state header binds IDs, **not** weights or build flags. Never reuse output directories. `compare.py` checks input against the first 2050 IDs and emits their packed LE int32 SHA-256. Set pre-agreed numerical limits via `--max-block R` (all post-block WR relL2), `--max-mqa R` (all attention outputs), `--max-kl K` (all six distributions, CPU‖GPU) and/or `--require-top1`. Without limits, success means structural validity and metrics collected, **not** numerical qualification. Near-zero reference norms need absolute errors. Check for early divergence, MoE amplification, selection differences near cutoff, and final GDP drift. Dense rows do not have physical selector outputs. Sparse sets must each match their own stable top-2048, not necessarily each other.

## State contract and scope

* `Session::advance` finishes exactly 2047 prompt IDs with trace **off** (ordinary tiled prefill and MTP KV-only append). `forward` joins workers, synchronizes streams and commits before returning. No `decode`, draft acceptance, sampling, or tentative branch. Save active per-block pointers after selecting the owning device, **not** shadow banks or scratch. `state.bin` closes before `trace` is enabled. Three `Session::forward(...,1)` calls take fixed prose IDs 2047, 2048, 2049. Teacher forcing is intentional: no GPU-generated decisions condition ds4. Only diagnostic rows are traced; timings invalid.
* `state.bin` = 55,254,912 bytes. Six LE int32 header fields `[0x3933424e,1,2047,2050,44,2046]`, 2050 int32 IDs, 3072 FP32 `previous` values, then 44 records in increasing block order: int32 `[layer,kind]` and payload. Kind 0 = FFN only, no payload; 1 = GDP; 2 = DSA. Final payload = MTP DSA without a record header. No capacity tail. Loader checks exact shape, tags, lengths and finite state. Trunk scores, `last_h_prev`, snapshots and RNG are not inputs to teacher-forced continuation. `last_h_prev` is overwritten before it could be needed; this is not a rollback image.
* GDP (`gdp.hpp`: `finish_history`, `recur`, `recur_pair`; ds4 `m5_conv_silu_step`, `mistral5_ref_gdp`): 3 oldest-first FP32 frames of `Q[3072]|K[9216]|V[4608]`, raw pre-convolution, split per frame to separate histories. K/V already head-major then update-major. Then FP32 `[24,64,128]` → ds4 `[24,128,64]`: `cpu[(h*128+i)*64+j]=gpu[(h*64+j)*128+i]`. DPP changes lane ownership, not memory columns. Final matrices and histories are compared independently in NumPy after all three updates.
* DSA (`dsa.hpp::store`): contiguous FP16 `[rows,512]` = raw K then V per row, **followed by** FP16 `[rows,128]` normalized index keys. Strides 256 and 64 are **four-byte words**. Widen exactly to separate FP32 arrays; no renormalization. Trunk layers 5/9/14/19/24/29/34/38 import rows 0..2046. MTP (diagnostic tag 44) imports 0..2045 because row `p-1` pairs `hidden[p-1]` with `embed[p]`, no BOS pair. `previous` is post-output-norm `hidden[2046]`; `mtp_pos=2046`. CPU calls `mistral5_ref_mtp_predict` before `mistral5_ref_forward_token` so the previous hidden is used. GPU forward computes trunk first but appends from the unshifted pinned previous hidden **before** commit. Both see trunk lengths 2048/2049/2050 and MTP lengths 2047/2048/2049.
* Only `state.bin` goes to ds4. Subsequent CPU KV/index writes remain native FP32; GPU stores FP16. No correction, shared selections, repeated injection, or replacement of CPU activations. Observe 132 post-block WR arrays, all 120 mixer outputs and residual writes, 27 MQA outputs and new cache rows, 17 sparse score/selection pairs, embedding/norm and six complete 262144-way logits. `sel` order differs by design (compaction vs rank); compare sets, uniqueness, causality and score distances. The synthetic fixture checks the importer against independently generated physical layouts and zero tails, not GPU export or inference. Only the real lab run tests numerical continuation from the shared GPU-produced prefix; it cannot detect an error common to the injected prefix itself.
