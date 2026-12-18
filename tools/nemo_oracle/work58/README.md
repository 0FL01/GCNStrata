# Conditional oracle at the 350K boundary

Diagnostic only; **not** a serving engine. The parent of this archive commit is the production candidate. Supply its pristine exported source as `SRC` (not this archive's already instrumented tree). `build_gpu.sh` checks the input digest. From `tools/nemo_oracle/work58` on amude, with the qualified MC Fidelity GGUF `MC`, public UTF-8 corpus `BOOK`, and `DS4` at `0454c459cdbdb96d93840a2940fce86502085d61` (absolute paths):

```bash
set -euo pipefail
umask 077
bash build_gpu.sh "$SRC"
bash build.sh "$DS4"
python3 -B test_layout.py "$DS4"
PYTHONPATH="$SRC" python3 -B - "$MC" "$BOOK" <<'PY'
import sys
from itertools import islice
from pathlib import Path
from serve.nemo.tekken import Tekken
ids=list(islice(Tekken(Path(sys.argv[1])).encode(Path(sys.argv[2]).read_text(encoding='UTF-8')),350000))
assert len(ids)==350000
with open('prose.ids','x') as out: print(*ids,file=out)
PY
```

Under exclusive lab lease, with >=5 GiB free scratch, 4 idle gfx906 and >=70 GiB available RAM. Use the candidate's qualified NEMO options, except the trace-mode restrictions below (full instead of split projection, no pipelined draft cache). No production traffic. Record hashes before/after; never publish the input, snapshots or raw traces.

```bash
dir=$(mktemp -d run.XXXXXXXX)
env -u NEMO_TRACE -u NEMO_SPLIT_HEAD -u NEMO_PIPE_KV -u NEMO_RAW_Q8 NEMO_MTP=1 ./bridge58 "$MC" "$dir/gpu" <prose.ids
sha256sum "$dir/gpu/state.bin" prose.ids > "$dir/inputs.sha256"
./ref58 "$MC" "$dir/gpu/state.bin" "$dir/cpu"
sha256sum -c "$dir/inputs.sha256"
OPENBLAS_NUM_THREADS=1 python3 -IB compare.py "$dir/cpu" "$dir/gpu" prose.ids --max-kl 0.0001 --max-block 0.01 --max-mqa 0.01 --require-top1
```

The bridge exports one logical GPU state after 349997 real positions (349996 MTP slots). Both sides then consume the last three input IDs, with separate GDP, sparse selection, cache writes, previous hidden and output projection. This is a **conditional** test of the suffix, not an independent 350K prefill or a speed comparison. Report both overlap and numerical error: two close scores may cross a top-2048 cutoff. Each selection is checked against its own keys. See `compare.py` for layout, full-vocabulary KL(CPU||GPU), terminal GDP transpose and bounds. `test_layout.py` uses a reduced fixture, not a 4 GB mock cache.

Also save `compare.py` stdout and run `python3 -IB check_report.py REPORT`.
RC60 predeclared additional limits: all reported relative L2 ≤ .01 including
post-update caches and GDP, at least 2040/2048 IDs per selection, disputed
scores within .01 × max(1, |cutoff|) of each side's own threshold. This
checks report precision, not raw floats. Keep all disagreements visible.
