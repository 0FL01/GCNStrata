# R23 on-policy Dymoo diagnostic (lab only)

On amude in `~/models-nvme/ttcr24-distill-lab`, under **parent-owned** maintenance and both inherited locks (`9` RD, `8` home), empty KFD and no serving process:

```sh
OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -Bu distill24_capture.py capture
```

If not already locked, after establishing the same maintenance conditions use `OPENBLAS_NUM_THREADS=1 bash ~/strata-rd/swift14-svc/locked nice -n 10 python3 -Bu distill24_capture.py capture` instead. Do not nest the locks. One invocation captures both splits; no need to wait for training before restoring service. CPU-only validation: replace `capture` with `preflight` in the first command. Keep logs, prompts, token IDs, hidden states and adapters on amude. Do not use this diagnostic ELF for service or timings.

The capture pins the R23 `four22.json` native lab route (not a deployment), Dymoo attn_mix-FFNQ4, Swift trunk40 Q8 vocabulary, live adaptive HEAD4 including the original 98,304-token list, cache6. It uses only pre-existing R13 synthetic programming **inputs** (no old outputs), with new 320-token trajectories. Each family has four greedy and four sampled requests (temperature .6, top-k 20, top-p .95, seed 1234). Train 10 families, calibrate on bookstore/melody, reserve the other four families. No qualification inputs or labels. No native RECORD/REPLAY: the R23 shortlist excludes that mode. This patch observes the actual ask, including early/retry, and the next verifier's raw width and acceptance. At most 40,960 asks across both splits, <3 GB of tapes. The observer changes timing and may perturb adaptive width.

CPU only after capture (no locks; no GPU or lifecycle commands):

```sh
set -eu
umask 077
export PYTHONPATH=$HOME/strata-rd/swift13-pilot/blas OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
nice -n 10 python3 -Bu distill24.py check
nice -n 10 python3 -Bu distill24.py train
pin=$(sha256sum frozen/pin.json | cut -d' ' -f1)
nice -n 10 python3 -Bu distill24.py eval "$pin"
```

`frozen/pin.json` binds all arms before evaluation. R16 hidden/preceding/anchor features, rank 32, one epoch, seed 1601, 48 complete asks/batch, Q8 straight-through. CE uses all observed successors through depth 7 including the actual Swift correction even if absent from the draft top 16. The auxiliary uses R17 detached representable selector edges (native scale), and explicitly compares the observed correction to the rejected proposal at that position, not an arbitrary negative. Other rivals are strongest competitors. Off-list teacher inclusion is a training surrogate, **not** insertion into evaluation. Price and risk follow the GYlpxX objectives with λ=.75 and R23 advanced mean prices. Only gain is calibrated, maximizing summed progress; 0 means no change. Never pick an arm using held-out results.

Read `frozen/heldout.json` as matched-anchor one-window estimates: same recorded width, native selector walk with changed unaries, clipped to real remaining output. First-reject comparisons exclude T1 and unidentifiable one-token endings. p10 uses complete non-overlapping ≥128 native-token blocks per request and modeled prices; not measured latency. Changed anchor drift, width dynamics, shortlist turnover, sampler path changes, overhead, and task quality require independent live runs. The first generated token is not an ask. Neither accepted+windows nor this replay is a live generated count.
