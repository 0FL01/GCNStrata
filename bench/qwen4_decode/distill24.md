# TTCR24 correction bridge — lab only

Base `f33b4a59`, amude `~/models-nvme/ttcr24-bridge`. Diagnostic executable SHA256 `de9581dafb065171ef3e9c487de0c3d9347933b4251bcc71b9ca951580ba8022`. Built via `nice -n 10 bash build.sh` (Ninja -j2). Not for timing or deployment. Use the scripts in the lab root. Keep all tapes, IDs, logs and adapters private on amude.

CPU preflight (no server changes or GPU locks):

```sh
cd ~/models-nvme/ttcr24-bridge
export PYTHONPATH=$HOME/strata-rd/swift13-pilot/blas OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
nice -n 10 python3 -B distill24_capture.py preflight
nice -n 10 python3 -B distill24.py check
nice -n 10 python3 -B distill24.py smoke
```

Parent only, after maintenance, empty KFD and both inherited locks (`9` RD, `8` home). One capture for both splits. Do not double-lock. Output directories must not exist.

```sh
cd ~/models-nvme/ttcr24-bridge
OPENBLAS_NUM_THREADS=1 nice -n 10 python3 -Bu distill24_capture.py capture
```

CPU only after capture, no maintenance required:

```sh
set -eu
cd ~/models-nvme/ttcr24-bridge
umask 077
export PYTHONPATH=$HOME/strata-rd/swift13-pilot/blas OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
nice -n 10 python3 -Bu distill24.py train
pin=$(sha256sum frozen/pin.json | cut -d' ' -f1)
nice -n 10 python3 -Bu distill24.py eval "$pin"
```

Same pinned synthetic inputs and native R23 `four22.json` route as the distill pilot: cap 320, half greedy and half sampled; train 80, calibrate 16 (bookstore/melody), evaluate 32 on the previously scored families. No qualification data for fitting or calibration. No changed verifier, selector, target or proposal in capture. Observer I/O may change adaptive widths.

After PP0 completion, packed input equality and both canonical picks are checked. Take only the Q8_1 head input that predicted the actual correction: row 0 if rejected immediately, row 1 **only after row 0 matched**. One 2336-byte record per next ask, all zeros unless a prior greedy T4/6/8 rejected at depth 1/2. Reconcile adjacent positions, request boundaries, previous proposal, accepted depth, current anchor, packed row and correction-vs-rejection projection. This gate needs the validated mailbox, not a successful provisional body reuse. No sampled adaptation.

Matched rank-32 residual adapters with per-depth sigmoid mixture, one epoch, same seed/order and CE plus smooth prefix survival. All receive native ask latents, previous rejected draft latent and difference of correction/rejection Q8 output vectors. Final input is a discrepancy relative to the rejected latent: use previous draft's next parallel latent (`draft`), depth-preserving deranged target (`shuffle`, training donors only for calibration/evaluation), or actual aligned target (`bridge`). Draft control uses no target hidden state. Gain selected by calibration progress only, ties favor lower gain including zero. Freeze before evaluation.

Read `frozen/heldout.json`, especially `greedy`. Compare net tokens per gated ask, gained/lost tokens, prefix net by depth, first fixes/damage, and modeled p10 versus both controls. Native boundaries ≥128 tokens within request, unchanged widths, frozen top16; original measured width prices for reporting only, odd exploration widths rounded up. Charge 0/100/300 µs per enabled ask; zero gain stays native. No throughput claim. A substantial tail candidate should improve multiple depths and approach +0.4–0.5 tokens/gated ask; validate separately on live workloads before deployment.
