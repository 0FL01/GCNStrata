# Qwen4 pipeline and PP2 feasibility

This is a read-only analysis of round03 runtime evidence and the retained
planner/allocator. [The receipt](receipts/round03-pipeline-analysis.json) stores
the source log hash, engine ELF/config hashes, relevant startup lines, owner
summary, sample selection and derived values. No PP2 process or GPU job was
started for this analysis.

## The current chunk rule

`Prefill::pipeline_chunk` treats `pipe=512` as the fixed-overhead/per-token-cost
ratio b/a, in token units. It is not a request for 512-token chunks. The planner
enumerates 256-aligned chunks with a 512 minimum and accepts a smaller chunk
only when its integer cost is strictly below 97% of the current cap-sized plan.

With cap4096 and four stages, the exact rule predicts:

- 32767 prefill rows: pipe128 -> 1280, pipe256 -> 2048, pipe512 -> 2560,
  pipe1024 -> 4096.
- 65535 prefill rows: pipe128 -> 1792; pipe256, pipe512 and pipe1024 all retain
  4096 because of the acceptance threshold. Comparing these last three values
  does not measure a new chunk shape.

The one-token difference from the nominal 32K/64K input is the runtime's final
token handling, visible in the actual trace. Changing a chunk shape still
requires deterministic token/state qualification; a shape can change GEMM
dispatch even when the scheduler intends only to change granularity.

## What the actual trace supports

At 32K, summed per-owner service intervals are 11.06..11.61 s; at 64K they are
21.20..22.49 s. These overlapping owner intervals are not added into wall time.
The final owner first starts after 2.45/4.58 s and spends another 2.42/2.57 s in
its callback at 32K/64K. Trunk owner service is fairly balanced; the callback
and fill/drain tax are concrete remaining costs.

For a rough local slope, exclude the first capture/cold chunk and use chunks
whose starts lie in [4096,28672), common to both requests. Median host service
at T2560 -> T4096 is:

- Owner0: 885.191 -> 1334.4015 ms; two-point b/a about 467 tokens.
- Owner1: 915.0755 -> 1379.9555 ms; b/a about 463 tokens.
- Owner2: 865.169 -> 1319.9305 ms; b/a about 362 tokens.
- Owner3: 914.452 -> 1376.7465 ms; b/a about 478 tokens, excluding its callback.

These are diagnostic host samples from two distinct routing/request cases, not
an independently calibrated GPU cost model. They do not support claiming a
large scheduler gain from replacing pipe512. A small matched chunk screen is
reasonable after accepted kernel/callback changes; those changes can alter b/a.

## Pure PP2 does not consume all four cards

`--layer-split 20` creates two physical layer owners. The current program
rejects combining `--peer-device` with `--layer-split`. Existing stage helpers
borrow the successor only for a single-chunk prompt, where that successor is
otherwise idle; they are not a two-GPU-per-stage bulk executor. Two-owner PP2
therefore does not automatically implement TP2/PP2 and gives up two cards'
bulk compute capacity. Any two-GPU-per-stage design is a separate dispatch,
ownership and communication experiment.

## Stock PP2 cannot retain the requested memory contract at chunk4096

Actual PP4 startup has caches of 4512,4640,4640,5424 MiB: all 10240 experts,
19216 MiB total. A 20+20 split needs 9152 and 10064 MiB respectively. Startup
also records full-context INT8 KV: `kv_resident=0` means all KV in VRAM, not
an offloaded cache. The MTP load consumes another 998 MiB on the final owner.

For the later owner, `generate.cpp::stage_room` retains 768 MiB base reserve,
160+4096*680/1024 = 2880 MiB estimated prompt buffers, 211 MiB for the 96-slot
ring, and 96 MiB for verify windows: 3955 MiB. Its expert cache is sized against
what remains. A deliberately conservative lower bound for the final 20-layer
owner is already:

10064 MiB experts + 1708.984375 MiB INT8 K/V payload for five QSA layers at
350000 cells + 998 MiB MTP + 3955 MiB reserved = 16725.984375 MiB.

The card reports approximately 16363.52 MiB. This bound excludes dense/head
weights, KV scales/indexer/RoPE and other allocations. Thus the unchanged
stock sizing cannot admit full residency for this PP2 shape. It would shrink
the automatic cache before establishing the desired contract.

At chunk2048, the fixed prompt reservation is 1360 MiB lower, but actual fit
still requires all other allocations and the 10240-expert startup assertion.
`STRATA_OWNED_PRICE=exact` prices the primary cache; the later-stage
`split_pf_mib` remains the older formula. Enabling that flag alone does not
resolve the later-owner bound. No capacity reduction, cache borrowing or KV
offload is accepted as an optimization in this analysis.

Priority: address measured callback and kernel costs, then remeasure PP4
chunk/balance. A PP2/TP2 experiment first needs a concrete memory and four-card
compute plan; a changed split flag alone is insufficient.
