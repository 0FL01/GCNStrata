# Post-R1 native screens: HC short and routing placement

Selected production remains stock T1 runtime9b506394 / ELF404b3d41. Neither
candidate is enabled by this checkpoint. Both experiments used the new exclusive
lease bound to that actual T1 deployment; after each experiment actual selected
ELF/config/args/env, idle authenticated health and401 without authentication were
verified. I15 remains explicit rollback, not automatic experiment recovery.

## HC short, same-v5 OFF/ON/ON/OFF

All56requests completed with four natural QUIT exits. Actual ELF322c3e3c in all
arms, defaultCPU/roleON/PW2spec6W2/old15944slots/owned4K/pipe0. Only three HC
flags varied. The frozen original strict oracle returned job1/lease1 because20
cache_hits/cache_lookups values differed, including OFF/OFF controls. This FAIL
is preserved. The separately preregistered root oracle replays all native wire
records and finds identical input IDs, output IDs/text/finish, MTP acceptance,
prefix reuse, prompt cuts and streamed expert counts across all four processes.
Independent review confirms these observations. No hidden-state or AgentOps
qualification follows from output equality alone.

Each ON arm records768direct HC calls and864long fallback calls, actual
T96/140/184/240/404/511, four owners,12drained request preparations and zero
requested HC scratch. This is not a global memory-allocation claim.

Two paired repetitions, no confidence interval:
- C04cap512 PP1964.10→1899.05ms; paired−65.3/−64.8ms, approximately−3.31%.
- C01cap256 PP1705.50→1637.90ms; paired−67.0/−68.2ms, approximately−3.96%.
- Cached append97 PP2224.60→2161.60ms; paired−68.1/−57.9ms.
- Cached append405 PP3930.90→3889.75ms; paired−46.7/−35.6ms.
- Cold16K PP19978.10→19980.25ms; no long-prefill gain.
C04decode became7.9/23.2ms slower; C01decode−48.1/+15.9ms is mixed. No sustained
decode gain is attributed to HC. PP/TTFT/decode/wall and inclusive wait counters
remain separate. Full timings and boundary-only VRAM observations are in root JSON.

Raw archive8dbf2138 /1,018,492bytes/166files. Rootcb6b509e,
independent41dad6c3. Original strict failure.json and exits are included.

## Layer-preserving T1 expert profile, old/new/new/old

All56requests, four natural QUIT exits, job0/lease0, actual profile path/hash and
ELF verified. Both repeats of each profile match output/MTP/protocol. All HC flags
are OFF. Static15944slots and complete layer order/requested allocation geometry
are unchanged;2231experts replaced across owners344/656/638/593. Actual target
profile1f7aa094, old7f2f9d76.

Placement changes CPU/GPU arithmetic paths. Coding outputs first differ at
C04token338 and C01token193; this is a numerical policy experiment, not an exact
kernel optimization. Candidate quality and AgentOps work remain unqualified.

Two paired repetitions, descriptive:
- C04cap512 nativeTG85.37→88.76tok/s, PP1963.60→2083.15ms,
  request wall7961.73→7852.50ms.
- C01cap256 nativeTG84.33→86.56tok/s, PP1753.35→1833.70ms,
  wall4789.41→4791.86ms.
- Cached append32 PP2277.40→1988.00ms.
- Cached append97 PP2255.70→2134.95ms.
- Cold16K PP19979.25→19975.00ms; no material long-prefill gain.
The19-token lookup output remains exact but is not sustained decode. Cache counts
include serviced/doomed speculative work; they are not accepted-only routing and
do not establish causal critical-path savings by themselves.

Raw archive002e543b /1,325,455bytes/185files. Root465700de. Profile codec, reverse
index, complete layer order, actual allocation slots and per-arm native dispatch
are independently recomputed by the root analyzer.

## Next experiments and reproduction

HC requires fresh current-PW2 committed-state/rollback/STOP/reset/remount/64K/256K
and frozen real AgentOps before promotion. Its state observer must use actual
checkpoint prompt cuts, not assume all requests use ckpt0. Placement requires
frozen task tests-pass, output tokens/turns/tools/retries and heldouts. KNOWN_PP4
flag-only version2 stopped in its first OFF control before candidate execution; its first prepared packet was blocked before GPU by a
NC-vs-deployed file-mode assertion, corrected in version2 with unchanged native
commands/oracles and unchanged safe tar data_filter.

Source, frozen inputs and raw receipts are inside each input/receipts archive.
The root artifact directory is
/home/opencode/ai/strata-mi50-lain/artifacts/ud-loopfast-20261203.
Extract each input into A/<packet> and receipts into A/<packet>-raw using a safe
regular-file-only extractor, retain archives and receipts at A, then run the
corresponding replay/analyze script with python3 -B. No GPU is needed for root
analysis. Hardware launch uses only the selected-T1-bound exclusive lease and
must not overlap another experiment. Do not reuse the parked I15 recovery lease.


## Preserved KNOWN_PP4 version2 control failure

The native engine completed8requests; the observer wrote7request summaries before
requiring read97 on the last request. Actual protocol resumes6839/read5 from a
deeper parked checkpoint, despite the immediately preceding6747-token prime.
Native source selects a deeper compatible parked checkpoint over current live
resume; actual logs show park6747 followed by restore6839. Earlier append32
correctly used6812/read32, chunk0, streamed0. Candidate ON never ran. This is a
fixture oracle failure, not evidence about KNOWN_PP4 performance or correctness.
Original job1/lease1, wire/driver failures and full raw retained; actualT1 recovery
passed. Archive8f1e6e02/1,317,300bytes/113files; root919b8212.
Next version isolates positive32 and negative97 in fresh processes with unchanged
native cache policy, original prompt IDs and output budgets.

## HC default-PW2 state gate now running

Version1 was blocked before GPU: it incorrectly expected ckpt0 short shapes240/404
inside the unchanged checkpointed state schedule. Actual qualified request cuts
are234+6 for C04 and398+6 for append405. Root/source/independent replay derives
short histogram184:3/234:7/240:1/398:1. Version2 changes only that observer/schema
metadata and uses the same pinned tokenizer bytes from packet source-v5/tools,
closing an inherited unpinned import. Original state fields, including dead,
logical oracle,23request schedule, stop thresholds and semantic goldens are exact.
B0 selectedv4/HC0, C0v5/HC0 and N1v5/HC1 all use roleON/defaultCPU/PW2.
Input5f051591/manifesta82c4b9a; root62a7537a/independent7f7de8a5. This is a
prelaunch checkpoint, not a completed state/256K/AgentOps qualification.


## Completed qualification update

See [HC_QUALIFIED_NEXT.md](HC_QUALIFIED_NEXT.md) for completed HC state/HTTP qualification, the rejected numerical placement policy, KNOWN native ABBA, and the long AgentOps profile. Earlier pending statements above are historical checkpoints. R1 remains selected until an independently recorded HC canonical build and deployment.
