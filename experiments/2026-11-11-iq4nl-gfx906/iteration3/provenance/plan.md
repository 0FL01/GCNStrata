# Iteration 3 provenance plan

Hypothesis H1: the deployed P binary (67877d40..., 30,586,040 B) is the externally
replaced, code-identical copy of the 53e6c6a5 release build; therefore a source build
of commit 53e6c6a5e9aa1d934469b499a881cef6c446905c should reproduce P's token stream
on the current IQ fixture, unlike the ab495ec dirty snapshot used as B2.

Starting evidence (not a PASS):
- /home/radneon/strata-rd/src-53e6c6a5 at 53e6c6a5..., clean status.
- /home/radneon/strata-rd/builds/source-53e6c6a5-workpath/strata = c8d0e663...,
  30,608,680 B, built in image bccb7ee7... with the recorded Release/gfx906/HC options.
- results/20261103T063807Z-source53e6-abba2: exact text/token parity with P on the old
  shefowl workload; aggregate B-vs-A +0.452% within largest spread, one per-case delta
  0.011 pp outside its own spread, so the old per-case performance gate was not passed.
- baseline-private/evidence/replaced-20261103T092429Z.md: loaded .text of the new P is
  identical to the preserved original .text; difference is symbol/string tables.

Decision rule: bounded exact-prefix diagnostic on the current 22,107-token prompt and
200 generated tokens. H1 is usable for long qualification only if P and B53 produce the
same first 200 output IDs. PP/TG from this diagnostic are secondary and not a gate.
If the prefix differs, H1 is refuted and iteration 3 records the mismatch instead of
spending long runs.
