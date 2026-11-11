# Bounded lead check: adapt size and layout (no rebuild)

Question: can the observed 7,090 vs 7,189 byte RemoteExpertOpt::adapt difference and the
0x58 RemoteExperts layout shift be explained by a simple source/build setting, yielding a
source-built artifact identical to P?

Method: CPU-only record-layout dump and one-TU compile with the pinned image and the
recorded HIP defines/includes. No GPU devices, no production stop, no long runs.

Findings:
- The only source change to adapt after its introduction is f71c5307 (2026-10-09), which
  stores in_blob and calls source.note_async_read(in_blob, r.stream_) to fence a pinned
  staging buffer before recycling (#1237). The 53e6c6a5 control includes it; P does not.
- P's adapt is 7,090 B, and ccba2d5f's pre-fence source compiles to exactly 7,090 B. This is
  consistent with the fence accounting for the 99-byte growth, but P's exact source commit
  is not established; the fence is the best-supported explanation, not proof of byte
  identity. It is a correctness fix, not a build flag, and reverting it is not an
  acceptable reconciliation.
- The layout offset of the vector used as the layer bound is 0x228 (552) in P and 0x280
  (640) in 53e6c6a5, an 88-byte source-state difference. Probed commits give 488
  (fb58e0db), 536 (ccba2d5f/268647d2), and 640 (53e6c6a5); none matches P's 552. Some of
  the difference is a merge/branch state, not a compiler setting.
- Full binary identity is not achieved: SHA differs (67877d40... vs c8d0e663...), .text is
  7,869,988 vs 7,870,084 B (96 B), and adapt/layout differ. The source build remains
  behaviorally exact on the fixture, not byte-identical.

Conclusion: the lead is localized and explained, but it does not yield a simple
reconciliation or a source-built artifact identical to P. No rebuild is justified, no GPU
or long runs were spent, and no gate is relaxed.
