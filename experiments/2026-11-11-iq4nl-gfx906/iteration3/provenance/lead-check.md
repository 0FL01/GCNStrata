# Bounded lead check: adapt size and layout (no rebuild)

Question: can the observed 7,090 vs 7,189 byte RemoteExpertOpt::adapt difference and the
0x58 RemoteExperts layout shift be explained by a simple source/build setting, yielding a
source-built artifact identical to P?

Method: CPU-only record-layout dump and one-TU compile with the pinned image and the
recorded HIP defines/includes. No GPU devices, no production stop, no long runs.

Findings:
- The adapt source is identical at ccba2d5f and 53e6c6a5 (sha256 31bc3947... for the
  extracted function). The only post-introduction change is f71c5307, which adds
  source.note_async_read(in_blob, r.stream_) to fence a pinned staging buffer (#1237).
  f71c5307 is an ancestor of ccba2d5f, so ccba2d5f is a post-fence state, not pre-fence.
- Pre-fence fb58e0db compiles adapt to 7,083 B; post-fence ccba2d5f compiles it to 7,090 B;
  53e6c6a5 compiles it to 7,189 B. The 99-byte growth from ccba2d5f to 53e6c6a5 cannot be
  the fence: the adapt source text is identical, and the layout of the surrounding
  RemoteExperts/ExpertCache changed (layer-bound vector at 0x218/536 in ccba2d5f vs
  0x280/640 in 53e6c6a5). The size delta is a layout/codegen effect, not a source change
  inside adapt. The small fb58-to-ccba2d5f difference includes 628 commits between them
  and is not a controlled measurement of the fence alone.
- P's adapt is 7,090 B, which matches the post-fence ccba2d5f compile; this is consistent
  with P being a post-fence state and does not establish that P lacks the fence. P's exact
  source commit is not identified.
- P's layer-bound vector offset is 0x228 (552). Probed commits give 480 (abe8919c), 488
  (fb58e0db/f71c5307), 536 (ccba2d5f/268647d2), and 640 (53e6c6a5); none matches 552.
  P is 16 bytes above ccba2d5f and 88 bytes below 53e6c6a5. This is a source/merge state,
  not a compiler flag.
- Full binary identity is not achieved: SHA differs (67877d40... vs c8d0e663...), .text is
  7,869,988 vs 7,870,084 B (96 B), and adapt/layout differ. The source build remains
  behaviorally exact on the fixture, not byte-identical.

Conclusion: the 99-byte adapt growth is layout-induced, not the #1237 fence. The remaining
88-byte layout gap and P's 16-byte offset are a source/merge state; no simple
reconciliation or source-built artifact identical to P is demonstrated. No rebuild is
justified, no GPU or long runs were spent, and no gate is relaxed.
