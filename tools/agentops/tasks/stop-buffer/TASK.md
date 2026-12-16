# Stop text leaking from a streaming completion

Fix `solve(request)` in `app.py` only. The gateway currently leaks stop strings split across chunks and can cut at the wrong match. Inspect `examples.json`, run `python3 -B test_public.py`, then call `check` on the final edit. A passing `check` is required.

`chunks` is a list of up to 100 text fragments (possibly empty, at most 4096 characters total). `stops` is a list of up to 12 nonempty strings of at most 32 characters each. Use exact, case-sensitive Python string matching. Both lists may be empty.

Process text left to right. Stop as soon as any stop string completes, even mid-chunk; if several complete at that character, choose the longest. Emit all text before the chosen match, but none of the match or anything later. Never wait for a longer future match.

Return `{"deltas":[...],"stop":matched_string_or_null}`. Produce one string per input chunk, including empty strings after stopping. Each delta contains only newly released text. At each chunk boundary before a match, release everything except the longest suffix that is a proper prefix of any stop string. Carry that suffix forward. At end of input without a match, flush all remaining text into the last delta. No chunks means no deltas.
