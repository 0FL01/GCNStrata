# Plan object-store reads

Fix `solve(request)` in `app.py` only. The current planner wastes bandwidth and ignores the local cache. Inspect `examples.json`, run `python3 -B test_public.py` and use `check` before finishing.

`need` and `cached` are unsorted lists of half-open byte ranges `[start,end)` in a single object. Each list may contain overlaps, duplicates, touching and empty ranges. Endpoints are integers from 0 to 10^12 with start <= end. Each list has at most 200 ranges. `fee` is a nonnegative integer cost per read.

Fetch every needed byte not already cached. Reads may include extra bytes (even cached bytes). Return `{"reads":[[start,end],...],"cost":integer}` with nonempty, nonoverlapping half-open reads in increasing order. Minimize total cost (sum of read lengths plus fee per read), then minimize the number of reads. No missing bytes means no reads and zero cost. Work on ranges, not individual bytes.
