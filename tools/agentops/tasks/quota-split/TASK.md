# Split a worker pool

Implement `solve(request)` in `app.py` only. Inspect the examples, run `python3 -B test_public.py` and use `check` before finishing.

Assign up to `slots` new workers among `teams`. Each team has a unique lowercase ASCII `id`, a positive `weight`, a `limit` on total workers, and a `busy` count already running (0 <= busy <= limit). Busy workers do not consume new slots.

Start all grants at zero. For each new worker, among teams still below their limit choose the smallest **prospective** load `(busy + grant + 1) / weight`, breaking exact ties by lexicographically smallest id. Increase its grant by one. Stop when out of slots or no team can take more. Use exact arithmetic: busy, limit and weight may be as large as 10^18. All counts and weights are integers; slots is in 0..500, with 0..40 teams.

Return `{"grants":{id: new_worker_count, ...},"unused":remaining_slots}`. Include zero grants. Do not return total worker counts.
