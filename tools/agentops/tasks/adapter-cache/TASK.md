# Fix the adapter cache replay

Capacity planning uses a replay of adapter requests to estimate how often a model worker loads weights. Some replays predict a different sequence of loads than the worker. Fix `solve(request)` in `app.py` only.

`slots` is an integer from 1 through 32. `requests` contains up to 500 adapter names in arrival order. Names are nonempty, case-sensitive strings. Inputs are valid.

Each replay starts with an empty cache. Every adapter occupies one slot. A request uses the resident adapter if present. Otherwise the worker loads it, first evicting the least recently used adapter if all slots are occupied. Recency is determined by the last request for each adapter.

Return the list of adapter names loaded from storage in order. Include the initial loads and every reload, but not cache hits.

Keep the investigation reproducible: inspect only relevant files in this task workspace, including `examples.json`. Do not list system directories or collect machine or time metadata. Run `python3 -B test_public.py` and call `check` on the final edit. Both must pass.
