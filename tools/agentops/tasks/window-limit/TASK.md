# Repair the token rate limiter

Fix `solve(request)` in `app.py` only. The gateway sometimes rejects calls at the window boundary and advertises retries before enough tokens expire. Inspect `examples.json`, run `python3 -B test_public.py`, then call `check` on the final edit. A passing `check` is required.

`limit` and `window_ms` are positive integers. `calls` contains up to 500 triples `[time_ms, tenant, tokens]` in nondecreasing time order. Times are nonnegative integers, tenants are nonempty strings, and token charges are integers from 1 through `limit`. Inputs are valid.

Start empty and process in list order, including ties. Each tenant has a separate rolling budget. At time t, count only that tenant's previously accepted charges with timestamps in `(t - window_ms, t]`. Accept if adding this call would not exceed `limit`. Rejected calls consume nothing.

Return a list of integer delays in milliseconds, one per call: 0 if accepted, otherwise the smallest positive delay after which this charge would fit assuming no further traffic. Do not schedule retries or advance the clock on rejection.
