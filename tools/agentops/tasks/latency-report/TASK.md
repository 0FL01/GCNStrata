# Repair the inference latency report

The serving dashboard disagrees with the SLA report for some small batches. Fix `solve(request)` in `app.py` only.

`samples_ms` contains 0 to 500 completed request latencies in arbitrary order, each an integer from 0 to 10^12 milliseconds. `percentiles` is a list of up to 20 integers from 1 through 100. Inputs are valid.

Return one latency per requested percentile in the given order, including repeated requests. For percentile p, report the smallest observed latency such that at least p percent of the samples are at or below it. Count repeated measurements separately. If there are no samples, return null for each requested percentile.

Keep the investigation reproducible: inspect only relevant files in this task workspace, including `examples.json`. Do not list system directories or collect machine or time metadata. Run `python3 -B test_public.py` and call `check` on the final edit. Both must pass.
