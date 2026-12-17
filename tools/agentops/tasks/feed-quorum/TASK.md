# Measure gaps in a replicated data feed

Our warehouse receives overlapping availability reports from replicas. Implement `solve(request)` in `app.py` only to summarize the feed's reliability over a reporting window.

- `window` is `[start, end]`. All intervals are half-open in integer milliseconds: start included, end excluded. Only time inside the window counts.
- Each row in `reports` is `[replica_id, start, end]`. A replica is online whenever any of its reports covers that time. Overlapping reports from one replica still count as one vote.
- `maintenance` lists `[start, end]` intervals. Ignore their union entirely. Maintenance breaks an outage; do not stitch the two sides together.
- At any other time with fewer than `quorum` distinct replicas online, the feed is in outage. The shortfall is `quorum` minus the online count. Extra replicas cannot offset an earlier or later shortfall.

Return exactly these fields:

- `outage_ms`: total outage duration.
- `missing_replica_ms`: sum of the shortfall over all outage milliseconds.
- `longest`: `[start, end]` of the longest uninterrupted outage, earliest start on ties, or `null` if none. Changes in shortfall or replica identity do not split a continuing outage.

Inputs are valid. Each list of reports or maintenance intervals has at most 128 rows, unordered and possibly repeated. IDs are nonempty strings. Quorum is an integer from 1 to 16, possibly greater than the number of reporting replicas. All timestamps are integers from 0 to 10^16 with start < end. Use exact integers and do not iterate over milliseconds.

Inspect only relevant files in this task workspace, including `examples.json`. Do not list system directories or collect machine or time metadata. Run `python3 -B test_public.py` and call `check` on the final edit. Both must pass.
