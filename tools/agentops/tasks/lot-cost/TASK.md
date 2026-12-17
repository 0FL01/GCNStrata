# Repair the stock issue report

The workshop's report sometimes charges the wrong amount and loses stock after a failed order. Reproduce the failures with `python3 -B test_public.py` and repair `solve(request)` in `app.py` only.

Start with no stock. Process `events` in list order. Each item has its own inventory.

- `["receive", item, units, cents]` adds a lot at the given price **per unit**.
- `["issue", item, units]` fills one order from the oldest remaining lots first, possibly using part of a lot or crossing several prices. If there are too few units, reject the whole order without changing stock. Never retry it.

Return exactly `costs` (one entry per issue in event order: total cost in cents or `null` for rejection) and `stock` (an object mapping each item still on hand to `[remaining units, total remaining cost in cents]`). Include free stock, omit exhausted items.

Inputs are valid: 0 to 128 events, nonempty string item names, integer units from 1 to 10^9 and integer cents from 0 to 10^9. Use exact integers and do not expand lots into individual units.

Inspect only relevant files in this task workspace, including `examples.json`. Do not list system directories or collect machine or time metadata. Run `python3 -B test_public.py` again and call `check` on the final edit. Both must pass.
