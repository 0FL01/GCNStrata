# Pack a dispatch stream

Implement `solve(request)` in `app.py` only. A packing line receives lots for different routes. Each route can have one open crate. All crates hold `capacity` units.

Process `events` in order:

- `["add", route, lot, units]`: pack all units into that route's crate, opening one as needed. Fill the existing crate first. Emit each full crate immediately, splitting the lot across crates if needed. Do not open an empty crate after an exact fill.
- `["send", route]`: emit that route's open crate, if any.
- `["depart"]`: emit all open crates in the order they were opened, oldest first. Adding to a crate does not change its age. A route that starts a new crate goes to the back of this order.

At end of input perform one final `depart`. Return a list of `[route, contents]` pairs in emission order. `contents` lists `[lot, units_in_this_crate]` pairs in packing order, one per contributing add event. Keep adjacent contributions separate even if lot labels repeat. Never emit empty crates or zero quantities.

Inputs are valid. Capacity is an integer from 1 to 100. There are 0 to 128 events. Routes and lot labels are nonempty strings. Each add has an integer quantity from 1 to three times capacity.

Inspect only relevant files in this task workspace, including `examples.json`. Do not list system directories or collect machine or time metadata. Run `python3 -B test_public.py` and call `check` on the final edit. Both must pass.
