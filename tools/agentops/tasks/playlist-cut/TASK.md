# Pick a radio preview

Implement `solve(request)` in `app.py` only. A producer wants the shortest continuous excerpt of a playlist that meets the guest appearance requirements. Tracks must play in order, in full, without skips or wraparound.

- `tracks` is a list of `[seconds, guests]` pairs. Each guest name in a track earns one appearance on that track, even if the credits list it more than once. Several different guests can earn an appearance on the same track.
- `required` maps guest names to minimum numbers of appearances. Extra appearances and unrequested guests are fine. Count the duration of every track in the excerpt, including tracks without guests.
- Minimize total seconds, then number of tracks, then starting index.

Return exactly `{"span": [start, stop], "seconds": total}` using zero-based track indices, start inclusive and stop exclusive. If no excerpt qualifies, return `{"span": null, "seconds": null}`. For empty requirements return the empty excerpt `[0, 0]` with zero seconds.

Inputs are valid. There are 0 to 200 tracks, each lasting 1 to 3600 integer seconds with 0 to 12 guest credits. Names are case-sensitive nonempty strings. At most 12 guests are required, each with a minimum from 1 to 10.

Inspect only relevant files in this task workspace, including `examples.json`. Do not list system directories or collect machine or time metadata. Run `python3 -B test_public.py` and call `check` on the final edit. Both must pass.
