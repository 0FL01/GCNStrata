# Repair parallel tool call assembly

Our chat gateway turns streamed tool call deltas into a non-streaming response. With parallel calls or multiple completion choices, clients sometimes receive mixed arguments or missing names. Fix `solve(request)` in `app.py` only.

`deltas` is a list in wire order for one response. Each delta has integer `choice` and `index` fields. The index identifies a tool call within that choice, not across the whole response. Indices may be sparse and fragments for different calls may interleave.

Return one object per distinct `(choice, index)` pair, sorted first by numeric choice then by numeric index, both ascending. Each object must contain `choice`, `index`, `id`, `name` and `arguments`.

- `id` is a complete string supplied at least once per call. Repeated copies agree. It may first arrive after other fields.
- `name` and `arguments` are independent string fragments. Concatenate each field in wire order for its call. Missing fields contribute empty strings. Preserve repeated fragments, whitespace and punctuation exactly; do not parse or reformat arguments.

Inputs are valid. There are up to 256 deltas; choices and indices are between 0 and 31. Each supplied string contains at most 64 characters. An empty stream returns an empty list.

Inspect only relevant files in this task workspace, including `examples.json`. Do not list system directories or collect machine or time metadata. Run `python3 -B test_public.py` and call `check` on the final edit. Both must pass.
