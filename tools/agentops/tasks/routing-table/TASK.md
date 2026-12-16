# Resolve gateway routes

Repair `solve(request)` in `app.py` only. Inspect the examples, run `python3 -B test_public.py` and use `check` before finishing.

Given `routes` (an ordered array of pattern strings) and `paths` (an array of concrete paths), return a list of winning zero-based route indices in path order, using null for no match. Both arrays may be empty or contain duplicates.

Split on `/`, ignoring empty segments in both paths and patterns. Thus `/` has no segments. Literal segments consist of ASCII letters, digits and hyphens; compare case-sensitively. A pattern segment `*` matches exactly one segment; `**` matches zero or more segments and occurs only at the end. Match the entire path, not a prefix.

Among matching patterns compare from left to right at the first differing kind: literal beats `*`, which beats `**`. An exact end beats a trailing `**` matching zero segments. If still tied, the earlier route wins. For example `/a/**` beats `/*/b` for `/a/b`, but `/a` beats `/a/**` for `/a`. Inputs are valid; each array has at most 50 entries of up to 12 segments each.
