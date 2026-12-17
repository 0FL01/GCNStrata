# Allocate art studio places

Implement `solve(request)` in `app.py` only. Students rank studios in preference order, but each studio scores the students differently. A place is provisional until applications stop.

- `seats` maps each studio ID to its capacity (0 to 8).
- `students` maps each student ID to a list of `[studio_id, score]` pairs, most preferred first. Each studio appears at most once per list. The score is that studio's assessment of this student, not a preference weight.
- Initially nobody holds a place. In each round, every student without a place who has choices left applies to their next untried studio. They never apply to the same studio twice.
- Each studio ranks its current holders and new applicants together by higher score first, then lexicographically smaller student ID first (Python string order). Keep as many as capacity allows, rejecting everyone else. Displaced students resume applying in the next round, just like other rejected students.
- Stop when there are no new applications.

Return exactly `{"rosters": ..., "unplaced": ...}`. Map **every** studio ID in `rosters` to the list of final student IDs in that studio's ranking order. List all students without places in `unplaced` in ascending ID order.

Inputs are valid. There are up to 16 studios and 64 students. IDs are nonempty strings, all listed studios exist, and scores are integers from 0 to 100. Either map and any preference list can be empty.

Inspect only relevant files in this task workspace, including `examples.json`. Do not list system directories or collect machine or time metadata. Run `python3 -B test_public.py` and call `check` on the final edit. Both must pass.
