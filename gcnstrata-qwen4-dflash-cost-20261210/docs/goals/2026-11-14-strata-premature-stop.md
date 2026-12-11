# Goal: agent turns end early on Strata after an echoed DCP reminder

Status: fixed in the client plugin; Strata unchanged (no engine defect found)
Opened: 2026-11-14
Source: private diagnostic handover; plan v3 approved 2026-11-14.

## Problem

With the DCP plugin (3.2.0) in OpenCode 2.3.0 and the model `Llama-L/current` (Strata on `benchmark host`, Qwen3.8-Flash-Next
UD-Q2_K_XL), an agent turn sometimes ends although the work is not finished: the model writes a
`<dcp-system-reminder>...</dcp-system-reminder>` block as its own answer text and emits `<|im_end|>` without a tool
call. OpenCode stores `finish=stop`, goes idle, and the user has to type "Продолжить". The user does not see this with
cloud models (OpenAI, DeepSeek). It blocks long-horizon runs.

## Out of scope (user decisions)

- Changing sampling (temperature, top_p, top_k).
- KV cache precision (`--kv int8` stays).
- Other quantisations (UD-Q3_K_XL), cloud or llama.cpp reference runs of the same model.
- Rolling back `STRATA_HIP_PROMPT_F16=1` or the k906 binary.

## Established in RECON

- Both stops are in the Strata log (benchmark host clock is 2 h 00 min 30 s behind the workstation): 07:16:35 (prompt 130,893,
  550 generated) and 07:27:28 (141,130 / 165). Both: `event eos`, token 248046 (`<|im_end|>`), `parser_state content`,
  `pending_calls 0`, `buffer_chars 0`. No truncation, no parser hold-back.
- DCP puts iteration and context-limit nudges, and with `nudgeForce: soft` the turn nudge, into the text of ASSISTANT
  messages (`lib/messages/inject/utils.ts` `injectAnchoredNudge`). Reconstruction: nudges present from seq 1013; three
  blocks in the prompt at the first stop (seq 1001, 1067, 1129), four at the second (plus seq 1151 itself).
  2 echo-stops in 23 requests that carried nudges.
- The echoes are near-copies with word substitutions, so they are generated, not inserted afterwards. `@40` is a
  guessed own id (only up to `@39@` was in the prompt). The reasoning before each stop never mentions DCP.
- Strata server: no string stops by default, unknown tags are plain content, `reasoning_close_retry` does not fire once
  any content was emitted. Text parts of one message are joined without a separator. Message-level `reasoning` and
  camelCase `reasoningEffort` are ignored (what OpenCode sends is not yet known).
- Engine: draft acceptance is exact match against the verifier's own sample; prefix reuse needs full token equality
  with a saved state. Cached and fresh runs are not bitwise equal by design (#152, #410).
- Upstream DCP strips echoed tags from history since 2026-02 (known, model-independent problem); the v2 path does not
  clean the fresh answer and cannot restart the turn.
- Production `serve/server.py` and `serve/frontend.py` differ from the local checkout; the chat template is identical.

## Plan

### Stage 1. Capture and baseline (no restart)

1. Capture the real wire format of an OpenCode request to this provider (tools, system prompt, assistant message
   serialisation, reasoning fields, sampling fields).
2. Check on the server side: `reasoning_content` present in history, how text and reminder are joined, whether
   `reasoning_effort` arrives. A mismatch is a Strata compatibility defect (`serve/frontend.py`).
3. Build the regression request at the first stop's boundary and run it 60 times with different seeds: share of
   "echo + stop".

### Stage 2. One factor at a time

| # | Variant | Tests | Restart |
|---|---|---|---|
| 1 | reminders removed | trigger | no |
| 2 | reminders moved into the tool result | the DCP change | no |
| 3 | `strata_tune.spec_min_p = 1` | MTP drafts | no |
| 4 | no `--mtp`, `--pipeline-windows 0` | speculative pipeline and state rollback | yes |
| 5 | `--prompt-cache 0` | state left by decode and prefix reuse | yes |
| 6 | negative `logit_bias` on 248046 | diagnostic: what follows the echo | no |

### Stage 3. Fix by result

- 4 or 5 remove the echo: engine defect, localise and fix in the fork with the regression request.
- Stage 1.2 finds a format mismatch: fix `serve/frontend.py` with a test.
- Engine variants change nothing and 1/2 remove the echo: DCP change (`injectAnchoredNudge`: reminder into the tool
  result or a user message), test in `tests/compaction-nudges.test.ts`.
- Server-side safety net only if the DCP change is not enough.

### Stage 4. Verification

Regression request on the fixed setup, 60 runs, no "echo + stop"; a live session above 115k tokens still compresses
on a reminder and keeps its prefix reuse.

## Journal

### 2026-11-14

Reproduction (scripts and tallies: `docs/artifacts/2026-11-14-premature-stop/`; requests with session content stay in
the private diagnostic report):

- A forked OpenCode step through a capture proxy gave the wire format: `reasoning_effort: xhigh`,
  `reasoning_content` on every assistant message, no sampling fields (server defaults 1 / 0.95 / 20), assistant
  content as one string, images as separate user messages after the tool result. No format mismatch on the Strata
  side.
- Rebuilt requests match the real ones to the token: 130,893 (first stop) and 141,130 (second stop).
- All series are 60 runs with seeds 9001-9060 unless noted; "stop" = answer without a tool call.

| Boundary | Variant | stop | reminder echo |
|---|---|---:|---:|
| first stop (seq 1151) | A: DCP as is, state read from the prompt | 0 / 61 | 0 |
| first stop | A, state built step by step | 0 / 20 | 0 |
| one step earlier, self-driven chains (3 steps x 40) | A | 1 / 118 | 2 |
| second stop (seq 1250) | A: DCP as is | 8 / 61 | 15 |
| second stop | A with `strata_tune.spec_min_p = 1` | 8 / 60 | 15 |
| second stop | B: no reminders (ids kept) | 0 / 60 | 0 |
| second stop | C: reminders in tool results (ids kept) | 3 / 60 | 0 |
| second stop | D: no reminders and no ids in assistant text | 0 / 60 | 0 |
| second stop | D + context-limit reminder in the last tool result | 0 / 10, `compress` called in 9 | 0 |

Findings:

- Two triggers, both DCP text in the assistant role: the reminder block, and the id tag at the end of assistant text.
  The three stops of variant C are the answer `@50\n\n@50@`, a copy of the earlier stopped message that ends with
  `@40\n\n@40@`. The second boundary is much worse than the first because that earlier stopped message is itself an
  example of "reminder, then end of turn" in the history.
- The chain stop was an invented `<system_warning>Context pressure increased...</system_warning>` block, so the model
  also paraphrases the reminder, not only copies it.
- Engine: with drafts off (`spec_min_p = 1`) all 60 answers are identical to the runs with drafts on, seed for seed.
  The stop reproduces on state read from the prompt. Plan variants 4 (no MTP, no pipeline windows) and 5
  (`--prompt-cache 0`) were therefore not run; production was not restarted.
- Not explained: why cloud models tolerate the same injected text. No same-model reference was allowed in scope, so
  "model at Q2 imitates in-context assistant text" is the working explanation, not a measured one.

Fix (DCP checkout `/home/bench/ai/agent-frameworks/oc/.local/opencode-dynamic-context-pruning`, branch
`fix/no-dcp-text-in-assistant`, commit `e7321dd`, not pushed; 121 + 8 tests pass):

- A nudge anchored to an assistant message goes into its last string tool output; without one, into the nearest
  earlier tool output or user message (`lib/messages/inject/utils.ts`).
- Range mode no longer writes the message id into assistant text; message mode is unchanged
  (`lib/messages/inject/inject.ts`).
- Compact cleanup also removes an unclosed trailing id such as `@40` (`lib/messages/utils.ts`).

Deployment: `~/.config/opencode/opencode.jsonc` now loads the plugin from that checkout instead of
`@tarquinen/opencode-dcp@3.2.0` (backup `opencode.jsonc.before-dcp-local-20261114`). A forked step through the patched
plugin with reminders forced on showed 0 reminders and 0 id tags in 69 assistant messages, the reminder in a tool
result. The OpenCode background service has to be restarted to load it.

Left open:

- Stage 4.2, a live session above 115k tokens on the patched plugin (needs real use).
- Variant C/D used my placement by hand; the patched plugin's own layout was checked for placement, not replayed 60
  times.
- Two forked probe sessions ("capture probe ...") were created in the OpenCode database.
- benchmark host's clock is 2 h 00 min 30 s behind the workstation.
