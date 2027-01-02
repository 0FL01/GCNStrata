# Agnes text adapter

Python 3.10+; install `serve/agnes/requirements.txt` in the serving environment. Supply the
native weights directory and `tokenizer.json` + `chat_template.jinja` from
`Agnes-AI/Agnes-3.1-Pro` revision `dee00f89ec797912d6edc350e737b75887aa23d1`.
No model code, network or Transformers is required at runtime. Inject a single
`STRATA_API_KEY` into the adapter environment (not the command line).

```sh
python -m serve.agnes --engine /path/to/engine --weights /path/to/weights \
  --tokenizer /path/to/hf --ctx 500000 --draft 7 --host 127.0.0.1 --port 8080
```

The listener opens after `READY`. Point an OpenAI-compatible client at `/v1`, model
`agnes-3.1-pro`. Leave agent instructions in the leading system/developer messages.
The upstream template supplies the Agnes identity. Preserve `reasoning_content`,
assistant `tool_calls` and matching `tool_call_id` on each tool result for warm turns.
Thinking defaults to `xhigh`; `medium` and `low` are native, `high`/`max` alias
`xhigh`. Use `chat_template_kwargs.enable_thinking=false` to disable. Tools support
`auto`/`none`; a completed XML call produces one indexed function delta. This is a
text endpoint, not a vision or constrained generation backend.

`/health` is public. `/v1/status`, `/metrics`, `/v1/models`, `/v1/chat/completions`
and `/v1/cancel` require bearer or `x-api-key` auth. Cancel with `{"id":"chatcmpl-…"}`
from a stream, or disconnect. A single native process owns the prefix; a cancelled
turn drains before reuse. A dead engine requires service restart. Metrics contain
counts only; request `stream_options.include_usage` for final SSE timings and usage.

From the repository root, exercise the HTTP service with a temporary Python protocol
stub (not the native executable):

```sh
AGNES_HF_DIR=/path/to/hf python -m unittest -v serve.agnes.test_adapter
```
