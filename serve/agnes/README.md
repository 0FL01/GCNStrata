# Agnes text adapter

Python 3.10+; install `serve/agnes/requirements.txt` in the serving environment. Supply the
native weights directory and `tokenizer.json`, `chat_template.jinja` and `generation_config.json` from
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

## OpenCode v2

For an existing `GCNStrata` provider (`@ai-sdk/openai-compatible`), keep its
configured `/v1` endpoint and authentication. Merge this **model entry** into
`providers.GCNStrata.models`; do not replace the provider or expose API keys.
Select `GCNStrata/agnes-3.1-pro#xhigh`. The limits below are for the service,
not the evaluation sandbox (which caps each complete request at 128000).

```json
{
  "agnes-3.1-pro": {
    "name": "Agnes 3.1 Pro",
    "limit": {"context": 500000, "input": 436000, "output": 64000},
    "compatibility": {"reasoningField": "reasoning_content"},
    "capabilities": {"tools": true, "input": ["text"], "output": ["text"]},
    "variants": [
      {"id": "xhigh", "settings": {"reasoningEffort": "xhigh"}},
      {"id": "medium", "settings": {"reasoningEffort": "medium"}},
      {"id": "low", "settings": {"reasoningEffort": "low"}}
    ]
  }
}
```

The native context is shared by prompt and answer. INT8 K/V, per-logical
recurrent state and bounded host checkpoints are allocated by the engine.
Drafting stops at the drafter's own position limit (262144); this is not a
truncation of target inference. A 500000-token allocation is not evidence of
an interactive run with 500000 populated positions.


[Agnes-AI generation settings](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro#generation-settings)
are checked against the sealed `generation_config.json` at startup. Sampling is
on, temperature **1.0**, top-k **20**, top-p **0.95**. The authors prescribe no
min-p, repetition, presence or frequency penalties. They are off (neutral
values 0, 1, 0, 0). Do not inherit another model's filters. Use the authenticated
`/v1/status` `sampling_defaults` for verification. A caller may explicitly
change temperature, top-k or top-p; unsupported non-neutral filters return 400.
