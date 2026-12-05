# Experimental Anthropic Messages compatibility

Nextora exposes **POST /v1/messages** as a local, non-streaming translation layer over the same native inference engine used by `/v1/chat/completions`. It does **not** call an external Anthropic service, wrap another inference runtime, or bypass model admission and memory limits.

## Supported subset

- Text-only system, user and assistant messages.
- Function `tool_use` and matching `tool_result` content blocks.
- `max_tokens`, `temperature`, `top_p`, `stop_sequences`, tools, and `tool_choice.type` of `auto` or `none`.
- Text or tool-call responses using Anthropic message fields, stop reason and token usage.

**Not supported:** event-streaming, extended thinking, images, audio, web search tools, forced tool choice, provider-specific features, prompt caching semantics or complete Claude Code compatibility. Unsupported request fields and content blocks are explicitly rejected with HTTP 400, rather than silently ignored.

## Example

Start a local Nextora service with a supported GGUF checkpoint, using your chosen `--backend`, `--model`, `--ctx`, and `--api-key` settings. Select the exact active model ID from `GET /v1/models`, or a registered router alias.

```bash
curl -sS http://127.0.0.1:9070/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer YOUR_LOCAL_KEY' \
  -d '{
    "model":"YOUR_LOCAL_MODEL_ID",
    "max_tokens":128,
    "stream":false,
    "messages":[{"role":"user","content":"Explain an atomically swapped config file."}]
  }'
```

The response uses `type: "message"`, `content` text or tool-use blocks, `usage.input_tokens`, `usage.output_tokens`, and `stop_reason`. No external requests are involved. Native token accounting still depends on the loaded checkpoint's tokenizer and embedded chat template.

## Security and correctness

- The normal local-service bearer-key and same-origin checks are retained.
- Invalid requests are rejected before model loading.
- Tool call IDs must pair correctly with tool results; clients execute tools, not Nextora.
- Ordinary admission, model leases, queue limits, context budgets, cancellation and hardware selection remain unchanged.
- Streaming must be implemented separately with a documented event-conversion state machine and end-to-end tests before claiming Claude Code support.

Run local synthetic HTTP checks with:

```bash
cargo build --locked -p nextora-engine
python scripts/validate-anthropic-api.py --binary target/debug/nextora --output artifacts/anthropic-api.json
```

These are synthetic CPU correctness checks, **not** proof of interoperability with a specific agent client, pretrained tool-calling quality or RX 9070 XT speed.
