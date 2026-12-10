# Experimental Anthropic Messages compatibility

`POST /v1/messages` runs local inference through the same model router,
request queue, context checks and memory limits as Chat Completions. Nextora
supports JSON responses and named server-sent events (SSE). It makes no
request to Anthropic.

## Try a streaming request

Start Nextora with a supported GGUF model. Supply a local bearer key if
configured, then substitute the model ID from `GET /v1/models` or a router
alias in this example.

```bash
curl -N -sS http://127.0.0.1:9070/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer YOUR_LOCAL_KEY' \
  -d '{
    "model":"YOUR_LOCAL_MODEL_ID",
    "max_tokens":128,
    "stream":true,
    "messages":[{"role":"user","content":"How can I replace a config file atomically?"}]
  }'
```

Omit `stream` or set it to `false` to receive one JSON message. The service
uses the loaded model's tokenizer for input and output usage.

## Reading a stream

The adapter follows the [Messages streaming event format](https://platform.claude.com/docs/en/build-with-claude/streaming).
Each SSE event name matches the JSON `type` in its data.

1. `message_start` carries the ID, resolved model, empty content, and input token count.
2. Each content block has an index shared by `content_block_start`,
   `content_block_delta` and `content_block_stop`. Append `text_delta.text`
   in order. For `tool_use`, concatenate `input_json_delta.partial_json`
   and parse it as a JSON object once the block closes.
3. `message_delta` reports the cumulative output token count and stop reason
   (`end_turn`, `max_tokens`, `stop_sequence` or `tool_use`). A matched
   stop sequence is returned separately from the text.
4. `message_stop` ends a successful response. A terminal `error` event
   signals failure after headers. Discard incomplete results and do not
   execute pending tools after an error or disconnection.

Plain text streams during generation. The decoder holds back the final 16
bytes or the longest stop sequence, whichever is larger, so short answers
may arrive in one delta. When tools are enabled, the server buffers generated
content until it can parse the calls and validate tool names and JSON object
arguments. Each call uses one complete argument delta. Clients validate
arguments against their own schemas, authorise and execute tools locally,
then pass each ID back in a matching `tool_result`.

## Supported requests and limits

- Supply `model`, `max_tokens` and a `messages` array. System, user and
  assistant text can be strings or arrays of text blocks.
- Function tool definitions accept `name`, optional `description` and
  `input_schema`. Tool history uses assistant `tool_use` blocks followed by
  user `tool_result` blocks. Keep user text and tool results in separate turns.
- Optional controls include `temperature`, `top_p`, `stop_sequences` and
  `tool_choice.type` of `auto` or `none`.
- Unsupported top-level fields, extended thinking, images, audio, hosted tools,
  forced tool choices and eager argument streaming return HTTP 400 before SSE.
  The adapter asks the chat template to disable thinking and excludes native
  reasoning fields from the response.
- Authentication, same-origin checks and errors before the stream opens use
  Nextora's native HTTP conventions. The existing Chat Completions route
  retains its own protocol. Claude Code and provider SDK compatibility remain
  unverified.

## Synthetic CPU checks

```bash
cargo test --locked -p nextora-engine --lib server::anthropic
cargo build --locked -p nextora-engine
python scripts/validate-anthropic-api.py --binary target/debug/nextora --output artifacts/anthropic-api.json
```

The fixtures exercise framing, stop sequences, generated tools, error
handling and chat round trips. They do not measure pretrained model quality
or physical GPU performance.
