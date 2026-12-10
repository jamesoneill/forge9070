# Automatic context summaries for a local client

Call the request preparer before each chat generation. It uses Python 3.10+ and Nextora's existing loopback APIs. The server and other clients retain their existing behaviour.

```bash
python scripts/auto-summary.py chat.json --output ready.json --trigger 80 --target 60 --keep 2
```

Supply a Chat Completions request with an exact loaded model ID, `messages` ending in a user or tool message, and a positive `max_tokens`. Use `--port` to change port 9070 and `--auth` to read a bearer key from `NEXTORA_API_KEY`. Only use a trusted local server. The preparer sends the request to 127.0.0.1 and never follows redirects.

The client first calls `/api/context`. The reply reservation comes out of the available context before calculating the percentage. At 80% or higher, the client calls `/api/context/summarize` and asks it to retain the last two user turns including tool history. It requires at most 60% occupancy after compaction, exact leading instructions, unchanged recent messages, an unprivileged summary pair and matching counts from a second preview. Below the threshold it copies the request unchanged.

Pass the resulting JSON to `/v1/chat/completions` using your normal client. Keep the original transcript separately. Generated summaries may omit details. The output is a new plaintext file containing conversation data. Use a private directory and a fresh destination per request. Only aggregate token counts and status go to standard output. If generation fails, the caller should ignore the output and keep the previous request.

Run before the prompt exceeds the model window. Oversized prompts, interrupted tool turns, protected instructions inside the removal range and incomplete summaries fail closed. To tighten the summary limit, pass `--summary-limit 128`. A server with a lower output cap may need a smaller value.

```bash
python scripts/test-auto-summary.py -v
```

The tests include a local HTTP double. Check summary fidelity separately with the target model.
