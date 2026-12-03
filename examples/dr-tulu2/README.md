# DR-Tulu2 research profile

Read [the native integration guide](../../docs/DR-TULU2.md) before using this
profile. The model file is not bundled or downloaded. `router.json` registers
one CPU research specialist with an 8,192-token context and one sequence.
Its 8 GiB host reservation budget is an example, not a fit guarantee; choose
limits appropriate to available host RAM and keep an OS/application margin.

`request.json` adapts the pinned official query-only search/webterminal interface
and research prompt. The example changes the prompt's tool-call budget from
150 to 8 and inserts a question placeholder. The calling client must enforce
that budget and implement the tool handlers; the native server only proposes
calls. Preserve returned `reasoning_content`, `tool_calls` and IDs when sending
tool results. The request is text-only and reserves 1,024 output tokens.

The prompt and tool descriptions originate from Ai2's Apache 2.0 DR-Tulu2
client. Original files, license and pinned hashes are under
[the source fixture directory](../../tests/fixtures/dr-tulu2/README.md).
No learned research score or physical GPU throughput is implied by this profile.
