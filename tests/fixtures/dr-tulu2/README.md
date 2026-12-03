# DR-Tulu2 pinned protocol fixtures

The official metadata and template are unmodified, from
`allenai/DR-Tulu2-4B@bde87918a2252548660c1ed7cdb46bc87fc341d9`.
Prompt/tool descriptions and the upstream Apache 2.0 license are from
`allenai/dr-tulu2@b2ab734c3dc6c3a3925002249b392cd0c769aedc`.
See `source.json` for individual URLs and SHA-256 hashes. No model weights are
included. The upstream license and notices are preserved in `LICENSE`.

`cases.json` is independently rendered with Python Jinja2, using original test
conversations and the upstream template. Tool schemas adapt the upstream
query-only search and webterminal Python signatures. Regenerate with:

```bash
python scripts/reference-dr-tulu2.py
```

The generator requires development-only Jinja2 3.1.6; it does not download
anything or execute the upstream client. Fixtures verify formatting and tool
round trips, not learned research quality or token rates.
