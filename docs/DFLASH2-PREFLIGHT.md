# DFlash2 target checks

Use an existing Nextora binary and local metadata from a [DFlash2 draft](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2/blob/main/config.json).

```sh
nextora inspect --model target.gguf --ctx 4096 > target.json
python scripts/dflash2-check.py --inspect target.json --draft-config config.json
python scripts/test-dflash2-check.py
```

Exit 0 means the bounded geometry checks passed. Exit 1 flags incompatibility. Exit 2 indicates invalid input. The target tap implementation in model.rs requires dense qwen3, so a qwen4exp target is flagged even with matching dimensions. The byte estimate covers F32 verification outputs and status only. Draft parameters, actual weights, vocabulary identity, position encoding and layer semantics still need validation. No weights or remote code are loaded. Nextora still needs a native DFlash2 draft executor.

Optional `--trace trace.json` checks a greedy continuation from a separate reference run. Omit the initial committed anchor and terminal EOS. Each block starts at the zero-based output offset. Supply at most block size minus one proposals and the target argmax after each preceding proposed prefix. A mismatch commits one target correction and discards later rows before restarting. Only counts are printed.

```json
{"greedy":[1,2,3,4],"blocks":[{"offset":0,"draft":[1,7,9],"target":[1,2,8]},{"offset":2,"draft":[3,4],"target":[3,4]}]}
```
