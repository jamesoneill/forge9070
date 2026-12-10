# Compare pooling and retrieval

For a local server running with `--hidden-embeddings`, use a labelled dataset and an exact registered model ID or alias. The client contacts 127.0.0.1 only. Add `--auth` to send the bearer key from NEXTORA_API_KEY. The optional instruction follows the [Qwen3 Embedding query convention](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) and applies only to queries. No tokens are appended manually.

```json
{"documents":[{"id":"a","text":"A robin is a bird."},{"id":"b","text":"A beetle is an insect."}],"queries":[{"text":"Which creature has feathers?","relevant":["a"]}]}
```

```sh
python scripts/evaluate-embeddings.py labels.json --model local-id --instruction "Find passages answering the question." -k 1
python scripts/test-evaluate-embeddings.py
```

Offline evaluation works independently of the endpoint. Replace each text field with per-token hidden states and a padding mask, as below. Export hidden states from the same checkpoint and tokenisation for fair comparisons. Include any instructions before exporting.

```json
{"documents":[{"id":"a","states":[[1,0],[0,1]],"mask":[1,1]},{"id":"b","states":[[0,1],[1,0]],"mask":[1,1]}],"queries":[{"states":[[0,1]],"mask":[1],"relevant":["a"]}]}
```

```sh
python scripts/evaluate-embeddings.py states.json --pool last
python scripts/evaluate-embeddings.py states.json --pool first
python scripts/evaluate-embeddings.py states.json --pool mean
```

The report gives macro-averaged recall, reciprocal rank and binary nDCG at k. Ties sort by document ID. The report counts exact top-score ties so a constant-vector model is detectable. No texts or vectors are included in successful reports. The endpoint must return unit-normalised last-token vectors of stable width from one model. First and mean pooling operate on exported states only. Validate a dedicated embedding checkpoint and retrieval dataset before deployment.
