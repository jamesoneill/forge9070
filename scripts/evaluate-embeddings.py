#!/usr/bin/env python3
"""Evaluate ranked retrieval from Nextora or exported token states. No model download."""
import argparse
import http.client
import json
import math
import os
from pathlib import Path


def require(test, message):
    if not test:
        raise ValueError(message)


def vector(row):
    require(isinstance(row, list) and 1 <= len(row) <= 65536 and
            all(type(x) in (int, float) and math.isfinite(x) for x in row), "invalid vector")
    return row


def unit(row):
    length = math.hypot(*vector(row))
    require(0 < length < math.inf, "null or nonfinite norm")
    return [x / length for x in row]


def pool(record, method):
    rows, mask = record['states'], record['mask']
    require(isinstance(rows, list) and isinstance(mask, list) and len(rows) == len(mask)
            and all(type(i) is int and i in (0, 1) for i in mask) and any(mask), "invalid attention mask")
    width = len(vector(rows[0]))
    require(all(len(vector(row)) == width for row in rows), "changing hidden width")
    active = [row for row, valid in zip(rows, mask) if valid]
    if method == "last":
        return unit(active[-1])
    if method == "first":
        return unit(active[0])
    require(method == "mean", "unknown pooling")
    return unit([math.fsum(col) / len(active) for col in zip(*active)])


class Local:
    def __init__(self, args):
        self.args = args
        self.width = None
        self.resolved = None

    def __call__(self, record, is_query):
        text = record["text"]
        require(isinstance(text, str) and text.strip(), "empty input")
        if is_query and self.args.instruction:
            text = f"Instruct: {self.args.instruction}\nQuery:{text}"
        body = json.dumps(dict(model=self.args.model, input=text, encoding_format="float")).encode()
        require(len(body) <= 1024**2, "input exceeds 1 MiB")
        headers = {"Content-Type":"application/json"}
        if self.args.auth:
            key = os.getenv("NEXTORA_API_KEY", "")
            require(key.strip() and key.isascii() and key.isprintable(), "invalid NEXTORA_API_KEY")
            headers["Authorization"] = "Bearer " + key
        client = http.client.HTTPConnection("127.0.0.1", self.args.port, timeout=120)
        try:
            client.request("POST", "/v1/embeddings", body, headers)
            response = client.getresponse()
            require(response.status == 200, f"embedding request failed with HTTP {response.status}")
            raw = response.read(4 * 1024**2 + 1)
            require(len(raw) <= 4 * 1024**2, "oversized embedding response")
            doc = json.loads(raw)
        finally:
            client.close()
        require(doc["object"] == "list" and doc["pooling"] == "last_token_l2"
                and isinstance(doc["data"], list) and len(doc["data"]) == 1, "unexpected pooling or item count")
        item = doc["data"][0]
        require(item["object"] == "embedding" and item["index"] == 0, "invalid embedding response")
        resolved = doc["model"]
        require(isinstance(resolved, str) and resolved.strip(), "missing resolved model")
        if resolved != self.args.model:
            route = doc["routing"]
            require(route["requested_model"] == self.args.model and route["selected_model"] == resolved,
                    "unverified model alias")
        row = vector(item["embedding"])
        require(abs(math.hypot(*row) - 1.0) <= 1e-4, "endpoint returned non-unit vector")
        identity = (resolved, len(row))
        if self.resolved is None:
            self.resolved = identity
        require(self.resolved == identity, "resolved model or width changed")
        return unit(row)


def evaluate(data, encode, k):
    docs, queries = data["documents"], data["queries"]
    require(isinstance(docs, list) and 2 <= len(docs) <= 4096 and isinstance(queries, list)
            and 1 <= len(queries) <= 4096 and type(k) is int and 1 <= k <= len(docs), "invalid size or k")
    ids = [row["id"] for row in docs]
    require(all(isinstance(i, str) and i.strip() for i in ids) and len(set(ids)) == len(ids),
            "invalid or duplicate document ID")
    labels = []
    for query in queries:
        gold = query["relevant"]
        require(isinstance(gold, list) and gold and all(isinstance(i, str) for i in gold)
                and len(gold) == len(set(gold)) and set(gold) <= set(ids), "invalid relevance labels")
        labels.append(set(gold))
    vectors = [encode(row, False) for row in docs]
    width = len(vectors[0])
    require(all(len(v) == width for v in vectors), "inconsistent document dimensions")
    mrr = recall = ndcg = ties = 0
    for query, gold in zip(queries, labels):
        q = encode(query, True)
        require(len(q) == width, "inconsistent query dimensions")
        ranking = sorted(((math.fsum(a*b for a,b in zip(v,q)), name)
                          for v, name in zip(vectors, ids)), key=lambda row: (-row[0], row[1]))
        ties += ranking[0][0] == ranking[1][0]
        positions = [n for n, (_, name) in enumerate(ranking[:k], 1) if name in gold]
        recall += len(positions) / len(gold)
        mrr += 1 / positions[0] if positions else 0
        dcg = sum(1 / math.log2(n+1) for n in positions)
        ndcg += dcg / sum(1 / math.log2(n+1) for n in range(1, min(k, len(gold)) + 1))
    n = len(queries)
    return {"schema":"nextora.embedding-eval.v1", "documents":len(docs), "queries":n, "width":width,
            "k":k, "mrr_at_k":mrr/n, "recall_at_k":recall/n, "ndcg_at_k":ndcg/n, "top_score_ties":ties}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model")
    mode.add_argument("--pool", choices=["last","first","mean"])
    parser.add_argument("--instruction")
    parser.add_argument("--port", type=int, default=9070)
    parser.add_argument("--auth", action="store_true")
    parser.add_argument("-k", type=int, default=1)
    args = parser.parse_args()
    if args.pool and (args.auth or args.instruction):
        parser.error("offline states must already incorporate any query instruction")
    if not (1 <= args.port <= 65535) or (args.model is not None and not args.model.strip()):
        parser.error("invalid port or empty model ID")
    try:
        with args.dataset.open("rb") as stream:
            raw = stream.read(32 * 1024**2 + 1)
        require(len(raw) <= 32 * 1024**2, "dataset exceeds 32 MiB")
        encode = Local(args) if args.model else lambda record, _: pool(record, args.pool)
        report = evaluate(json.loads(raw), encode, args.k)
        report.update(source="loopback" if args.model else "exported_states", pooling=args.pool or "last",
                      query_instruction=bool(args.instruction))
    except (TypeError, KeyError, ValueError, OverflowError, RecursionError, OSError, http.client.HTTPException) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
