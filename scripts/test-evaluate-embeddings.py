import json
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

m = runpy.run_path(str(Path(__file__).with_name("evaluate-embeddings.py")))


class Test(unittest.TestCase):
    def test_pooling(self):
        rows = dict(states=[[99,99],[1,0],[0,1],[88,88]], mask=[0,1,1,0])
        self.assertEqual(m["pool"](rows,"last"), [0,1])
        self.assertEqual(m["pool"](rows,"first"), [1,0])
        self.assertAlmostEqual(m["pool"](rows,"mean")[0], 2**-0.5)
        for mask in [[0]*4, [1], [1,1,-1,1], [True]*4]:
            with self.assertRaises(ValueError):
                m["pool"](dict(rows, mask=mask), "last")

    def test_labels(self):
        data = dict(documents=[dict(id="a", v=[1,0]),dict(id="b", v=[0,1]),dict(id="c", v=[-1,0])],
                    queries=[dict(v=[1,0], relevant=["b","c"])])
        run = lambda: m["evaluate"](data, lambda row, _:row["v"], 2)
        result = run()
        self.assertEqual(result["recall_at_k"], .5)
        self.assertEqual(result["mrr_at_k"], .5)
        self.assertAlmostEqual(result["ndcg_at_k"], .38685280723454163)
        data["queries"][0]["relevant"] = ["missing"]
        with self.assertRaises(ValueError):
            run()

    @patch("http.client.HTTPConnection")
    def test_instruction_and_alias(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 200
        doc = dict(object="list",pooling="last_token_l2",model="resolved",
                   routing=dict(requested_model="alias", selected_model="resolved"),
                   data=[dict(object="embedding",index=0,embedding=[0,1])])
        response.read.return_value = json.dumps(doc).encode()
        encode = m["Local"](SimpleNamespace(auth=False, model="alias", port=9070, instruction="Rank articles"))
        for is_query, expected in [(False, "sample"), (True, "Instruct: Rank articles\nQuery:sample")]:
            self.assertEqual(encode(dict(text="sample"),is_query), [0,1])
            self.assertEqual(json.loads(connection.return_value.request.call_args.args[2])["input"], expected)
        for v in [[1,1],[0,0,1],[float('nan'),0]]:
            doc["data"][0]["embedding"] = v
            response.read.return_value = json.dumps(doc).encode()
            with self.assertRaises(ValueError):
                encode(dict(text="abc"), False)


if __name__ == "__main__":
    unittest.main()
