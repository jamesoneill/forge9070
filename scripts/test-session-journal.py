"""Offline integrity and crash recovery checks for local chat snapshots."""
import concurrent.futures
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

script = Path(__file__).with_name("session-journal.py")
spec = importlib.util.spec_from_file_location("journal", script)
journal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(journal)


def document(content="Résumé"):
    return json.dumps({"model":"local","messages":[{"role":"user","content":content}],
                       "cache_salt":"aabb","max_tokens":10},ensure_ascii=False,indent=2).encode()


class TestJournal(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.db = Path(temporary.name)/"local file.sqlite"
        self.out = self.db.with_suffix(".json")
        with journal.connect(self.db, init=True):
            pass

    def test_round_trip_and_idempotency(self):
        original = document()
        self.assertTrue(journal.save(self.db, original, 0)["created"])
        self.assertFalse(journal.save(self.db, original, 1)["created"])
        journal.save(self.db, document("Next"), 1)
        self.assertEqual(journal.verify(self.db),{"revision":2,"verified":True})
        journal.restore(self.db,self.out,1)
        self.assertEqual(self.out.read_bytes(),original)
        latest = self.out.with_name("latest.json")
        journal.restore(self.db,latest)
        self.assertEqual(latest.read_bytes(),document("Next"))
        if os.name == "posix":
            for p in (self.db,self.out,latest):
                self.assertEqual(p.stat().st_mode & 0o077,0)

    def test_no_overwrite(self):
        self.out.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            with journal.connect(self.db,init=True):
                pass
        journal.save(self.db,document(),0)
        with self.assertRaises(FileExistsError):
            journal.restore(self.db,self.out)
        self.assertEqual(self.out.read_bytes(),b"original")

    def test_concurrent_writers(self):
        def write(n):
            try:
                return journal.save(self.db,document(str(n)),0)["created"]
            except journal.Invalid:
                return False
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            self.assertEqual(sum(pool.map(write,range(4))),1)
        self.assertEqual(journal.verify(self.db)["revision"],1)

    def test_corrupted_tail_rejects_restore(self):
        journal.save(self.db,document(),0)
        journal.save(self.db,document("Next"),1)
        with journal.connect(self.db,write=True) as db:
            db.execute("UPDATE snapshots SET request=? WHERE revision=2",(document("Altered"),))
        with self.assertRaises(journal.Invalid):
            journal.verify(self.db)
        with self.assertRaises(journal.Invalid):
            journal.restore(self.db,self.out)
        self.assertFalse(self.out.exists())
        journal.restore(self.db,self.out,1)
        self.assertEqual(self.out.read_bytes(),document())

    def test_process_crash_during_open_transaction(self):
        raw = document("state" * 250_000)
        journal.save(self.db,raw,0)
        code = """import os,sqlite3,sys
db = sqlite3.connect(sys.argv[1])
db.execute('PRAGMA cache_size = 8')
db.execute('PRAGMA secure_delete=ON')
db.execute('BEGIN IMMEDIATE')
db.execute('DELETE FROM snapshots')
os._exit(24)"""
        proc = subprocess.run([sys.executable,"-c",code,str(self.db)],timeout=15)
        self.assertEqual(proc.returncode,24)
        self.assertEqual(journal.verify(self.db)["revision"],1)
        journal.restore(self.db,self.out)
        self.assertEqual(self.out.read_bytes(),raw)

    def test_cli_private_output(self):
        raw = document("sensitive string")
        self.out.write_bytes(raw)
        cmd = [sys.executable, str(script),"--db",str(self.db),"save","--expect","0",str(self.out)]
        proc = subprocess.run(cmd,timeout=10,check=True,capture_output=True)
        self.assertNotIn(b"sensitive",proc.stdout+proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["revision"],1)

    def test_invalid_document(self):
        for payload in [b'{"api_key":"x"}',b'{}',b'{"model":"x","model":"y"}',
                        b'{"model":"x","messages":[{"role":"unknown"}]}',b'not json']:
            with self.assertRaises(ValueError):
                journal.save(self.db,payload,0)
        self.assertEqual(journal.verify(self.db)["revision"],0)


if __name__ == "__main__":
    unittest.main()
