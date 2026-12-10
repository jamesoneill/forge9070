#!/usr/bin/env python3
"""Durable, opt-in local Nextora chat snapshots. No model or network access."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import time

APP_ID = 0x4E585331  # NXS1
LIMIT = 16 * 1024 * 1024
ZERO = bytes(32)
FIELDS = set(("model messages tools tool_choice parallel_tool_calls max_tokens max_completion_tokens "
              "stream stream_options stop temperature top_p seed frequency_penalty presence_penalty "
              "n user cache_salt chat_template_kwargs").split())


class Invalid(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise Invalid(reason)


def create(path):
    return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON keys")
    return obj


def validate(raw):
    require(0 < len(raw) <= LIMIT, "request must fit within 16 MiB")
    request = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    require(isinstance(request, dict) and set(request) <= FIELDS, "unknown chat request fields")
    require(isinstance(request.get("model"), str) and request["model"].strip(), "missing model ID")
    messages = request.get("messages")
    require(isinstance(messages,list) and 1 <= len(messages) <= 4096 and all(
        isinstance(m,dict) and m.get("role") in ("system","developer","user","assistant","tool")
        for m in messages), "invalid message history")
    json.dumps(request, allow_nan=False, ensure_ascii=False).encode("utf-8")
    return len(messages)


@contextlib.contextmanager
def connect(path, *, init=False, write=False):
    path = Path(path)
    if init:
        os.close(create(path))
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, "use a private regular database file")
    if os.name == "posix":
        require(st.st_uid == os.geteuid() and not (st.st_mode & 0o077), "database must be owner-only")
    # SQLite needs a writable connection even on a SELECT when it must
    # roll back a hot journal after an unclean process exit. Never auto-create.
    db = sqlite3.connect(path.absolute().as_uri() + "?mode=rw", uri=True, isolation_level=None)
    try:
        db.execute("PRAGMA trusted_schema = OFF")
        if init or write:
            db.execute("PRAGMA synchronous = FULL")
        db.execute("BEGIN IMMEDIATE" if init or write else "BEGIN")
        if init:
            db.execute(f"PRAGMA application_id = {APP_ID}")
            db.execute("PRAGMA user_version = 1")
            db.execute("""CREATE TABLE snapshots(
                revision INTEGER PRIMARY KEY, saved_ns INTEGER NOT NULL,
                parent BLOB NOT NULL, digest BLOB NOT NULL, request BLOB NOT NULL
            )""")
        require(db.execute("PRAGMA application_id").fetchone()[0] == APP_ID and
                db.execute("PRAGMA user_version").fetchone()[0] == 1, "unrecognised journal")
        yield db
        db.commit()
    finally:
        db.close()  # rolls back any unfinished transaction


def digest(rev, ns, parent, raw):
    return hashlib.sha256(b"Nextora/session/v1" + rev.to_bytes(8,"big") +
                          ns.to_bytes(8,"big") + parent + raw).digest()


def latest(db):
    return db.execute("SELECT coalesce(max(revision),0) FROM snapshots").fetchone()[0]


def read(db, rev):
    row = db.execute("""SELECT saved_ns, parent, digest,
        CASE WHEN length(request) BETWEEN 1 AND ? THEN request END
        FROM snapshots WHERE revision = ?""", (LIMIT, rev)).fetchone()
    require(row is not None and row[3] is not None, "missing or oversized revision")
    ns, parent, actual, raw = row
    require(digest(rev, ns, parent, raw) == actual, "snapshot integrity check failed")
    validate(raw)
    return parent, actual, raw


def save(path, raw, expected):
    count = validate(raw)
    with connect(path, write=True) as db:
        last = latest(db)
        require(last == expected, "stale revision, check the journal before saving")
        previous = ZERO
        if last:
            _, previous, prior = read(db,last)
            if prior == raw:
                return {"revision":last, "messages":count, "created":False}
        ns = time.time_ns()
        rev = last + 1
        db.execute("INSERT INTO snapshots VALUES(?,?,?,?,?)",
                   (rev, ns, previous, digest(rev,ns,previous,raw), raw))
    return {"revision":rev, "messages":count, "created":True}


def verify(path):
    with connect(path) as db:
        require(db.execute("PRAGMA quick_check").fetchone() == ("ok",), "SQLite integrity check failed")
        last, expected = latest(db), ZERO
        for rev in range(1,last+1):
            parent, expected_hash, _ = read(db,rev)
            require(parent == expected, "snapshot chain discontinuity")
            expected = expected_hash
    return {"revision":last,"verified":True}


def restore(path, output, rev=None):
    with connect(path) as db:
        chosen = latest(db) if rev is None else rev
        require(chosen > 0, "no saved revision")
        _, _, raw = read(db,chosen)
    output = Path(output)
    require(output.suffix.lower() == ".json", "use a new JSON file")
    with os.fdopen(create(output), "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return {"revision":chosen, "restored":True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,required=True,help="one local SQLite file per conversation")
    commands = parser.add_subparsers(dest="action",required=True)
    commands.add_parser("init")
    commands.add_parser("verify")
    put = commands.add_parser("save")
    put.add_argument("--expect",type=int,required=True,help="last known revision, initially zero")
    put.add_argument("request",type=Path)
    get = commands.add_parser("restore")
    get.add_argument("--revision",type=int)
    get.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    try:
        if args.action == "init":
            with connect(args.db, init=True):
                result = {"revision":0}
        elif args.action == "save":
            with args.request.open("rb") as stream:
                raw = stream.read(LIMIT+1)
            result = save(args.db,raw,args.expect)
        elif args.action == "verify":
            result = verify(args.db)
        else:
            result = restore(args.db,args.output,args.revision)
        print(json.dumps(result))
    except Invalid as error:
        raise SystemExit(str(error)) from None
    except (OSError, sqlite3.Error, ValueError, TypeError, OverflowError, RecursionError) as error:
        raise SystemExit("Session operation failed (" + type(error).__name__ + ")") from None


if __name__ == "__main__":
    main()
