# Recover a local conversation

The opt-in Python 3.10+ client stores complete Chat Completions request documents in a private SQLite file. It runs offline and never submits a request, executes tools, changes existing Nextora profiles or copies API keys from the environment.

## First checkpoint

Create a private local directory outside the repository. Use one database per conversation. Choose a drive with device encryption if the history contains sensitive information. On Windows the database inherits directory ACLs. On POSIX the script creates files with mode 0600 and checks the database owner and permissions.

```bash
python scripts/session-journal.py --db /private/chat.sqlite init
python scripts/session-journal.py --db /private/chat.sqlite save --expect 0 request.json
python scripts/session-journal.py --db /private/chat.sqlite verify
```

The request must contain a model and between 1 and 4096 messages with known roles and fit in 16 MiB. Request fields are restricted to Nextora's chat protocol. The client retains exact UTF-8 bytes, including instructions, tool calls, results and cache namespace. A checkpoint may end with an assistant response. Validate the next user or tool turn before generating again.

Save after each completed turn and before any lossy compaction. Pass the last revision returned by the client as the next `--expect` value. A stale writer fails and an identical current request reuses its existing revision. Each new revision costs approximately the size of the whole request. There is no automatic pruning.

## After a restart

```bash
python scripts/session-journal.py --db /private/chat.sqlite verify
python scripts/session-journal.py --db /private/chat.sqlite restore --output recovered.json
```

To recover an older known-good revision, append `--revision 1` or the desired number. Restore verifies that revision's checksum and refuses to overwrite an existing path. Verify checks SQLite integrity and the full revision chain. SQLite requires a writable directory for rollback after a crash, including when the first command after restart is verify or restore. If a restore was interrupted, ignore any partially written export and choose a new destination. The database remains the source of truth.

Recovery restores conversation data. Native KV, sampler state, model weights and in-flight generation are transient. Review any unfinished tool requests before resuming to avoid repeating side effects. SQLite transactions and checksums protect against interrupted writes and accidental damage. They do not encrypt the transcript or authenticate it against a malicious writer. Prompts, tool results and generated text can contain secrets. Keep the database, journal files and exports private. Make a separate backup while the utility is closed.

Run `python scripts/test-session-journal.py -v` for the offline checks, including concurrent writers, corrupted snapshots and abrupt process exit inside a transaction.
