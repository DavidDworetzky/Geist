# E3c encrypted semantic history index

This adds local maintenance for [the optional E5 encoder](local-history-encoder.md).
No startup task, sync record, HTTP endpoint or model tool builds or reads the
new cache. Search, rankings, approvals and citations retain their E2 behavior.

## Operation

Use an initialized local SQLite database and the same unlocked storage key
as Geist. The model comes from the regular `history-encoder` store. Use the
same model home for both commands. The explicit data directory selects the
database. Building never downloads a model.

```sh
geist history-encoder check
geist history-index build --semantic --data-dir /path/to/geist-data
geist history-index clear --semantic --data-dir /path/to/geist-data
```

Run one maintenance command at a time. A build walks the default workspace
from the beginning. It reports chats built, already current and deferred.
Exit 1 means some work was deferred. A missing key, unavailable encoder or
database failure stops the run. Ctrl+C leaves earlier commits intact. Rerun
to retry pending work and pick up edits, including changes behind the cursor.
A permanently oversized chat will keep reporting as deferred.

Clear removes the semantic table and its triggers for the database without
requiring the model or storage key. It preserves chats, weights and lexical
filters. Removing encoder weights does not clear vectors. Omitting
`--semantic` still selects the [lexical index](encrypted-history-index.md).
Clear disposable caches before partial database restores or downgrades.

## Storage and lifetime

- Maintenance shares E2's eligibility and transactional trigger definitions.
  It includes memory-enabled public and private chats and owned folders.
  It excludes other workspaces, foreign folders and local-only chats.
  Raw writes, replacements, edits, deletions and scope changes invalidate
  the affected chat in the same transaction. Missing or modified triggers
  force a rebuild of that cache on the next pass.
- Each pending chat in `history_semantic` gets a random 16-byte generation.
  Read one source and release the connection before CPU inference. Publish
  one complete chat conditional on that generation and live eligibility.
  Recheck the active key before inference batches and publication. A revoked
  or replaced chat loses its reservation. No background worker runs.
- Only nonblank user and assistant text goes to the encoder. Start with
  spans of at most 1,536 Unicode code points, eight per batch. Bisect on
  token overflow, preserving offsets. Defer unreadable histories and
  chats exceeding 1,024 passages without storing a partial result.
- Encrypt and authenticate each chat with Geist's storage envelope and
  a separate `history_semantic.payload` subkey. Associated data binds the
  workspace, chat, generation, format version, chunk size and E5 passage
  recipe including the pinned revision. Change the version if the record
  format, role mapping, source identity or splitting algorithm changes.
  Failed authentication or validation schedules replacement.
- Each encrypted record holds the existing citation source digest (turn ID
  or legacy position, original message pair, timestamp, role and owner),
  turn position, role, half-open character offsets and 384 little-endian
  float32 values. The 1,581 bytes per passage exclude envelope and SQLite
  overhead. IDs of chats and workspaces, generation, version, pending state
  and approximate volume remain visible. Whole database backups include the
  encrypted cache. Clearing it does not securely erase old database pages.

## Offline scan baseline

```sh
GEIST_RECALL_SCALE=1 python -m pytest -q -s tests/services/test_history_index.py::test_scoped_semantic_scan
```

A Windows run with 1,000 synthetic public chats of ten passages each read
15,879,000 encrypted payload bytes in 0.417 seconds (median of three scans).
The existing destination SQL scope excluded a private chat and a folder chat
before loading payloads. This measures a test-only linear scan, including
authentication, decoding, validation and cosine scoring against a fixed unit
vector. It excludes model inference, candidate ranking and transcript reads.
The ordinary test uses eight public chats. Set `GEIST_E5_DIR` as in
[the evaluation](semantic-recall-evaluation.md) to also run the separate
real-encoder backfill test with a long synthetic message.

The [retrieval and citation requirements](semantic-recall-evaluation.md#integration-requirements)
still apply. A cache entry cannot authorize access or prove a citation.
Future retrieval needs live destination and date checks, bounded scans,
original message verification and partial coverage for unavailable rows.
