# Scaling encrypted conversation recall

## Decision for E2a

Keep E1's 128-chat budget in production. An older match can be invisible even
with an exact phrase or a date range. The SQL limit applies before Geist opens
the encrypted history and checks turn dates. Raising the limit trades this gap
for a decryption, JSON parse and message scan per eligible chat.

Use the measurements below as a baseline for evaluating candidate selection
in E2b. E2a adds only a benchmark and this design. It creates no application
tables, changes no permissions and introduces no new search endpoint.
Manual drawer pagination, memory extraction and semantic search are separate.

## Reproduce

From the Geist root with the backend test dependencies, run the small regression
test (257 eligible chats, one sample per query) with the following command.

```sh
python -m pytest -q -s tests/services/test_history_recall_scale.py
```

For 1,000, 10,000 and 50,000 eligible chats use a dedicated process. Allow
several minutes and at least 1 GiB of temporary space. Normal CI runs only the
small fixture.

```sh
GEIST_RECALL_SCALE=1 python -m pytest -q -s tests/services/test_history_recall_scale.py
```

In a fresh PowerShell session, run the following and close the session afterward.

```powershell
$env:GEIST_RECALL_SCALE = '1'
python -m pytest -q -s tests/services/test_history_recall_scale.py
```

The fixture creates a temporary file-backed SQLite database, binds only
`conversation_search.SessionLocal` to it and supplies a fresh in-memory master
key. It writes through the existing encrypted column type and checks the raw
envelope of every history before timing. It disposes the engine and removes
the database on teardown. No account data, external service or model is needed.

- Synthetic chats have 4, 12 or 64 paired turns (75%, 20%, 5%). Repeated
  replies and release-related messages exercise duplicate handling.
- Five probes target a recent ticket, positions 128 and 129 by descending
  chat ID, a mid-history exact phrase competing with recent keyword matches,
  and the oldest chat under a UTC date filter. A sixth probe must return no
  results for a phrase found only in another workspace, a private chat,
  a memory-disabled chat and a local-only chat. These four extra rows are
  outside the eligible count.
- Both modes call `search_for_recall(..., collect_evidence=True)`. Only the
  exhaustive test temporarily raises the scan budget to the eligible row
  count. Both use the same data, SQL scoping, decryption, matching, ranking
  and deduplication. The test asserts ordered source chats, search coverage
  and successful source resolution. It times retrieval only. Seeding, source
  resolution, approval, model calls and UI rendering are outside the timer.

## Baseline results

One Windows x64 run on E1 (`160f27d`), Python 3.11.9, SQLite 3.45.1 and
SQLAlchemy 2.0.38. Cells are median milliseconds over three consecutive
retrievals of each query, rounded to the nearest millisecond. The bounded
run always comes first. The OS cache is left intact.

| Eligible chats | Scan | Recent | 128th | 129th | Older exact | Old date | Restricted |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 128 | 19 | 20 | 13 | 26 | 10 | 16 |
| 1,000 | All | 131 | 143 | 127 | 158 | 78 | 144 |
| 10,000 | 128 | 18 | 13 | 13 | 17 | 11 | 18 |
| 10,000 | All | 1,177 | 994 | 1,000 | 1,520 | 820 | 1,198 |
| 50,000 | 128 | 14 | 12 | 12 | 24 | 12 | 19 |
| 50,000 | All | 5,645 | 4,899 | 4,765 | 6,259 | 3,967 | 6,632 |

At every size, E1 ranked the intended chat first on **2 of 5** positive probes.
It missed the 129th and oldest targets and returned the weaker recent match
for the mid-history query. Scanning all chats ranked **5 of 5** first. Both
modes excluded every restricted result. These cases deliberately straddle the
cutoff. They demonstrate the failure mode without estimating user hit rates.

At 50,000 chats the date-filtered query took about four seconds to evaluate
exhaustively. The scanner must still open each eligible history to check
timestamps. The corpus is synthetic and repetitive, timings are machine
dependent, and three samples cannot characterize tail latency. CI asserts
correctness only. There is no measured index speedup yet.

## Proposed index boundary

The first prototype should answer one question per eligible chat. **Can Geist
safely rule this chat out?** Only a verified negative can skip a transcript.
The encrypted chat remains the sole authority for text, dates, ranking and
citations. An index hit never authorizes access.

Evaluate an encrypted per-chat character trigram filter first. A fixed-size
membership filter can reject rare substrings without storing excerpts, a term
dictionary or a persistent list of which chats share a term. It still requires
a linear pass over eligible filters and may saturate on long chats. Measure
those costs before committing to a format. Compare against decrypting the
histories directly. A plaintext SQLite FTS table would put searchable text
in database pages and journals. Persistent deterministic term lookups would
expose equality and frequency patterns across chats. Neither is proposed here.

For example, the keyword `maple` requires the three-character sequences
`map`, `apl` and `ple`. If any one is definitely absent in a current filter,
the chat cannot contain that keyword. If all are present they might come
from different messages or occur out of order. Recheck the source text.
For keyword mode use only sequences within required terms. A space between
terms is required only in phrase mode. Keep scope, dates and speaker checks
out of the filter.

### E2b — storage and lifecycle, initially off

1. Prototype a disposable local table keyed by a cascading chat reference,
   with a format version, source generation and authenticated encrypted
   payload. Keep the filter fixed size within a version. Bind workspace,
   chat, generation and version to the payload using the existing at-rest
   encryption service with a separate purpose. Reject plaintext payloads.
   Require an active key before creating or updating the index. The legacy
   column types can pass through plaintext when encryption is off.
2. Derive the filter only from searchable user and assistant strings.
   Exclude tool transcripts, hidden instructions, attachments and generated
   summaries. Skip disabled and local-only sources. Keep private and folder
   scopes isolated through the same live SQL predicates as recall.
3. Invalidate in the same transaction as any history mutation. Cover
   `update_chat_history`, the direct media append in `app/services/media.py`,
   edits, imports, restores and bulk writes. Use an independent generation
   that also changes on chat replacement. `memory_revision` advances only
   for completed turns. On deletion, disablement, taint, folder moves or
   ownership changes, remove affected rows transactionally and re-evaluate
   eligibility before rebuilding.
4. Backfill in small cancellable batches with a resumable cursor. Recheck
   ownership, permissions and generation on publish so an old worker cannot
   resurrect a deleted or moved chat. Missing rows are pending work. Retry
   on restart without blocking chat writes. Invalidate on key or format
   changes. Rebuild from accessible histories after unlock. Support dropping
   derived data independently of conversations.

### E2c — selection and verification

- Keep per-call approval and server-selected scope. Apply `_recall_rows`
  and the tool's local-only exclusion **before** loading any filter. Never
  expose index records, raw candidate counts or policy controls to the model.
- A missing, stale, corrupt or unsupported filter means unknown. For a safe
  first implementation, use literal ASCII trigrams for ASCII queries and
  ASCII source text. For Unicode, very short terms or unsupported matching
  rules, include the chat whenever a negative cannot be proven. Preserve
  case-insensitive substring, punctuation, phrase and all-keyword semantics.
  Do not exclude by chat creation date. E1 filters individual turn timestamps.
- Stream possible matches and unknowns through the existing scoped scanner.
  Revalidate access and generation before using evidence. Rank and deduplicate
  across the candidates before numbering. Reopen the original turn through
  the existing content-bound citation resolver. Never synthesize a citation
  or excerpt from the filter.
- Bound work, check cancellation between batches and retain the bounded E1
  path when indexing is disabled or unavailable. Report partial coverage
  whenever eligible work remains or more distinct hits exist. Preserve the
  existing unavailable result for locked or unreadable encrypted history.
  Never report a complete miss from an incomplete index.

## Privacy review and release criteria

Assume an observer can copy the database, journal or backup and an untrusted
caller can supply queries. Protect derived text and enforce current scope
even if the index is stale. A database copy still reveals chat IDs, index
membership and update patterns. A running process may expose access timing.
A compromised unlocked host is outside this at-rest boundary. Deletion
removes live rows and prevents further retrieval. Previous backups and
filesystem remnants follow the storage retention policy.

Keep this cache device-local and out of sync payloads and exports. Log only
aggregate counts, durations and failure categories. Never record terms,
snippets, filters or keys in diagnostics. Avoid plaintext temporary tables,
query caches and disk spill during rebuild.

Before enabling indexed recall:

- Compare against exhaustive search on these fixtures. At complete coverage
  require identical ordered sources, excerpts and citation identities and
  zero restricted results. Exercise Unicode, punctuation, partial words,
  repeated text, undated legacy turns and saturated filters. Confirm the
  drawer is unchanged.
- Test cross-workspace and folder moves, revocation during a search,
  deletion during rebuild, interrupted backfill, key rotation, locked keys,
  swapped or corrupted rows and rollback to E1. Inspect raw storage and
  logs with synthetic markers. Confirm denied rows never reach decryption.
- At each size measure candidates, histories decrypted, latency distribution
  over more repetitions, peak memory, disk growth, write cost and rebuild
  time. Include rare, common and absent terms and histories with long or
  multilingual turns. Require a repeatable improvement over the exhaustive
  scan on selective queries with the same results. If filter decryption
  dominates or incomplete searches hide older hits, revisit the design
  before rollout. Keep enablement reversible.
