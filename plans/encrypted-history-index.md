# Scaling encrypted conversation recall

## Current behavior

Approved history search can use an explicitly built SQLite cache to cover
up to 50,000 eligible chats while opening at most 128 original histories.
Without a usable cache E1 checks the newest 128 eligible chats. Older
matches may be outside either budget, even with date bounds. The service
reports incomplete coverage. Manual drawer pagination is unchanged.

The E2a baseline below measures the cost of simply raising the transcript
limit. E2b introduces optional filter storage. E2c integrates it into
approved recall and measures the resulting searches.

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
correctness only. The E2b probe below measures candidate selection separately.

## Index boundary

The filter answers one question per eligible chat. **Can Geist
safely rule this chat out?** Only a verified negative can skip a transcript.
The encrypted chat remains the sole authority for text, dates, ranking and
citations. An index hit never authorizes access.

Geist uses an encrypted per-chat character trigram filter. A fixed-size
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

### E2b — optional local storage and maintenance

E2b implements the first filter prototype for the default workspace in a
native SQLite database. Normal startup and search never create the cache.
E2c can read the cache once built. PostgreSQL, drawer search, model
approvals, sync and citation resolution are unchanged. The maintenance
command is local and has no HTTP or model-facing equivalent.

#### Operation

Use the same unlocked key context as the native application. The directory
must already contain an initialized `geist.sqlite3`. No key is accepted on
the command line.

```sh
geist history-index build --data-dir /path/to/geist-data
```

Run again to catch new or changed chats and retry pending work. Each pass
verifies current filters without opening those transcripts. The command
reports aggregate counts for `built`, `current` and `deferred`. Exit code 1
means at least one item needs another pass, for example because a source
changed during construction or could not be decrypted. A missing key stops
a build. Ctrl+C interrupts it and retains committed work. Operators can
clear the derived data and its triggers independently of the original chats,
then run build again for a full rebuild.

```sh
geist history-index clear --data-dir /path/to/geist-data
```

#### Storage and invalidation

- The optional table and triggers are installed in one SQLite transaction.
  They are disposable and separate from the application schema managed by
  Alembic. A missing or changed trigger invalidates the whole cache at the
  next build. Clear before restoring individual tables or downgrading the
  application. Whole-database copies and backups include the encrypted cache.
- Only memory-enabled, non-local-only histories owned by the workspace are
  eligible. A folder must have the same owner. Private chats may need a
  filter for self-recall. Membership never grants cross-chat access. E2c
  must first apply destination-specific SQL scope, including folder and
  local-only policy, and treat any missing row as unknown.
- Version 1 stores one 1,024-byte bit array per chat under the existing
  authenticated encryption service with a dedicated column subkey. The
  workspace, chat ID, random generation and format version are bound to the
  ciphertext. IDs, version, generation and pending status are visible.
  Plaintext, failed authentication and unsupported versions yield unknown.
- Only user and assistant strings supply trigrams. Two bit positions per
  lowercase ASCII trigram allow false positives. Non-ASCII or over 65,536
  total message characters saturate the filter, preserving every candidate.
  Short terms cannot exclude a chat. These conservative decisions need
  measurement on long and multilingual corpora before rollout.
- Writes invalidate synchronously. Chat insert, replacement, history or
  scope updates and deletion remove affected entries, including raw SQL
  and media writes. Folder and owner changes also invalidate. This avoids
  reliance on `memory_revision`, which only advances for completed turns.
- The builder walks eligible IDs in batches of 32. It reserves a fresh
  generation for each missing or invalid entry, opens one source at a time
  outside write transactions and publishes only to a still-eligible pending
  generation. An intervening edit or deletion removes the reservation.
  The service yields a cursor per batch. The CLI starts at the beginning
  to catch earlier invalidations. Pending entries can be retried after
  cancellation, unlock or key rotation. No background thread runs.

#### Scale check

Run only the maintenance and selective probe benchmark as follows.

```sh
GEIST_RECALL_SCALE=1 python -m pytest -q -s tests/services/test_history_recall_scale.py::test_history_filter_scale
```

One Windows run on E2a's synthetic corpus with the same toolchain gave
these single-pass wall times. Each build includes one additional private
chat, excluded by the public destination's SQL scope before opening filters.

| Public chats | DB growth (bytes) | Initial build | Verify existing | Probe | Candidates |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1,380,352 | 1.171 s | 0.040 s | 0.062 s | 1 |
| 10,000 | 13,701,120 | 11.834 s | 0.368 s | 0.411 s | 1 |
| 50,000 | 68,444,160 | 53.049 s | 2.062 s | 2.020 s | 1 |

The probe includes scoping, reading, decrypting and testing every eligible
filter for the phrase `red maple`. It preserved the target just beyond
E1's cutoff. Candidate verification, ranking and model calls are outside
the timer. The linear pass is still costly at 50,000 chats, and common
terms may retain most candidates. These figures establish a prototype
baseline. Integrated retrieval is measured separately below.

### E2c — indexed recall

Building the local cache opts approved `history.search` calls into candidate
selection. Clear it with the command above to return to E1. Search never
creates, repairs or rebuilds the cache. Ordinary recall pages and manual
drawer browsing keep their existing paths. The model receives no index
controls, filter data or candidate counts.

1. For an ASCII query with at least one usable trigram, check for a local
   SQLite cache, its expected columns, the installed invalidation triggers
   and the active key. A missing, disabled or incompatible cache, other
   database backends, short queries and non-ASCII queries use E1. Locked
   encrypted sources retain the existing unavailable result.
2. Filter eligible chat metadata through the live destination policy and
   exclude local-only sources. Left join by workspace and chat so missing
   entries remain candidates. Check up to 50,000 eligible rows in descending
   ID order, in batches of 512. Treat pending, stale, corrupt and unsupported
   filters as unknown. Only authenticated negatives can skip a transcript.
3. Keep at most 128 possible matches or unknowns. After filling those slots,
   keep checking filters until the next possible match or the coverage
   limit. Report partial coverage if any eligible work remains or the
   result limit drops distinct evidence. `scanned_chats` counts covered
   chats, including those ruled out by their filters. Common terms, many
   missing rows or saturated filters can still exhaust the source budget.
4. Reapply scope and load only the selected original histories. E1 still
   checks phrases, keywords, UTC turn dates and speaker roles, ranks and
   deduplicates matches and generates the source references. Saved
   citations recheck access and content independently when opened.

The reader compares SQLite's connection-local `PRAGMA data_version` across
the operation and rechecks the storage key. A concurrent commit can
invalidate the selection even when it changes unrelated data. Before
source loading this restarts with a fresh scoped E1 scan. A concurrent
cache removal can also trigger that fallback. Database lock and I/O
errors propagate.

After loading, discard stale evidence. If both scans fit within 128
transcripts, recheck the original candidate IDs once under fresh scope.
Report only those freshly verified chats and mark coverage partial because
new matches may have been missed. If the budget is insufficient or another
write intervenes, return an empty partial page. A key change fails closed.
Cancellation is checked during filtering and source verification.

#### Reproduce the integrated benchmark

```sh
GEIST_RECALL_SCALE=1 python -m pytest -q -s tests/services/test_history_recall_scale.py::test_indexed_recall_scale
```

Use the PowerShell environment setting above on Windows. The small CI case
uses one repetition and checks exact page equality without timing gates.
The full run compares five samples per query on the same synthetic corpus
with the same toolchain as E2a. Selective (`red maple`) and absent
(`restricted canary`) results must equal exhaustive search, including
excerpts, order, source identities and coverage. The common query
(`worker`) compares against the 128-chat E1 path because both modes
reach the source cap. Timings include scoping, filter access where
applicable, source loading and ranking. Model calls are outside the timer.

#### Measurements

One Windows x64 run, median milliseconds. Each pair shows the reference
followed by indexed recall. The test prints all samples as well.

| Eligible | Selective | Absent | Common |
| ---: | ---: | ---: | ---: |
| 1,000 | 92 → 33 | 130 → 34 | 29 → 38 |
| 10,000 | 920 → 325 | 1,267 → 340 | 32 → 39 |
| 50,000 | 4,242 → 1,775 | 5,835 → 1,569 | 27 → 38 |

At every size indexed recall opened one source for the selective phrase,
zero for the absent phrase and 128 for the common term. At 50,000 the
selective query took 1.48–1.92 seconds across the five runs. Reading
filters remains linear. The common query paid extra work without gaining
coverage. These synthetic timings do not predict performance for a user's
own history, particularly with many saturated filters.

Separately, the test samples peak Python allocations during one indexed
selective search with `tracemalloc` and times one transaction re-encrypting
32 unchanged histories before and after installation. This excludes native
SQLite buffers. The single write samples illustrate scale and are too noisy
to estimate a typical incremental write cost.

| Eligible | Peak Python bytes | Write before / after (ms) |
| ---: | ---: | ---: |
| 1,000 | 1,342,263 | 5.70 / 5.71 |
| 10,000 | 1,351,315 | 6.36 / 6.14 |
| 50,000 | 1,368,843 | 5.11 / 6.63 |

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

Keep these checks in place as indexed recall evolves.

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
