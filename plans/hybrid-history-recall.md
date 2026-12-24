# E3e hybrid conversation recall

## Using recall

In Settings, open **Privacy & Data Protection** and find **Conversation
recall**. The feature is experimental and off by default. Each search
still requires approval before sharing excerpts with the active model.

1. Use a local SQLite workspace with encrypted storage unlocked and the
   existing `local-transformers` runtime. Choose **Download model** and
   confirm to fetch the pinned [multilingual E5 model](local-history-encoder.md)
   (about 488 MB) from Hugging Face. Downloading does not enable indexing.
   You can cancel the download. An existing managed installation works too.
2. Turn on **Semantic recall**. The switch applies immediately and starts
   local keyword and vector indexing. Watch the progress in Settings.
   No conversation goes to an embedding service. See
   [index maintenance](semantic-history-index.md) for exclusions and storage.
3. Ask Geist to recall an earlier decision and review the proposed query.
   A semantic source is marked in the answer's sources list and preview.
   Check the original wording before relying on it.
4. **Rebuild index** regenerates semantic data and verifies keyword filters.
   Turn recall off to stop automatic maintenance and release the encoder.
   **Clear semantic index** and **Remove model** are separate actions.
   Neither removes chats, keyword filters or saved citation references.
   The original keyword search still works. To also remove keyword filters,
   stop Geist and run `geist history-index clear --data-dir /path/to/geist-data`.

## Ownership and maintenance

The local settings operator can read status or issue a validated command
at `/api/v1/recall`. Download requires explicit consent. The API exposes
progress and installation state without raw errors, paths or chat content.
Only the pinned model is managed. Run CLI maintenance with the app stopped.

The SQLite table `history_recall_setting` stores the local workspace choice
outside synced UI preferences. Existing manual setups using
`GEIST_SEMANTIC_RECALL=1` retain retrieval only until explicitly switched
to automatic maintenance. A saved choice takes precedence over that flag.

Each enabled server runs one cancellable background worker. It shares the
serialized CPU encoder with queries. The worker verifies both indexes on
startup, rebuild and storage key change. Every 30 seconds after a pass it
checks for missing or outdated rows, including interrupted reservations.
Triggers invalidate edits and revocations immediately. Failed or locked
passes retry after the same delay. The default workspace can include private
chats and owned folders. Eligibility for indexing never grants access for
a particular destination.

## Selection and verification

Only multiword alphabetic keyword queries qualify. Keep single tokens,
phrases, digits, punctuation, uppercase codes and common English negations
on the lexical path. These checks cannot recognize every identifier or
negation in every language. For exact wording, use phrase mode.

- Check SQLite invalidators and the active key. Limit vector reads to the
  same ordered window as lexical search. Apply destination, workspace,
  folder, memory and local-only restrictions in SQL before reading payloads.
  A lexical filter negative can still produce a semantic match.
- Reuse one serialized CPU encoder, loaded lazily from the managed snapshot.
  Score up to 4,096 passages in up to 1,000 eligible chats. Compare the
  best passages from two distinct messages. Require cosine similarity
  of at least 0.85 with a lead of 0.02, or at least 0.835 with a lead of
  0.05. A lone message must meet the higher threshold.
- Add at most one chat to the lexical shortlist, only when budget permits.
  The combined limit is 128 original transcripts including retries. Recheck
  live scope, source digest, unique message identity, position, speaker,
  character span and UTC dates. The strongest candidate can be outside
  the date range. In that case report partial coverage and abstain.
  No lower-ranked neighbor replaces an unverifiable original.
- Abstain on a semantic-only passage if it contains at least three distinct
  query words and more than half the terms, but misses one or more others.
  Near copies can hide changed subjects or conditions. This check does not
  affect lexical matches or the replay of already saved citations.
- Keep lexical evidence first and deduplicate by speaker and normalized
  full message. The model gets a bounded original excerpt labeled
  `match: semantic`. It never gets embeddings, internal IDs or signatures.
  Missing or corrupt vectors, budget limits or an unavailable model can
  produce partial results. Missing runtime support retains lexical search.
  Cancellation aborts the call. A key change aborts indexed verification.

## Reopening

The server records a `semantic-v1` reference in the successful tool preview.
A dedicated storage subkey authenticates the workspace, destination, run,
normalized arguments, number, source chat, message digest, role and span.
A citation request still contains only the destination, run and number.
Require one completed answer and one successful search. Verify the saved
reference, repeat live access and date checks, and reopen the same span
from a unique current source. No model or index is required. A missing
or changed signing key makes old semantic references unavailable. Legacy
citations still replay lexical matching.

## Synthetic evaluation

Use the [offline E5 settings](semantic-recall-evaluation.md#reproduce-offline)
and run the following on an initialized backend test environment.

```sh
python -m pytest -q -s tests/services/test_semantic_recall.py -k hybrid
```

On the original E3a corpus the opt-in path ranked 12 of 20 target messages
first, including all eight lexical targets. All five absent probes returned
nothing. Lexical search alone found eight targets. The real encoder test
also exercises four disjoint synthetic sets. Each message has a paraphrase
and an intentionally misleading near miss.

| Dataset | Paraphrases found | Wrong source on positive query | Near misses with results |
| --- | ---: | ---: | ---: |
| Calibration | 1/12 | 0 | 0/12 |
| Follow-up used during tuning | 2/16 | 0 | 0/16 |
| E3d holdout after the wording check | 5/16 | 0 | 0/16 |
| Additional E3e cases | 4/8 | 0 | 1/8 |

The new check rejects the previous employee versus customer records and
parking versus meeting level mix-ups. It also rejects a near copy swapping
invoices for receipts. It still confuses a flight delay due to wind with a
cancellation due to fog across languages. The E3d holdout is now a regression
set. These small synthetic results do not establish accuracy on real chats.
A semantic match can be related without supporting the answer.
