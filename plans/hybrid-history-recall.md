# E3d hybrid conversation recall

## Operator controls

This experimental backend option is off by default. It affects only approved
`history.search` evidence. It leaves drawer search, memory retrieval, tool
arguments and standing-grant policy unchanged. It adds no settings UI.

1. Provision and check [the local E5 encoder](local-history-encoder.md).
2. With the application storage key unlocked, run
   `geist history-index build --semantic --data-dir /path/to/geist-data`.
   See [index maintenance](semantic-history-index.md) for exclusions, retry
   and storage costs. Also build the ordinary lexical index to cover more
   than the newest 128 eligible chats.
3. Start Geist with `GEIST_SEMANTIC_RECALL=1`. The approval notice explains
   that keyword searches may share a related passage with the active model.
   Each invocation still requires its own approval. There is no network
   embedding service, automatic download or automatic indexing.
4. Rebuild after changes. Unset the variable and restart to disable and
   release the encoder. Stop the service before removing model files.
   Clearing vectors and removing the model are independent operations.
   Neither removes previously saved references.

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
also exercises three disjoint synthetic sets. Each message has a paraphrase
and an intentionally misleading near miss.

| Dataset | Paraphrases found | Wrong source on positive query | Near misses with results |
| --- | ---: | ---: | ---: |
| Calibration | 1/12 | 0 | 0/12 |
| Follow-up used during tuning | 2/16 | 0 | 0/16 |
| Held out until after tuning | 5/16 | 0 | 2/16 |

The two false returns confused employee records with customer records and
a parking level with a meeting location. The score and lead are experimental
heuristics. Similarity does not establish that the excerpt answers the
question. This small sample shows both missed paraphrases and incorrect
matches. Keep the feature opt-in pending broader evaluation.
