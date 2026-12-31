# E3a — Evaluating semantic conversation recall

**Decision.** Prototype a local multilingual encoder behind an explicit opt-in.
Keep E2c as the default. The experiment found more of the requested messages,
but vector scores alone did a poor job of telling us when to return nothing.
Before showing semantic evidence to a model, we need both a reliable way to
abstain and a way to reopen citations without literal query matches.

## What we measured

[The fixture](../tests/services/test_semantic_recall.py) creates an encrypted
SQLite database with a temporary in-memory key, builds the E2 index and runs
the approved-search retrieval path directly. It uses synthetic data only.
There are 16 eligible one-turn chats with two speakers each, an empty
destination and five ineligible chats. The ineligible chats contain the same
marker in a different workspace, a private chat, another folder, a chat with
memory disabled and a local-only chat. The fixture checks the complete set of
messages passed to the encoders against the allowed corpus before encoding.

Each of 20 positive queries has one designated message. The other speaker in
the same chat can be a plausible distractor. Five more queries have no valid
answer, including a near-miss ticket number, an absent phrase and the marker.
Rank is measured against the designated chat and speaker. Every returned
source ID must also resolve to the correct turn and role under live policy.

- **E2c** runs `search_for_recall(..., collect_evidence=True)` with the
  existing five-result limit and the optional SQLite index installed.
- **Hash** uses Geist's 256-dimensional `geist-feature-hash-v1` from memory
  search. The tokenizer uses ASCII words and character fragments. A message
  without any such features can have a zero vector.
- **E5** uses [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3).
  Following the [model card](https://huggingface.co/intfloat/multilingual-e5-small),
  prefix each input with `query: ` or `passage: `, mean-pool over non-padding
  tokens and normalize the 384-dimensional vectors.
- Both vector methods rank the same 32 messages in memory by positive cosine
  similarity. The two hybrids keep E2c's order, then fill any remaining slots
  with distinct vector candidates. Explicit phrases keep only E2c results.
  No confidence threshold was fitted.

## Observations

One Windows x64 CPU run using Python 3.11.9, SQLite 3.45.1, Torch 2.6.0+cpu,
Transformers 4.57.6 and four OpenMP threads. MRR@5 is mean reciprocal rank,
counting a miss as zero. The last quality column counts unanswered queries
that nevertheless produced at least one candidate.

| Method | First / 20 | Top five / 20 | MRR@5 | False returns / 5 | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| E2c | 8 | 8 | 0.400 | 0 | 3.46 |
| Hash | 13 | 15 | 0.679 | 5 | 0.40 |
| E2c + Hash | 13 | 15 | 0.679 | 4 | 3.70 |
| E5 | 17 | 20 | 0.917 | 5 | 11.70 |
| E2c + E5 | 18 | 20 | 0.942 | 4 | 16.82 |

| First-place hits | Literal / 4 | IDs / 4 | Paraphrases / 6 | Contrasts / 3 | Cross-language / 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| E2c | 4 | 4 | 0 | 0 | 0 |
| Hash and E2c + Hash | 4 | 4 | 3 | 2 | 0 |
| E5 | 4 | 3 | 5 | 2 | 3 |
| E2c + E5 | 4 | 4 | 5 | 2 | 3 |

Keeping lexical matches first recovered the identifier missed by E5.
E5 found all three cross-language targets (English queries against Spanish,
German and Japanese). Both hybrids respected the absent exact phrase. They
still returned unrelated eligible messages for the other four negatives.
No restricted message entered the candidate set.

Among non-phrase queries with no E2c results, the strongest negative E5
score was 0.8295. The weakest correct first-place hit scored 0.7936. Rejecting
everything at or below 0.8295 would lose three correct first-place hits.
The analogous hash scores were 0.2535 and 0.1503, with two correct hits lost.
These are diagnostics on the fixture. Do not ship these values as thresholds.

The median covers one retrieval per query across all 25 queries. Vector
timings include query encoding and a linear scan of precomputed vectors.
Hybrids time both branches serially, even for phrase probes. E2c includes SQL
and transcript decryption. Source resolution, approvals, generation and UI
are outside the timer. A production vector path would also pay for scope
queries, vector decryption and fresh transcript verification.

Loading E5 including Python imports took 10.44 s and increased process RSS
by about 486 MiB before the first inference. This is a single sample, not
peak memory. Encoding the 32 passages took 150 ms for E5 and 1.5 ms for
hashing. Packed float32 vectors occupied 49,152 and 32,768 bytes respectively.
At one million messages, E5 alone would require 1.43 GiB before metadata,
encryption and any chunking. The experiment persists no vectors.

The cases deliberately stress differences in wording. Some have other
plausible answers, and only one answer is labeled. The corpus is tiny and
contains no long threads. These results measure candidate retrieval under
fixed queries. They do not estimate user hit rates, answer accuracy, large
index latency or the likelihood that a chat model chooses useful keywords.

## Integration requirements

1. **Local provider.** Keep the encoder independent of the chat model.
   Require consent before model acquisition. Verify the pinned model,
   tokenizer and license before distribution. Support cancellation, resource
   limits and E2c fallback if the encoder is absent or unavailable. No remote
   embedding service or automatic download. Leave memory search unchanged.
2. **Local index.** Evaluate a separate disposable encrypted SQLite table.
   Bind each message vector to workspace, chat, stable turn identity, role,
   content revision, model revision and encoding configuration. Never reuse
   vectors across revisions. Invalidate on edits, deletion and policy changes.
   Keep derived data out of sync, exports, logs and plaintext temporary files.
   Rebuild in bounded batches only while unlocked. Measure a scoped linear
   scan before adding a vector database. E2's negative trigram filters cannot
   exclude semantic candidates because the wording may differ entirely.
3. **Retrieval.** Apply the destination's live SQL scope before loading
   vectors. Preserve one-time query approval, local-only exclusions, date
   bounds, cancellation and a shared transcript budget. Combine and deduplicate
   the two shortlists, re-read original messages and return partial coverage
   when appropriate. Keep exact phrases strict. Evaluate strict handling of
   missing identifiers, and calibrate abstention on a larger held-out set
   with near misses, conflicting decisions, multiple languages and long chats.
4. **Citations.** The regression test shows that `resolve_recall_source`
   accepts a still-authorized source while `resolve_citation` rejects the
   same reference if the saved query only paraphrases it. The latter replays
   lexical matching. Introduce a versioned, server-recorded semantic evidence
   reference before enabling those results. Reopen only the exact source
   from the saved successful tool call, checking scope, dates, role and
   original content again. Retain lexical replay for legacy records. Reject
   edited, ambiguous, deleted or revoked sources. Never use nearest-neighbor
   search to substitute a different message when a citation is opened.

## Reproduce offline

With Geist's backend test environment, run the following from the repository
root. The default run compares E2c, hashing and their hybrid without weights.
It also tests saved citation replay and revocation.

```sh
python -m pytest -q -s --disable-warnings --tb=short tests/services/test_semantic_recall.py
```

For the full comparison, use an environment with the existing
`local-transformers` extra and an explicitly provisioned local directory
at the linked revision. Use a dedicated directory containing only ordinary
files (no symlinks). A full Hub checkout with extra files such as a README
will fail verification. The managed directory created by the explicit
[`geist history-encoder download`](local-history-encoder.md#operator-controls)
command is also accepted. Only `.cache` and `.geist-artifact.json` may
accompany the five pinned files. These are `config.json`, `tokenizer.json`,
`tokenizer_config.json`, `special_tokens_map.json` and `model.safetensors`.
The measured weights had SHA-256
`1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477`.
The test reads only local model files and disables remote model code.
An invalid configured path fails the run. No model files belong in Git.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:OMP_NUM_THREADS = "4"
$env:GEIST_E5_DIR = "C:\models\multilingual-e5-small"
python -m pytest -q -s --disable-warnings --tb=short tests/services/test_semantic_recall.py
```
