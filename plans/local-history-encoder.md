# E3b — Optional local history encoder

[The E3a evaluation](semantic-recall-evaluation.md) found that multilingual E5
could retrieve paraphrases, but also returned unrelated candidates. This step
makes the encoder reusable and independently testable. Installing it does
**not** change `history.search`, drawer search, memory embeddings or citations.
No conversations are indexed or sent anywhere. There is no new HTTP endpoint.

## Operator controls

Use the Geist CLI in an environment with the existing `local-transformers`
extra. The encoder runs on CPU. A base installation can manage the files
without loading PyTorch. Run one maintenance command at a time.

```sh
geist history-encoder status
geist history-encoder download
geist history-encoder check
geist history-encoder remove
```

- `status` reports the pinned model, revision, expected bytes, managed
  installation state and whether the Python modules are discoverable. An
  installed snapshot uses a lightweight manifest, filename, link and
  size check. Use `check` for full digest verification. A snapshot with
  same-size corruption can still appear installed. If verification fails,
  remove the snapshot before downloading again. A failed integrity check
  during an explicit download clears the cached installation record. When
  files exist without a trusted record, the manager performs full digest
  verification before recovering them, even during status or removal.
  Discoverable modules do not guarantee that their native libraries load.
- Only `download` requests network access. It explicitly requests five files
  from the [MIT-licensed revision](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)
  (487,725,595 bytes plus local metadata) through the existing model manager
  with Hub authentication disabled. It uses the manager's capacity check,
  staging directory and completion manifest. A failed verification prevents
  publication. Rerun the command after an interrupted download. The retry
  keeps the Hub cache and discards incomplete files named after pinned inputs.
  If unexpected files prevent a retry, inspect the partial download before
  using `geist history-encoder remove` to clear the model and staging area.
  Background cancellation covers verification until the install commits.
  The CLI verifies an existing installation synchronously. Interrupt it
  with Ctrl+C. This check has no background download to cancel.
- `check` uses a fixed, synthetic query. Success reports 384 dimensions.
  Missing files, a missing runtime, invalid output or a load failure result
  in a nonzero exit. The command never prints an embedding or a transcript.
- `remove` clears this managed artifact and its partial download. It does not
  remove separately provisioned benchmark files or unrelated chat models.
  A running consumer must close its own instance to release loaded weights.

The store lives under `history-encoder` within the normal model home
(`GEIST_MODEL_HOME`, or the data directory's `models` directory by default).
It has a separate inventory because a text encoder cannot serve as a chat,
speech or inference-server model. The default model catalog, chat agents,
legacy model copy script and application startup are unchanged.

## Provider contract

`HistoryEncoder()` is disabled. A trusted local caller can explicitly pass
a snapshot directory to `HistoryEncoder`. The operator check uses the managed
snapshot. The E3a experiment can still supply its own five-file directory
through `GEIST_E5_DIR`. This variable only affects the benchmark. Neither
path downloads on first use. Use a dedicated, trusted directory with ordinary
files. Links to model files and unexpected adjacent files are rejected.
As with other local weights, protect the model store against concurrent
modification by untrusted processes.

The first `load()` or `encode(texts, kind)` verifies byte lengths and SHA-256
for the pinned tokenizer, settings, config and safetensors. The optional
runtime loads local files with remote code disabled. Calls share one model
per instance, with serialized loading and inference. `close()` releases
references and permanently disables that instance. Call it in a `finally`
block. A future service should own one instance and close it on shutdown or
disablement.

- Accept 1–32 nonblank strings. Process at most eight at once. Inputs over
  8,192 characters or 512 tokens including the prefix and special tokens
  raise `InputTooLongError` for the entire call, even if earlier batches
  fit. No partial vectors are returned. Split or defer oversized turns
  and retry the remaining inputs without counting omitted content as a miss.
- Use E5's `query` or `passage` prefix, attention-mask mean pooling and L2
  normalization. Return ordered unit vectors. Bind future stored vectors to
  `ENCODING_ID`, which includes the model revision and pooling recipe.
- Cancellation raises `CancelledError` while waiting, between verification
  chunks and around model load and inference batches. An in-flight native
  call can finish before cancellation takes effect. No partial list escapes.
- `EncoderUnavailableError` covers disabled, missing, invalid and failed
  runtimes. A future retrieval caller should keep E2c available and never
  substitute a remote model. It must distinguish cancellation from a miss.

## Validation

Run the provider tests and the comparison without weights. Repeat the
comparison using the [E3a offline settings](semantic-recall-evaluation.md#reproduce-offline)
to exercise real inference. The CLI lifecycle test substitutes synthetic files
and a fake Hub downloader. It does not contact the network.

```sh
python -m pytest -q tests/services/test_history_encoder.py tests/services/test_semantic_recall.py tests/services/test_local_models.py tests/test_cli.py
```

Before model-facing use, the next stages still need an encrypted message
index, live access checks, calibrated rejection of unrelated candidates and
verified reopening of semantic-only citations.
