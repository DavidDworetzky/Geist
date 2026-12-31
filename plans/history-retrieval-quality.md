# History retrieval quality

Rank the agent's approved history.search evidence in one streaming pass over
at most 128 eligible conversations (the existing four-window budget). Apply
workspace, folder, memory and local-only filters in SQL before reading any
transcript. Use a metadata-only lookahead at the budget boundary. Keep manual
drawer pagination and the single-window recall API available.

Prefer whole words, literal phrases and nearby keywords, then use UTC recency
and stable source order. Collapse repeated full messages by speaker before
numbering citations. Retain only the best limit plus one distinct matches.
Expose partial coverage if older eligible chats or extra unique hits remain.
Do not add an index, persist new text, change approval or relax citation checks.

Compare the parent and new implementation on the same deterministic SQLite
fixture. Measure top-one and top-five retrieval, reciprocal rank, repeated
evidence, scanned chats and latency. Test access, cancellation, date filters,
phrase matching, overflow, ties and opening the winning citation.

## Benchmark

Run the fixture with the Geist backend environment from the repository root.

```sh
python -m pytest -q -s tests/api/test_history_search_tool.py::test_history_retrieval_benchmark
```

The fixture creates 128 eligible SQLite chats with eight turns each. Each of
eight queries has a target chat. A missing target contributes zero to mean
reciprocal rank at five (MRR@5). Repeated excerpts count extra copies of the
same speaker and excerpt within a result.

| Measure | Parent search | E1 |
| --- | ---: | ---: |
| Target first | 4/8 | 8/8 |
| Target in first five | 6/8 | 8/8 |
| MRR@5 | 0.625 | 1.000 |
| Repeated excerpts | 4 | 0 |
| Mean chats scanned | 52 | 128 |
| Median tool time | 3.23 ms | 6.10 ms |

One paired Windows run used the same fixture against #473 (5f5dd41)
and E1. The parent fails the new relevance assertion as
expected. Scanning beyond the first matching page costs more time. These
synthetic cases test specific ranking failures. Real latency depends on
transcript sizes and decryption costs, so CI makes no timing assertion.
