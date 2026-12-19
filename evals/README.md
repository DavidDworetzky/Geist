# Evaluations

- **Tool routing** (`test_tool_intents.py`, `test_tool_routing.py`) — the
  default deterministic suite, described below.
- **AOCB** (`aocb/`) — the American Openness & Civic Bounds benchmark, which
  scores a model against
  [The American Open-Weight Charter](../docs/constitutions/american-open-weight-charter.md).
  Its dataset, rubric, and scoring tests run here with no model or network.
  The model-backed run is a custom runner that grades the rubric with
  DeepSeek, the same model and OpenRouter setup as the pull-request reviewer,
  and can be dispatched from the **AOCB eval** workflow. See
  [`aocb/README.md`](aocb/README.md).

## Tool-routing evaluations

The default eval suite validates the intent dataset and scores recorded tool
calls. It does not call a model, execute a tool, read the repository `.env`, or
use the network. Model-backed behavior is covered separately by opt-in live
model testing and the native runtime smoke pass.

Run the suite with the repository's locked test environment:

```bash
uv run pytest -q evals
```

The checks use exact matching over recorded tool names and arguments, so no
model, network call, secret discovery, telemetry, or additional evaluation
dependency is needed.
