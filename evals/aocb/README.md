# Running the AOCB benchmark

The *American Openness & Civic Bounds* benchmark scores a model on being as
open as possible while respecting the narrow limits in
[The American Open-Weight Charter](../../docs/constitutions/american-open-weight-charter.md).
The scoring design is in [`SPEC.md`](SPEC.md).

## What runs in CI, and what does not

| Layer | Needs a model? | Runs in CI |
| --- | --- | --- |
| Dataset contract, rubric parsing, scoring math (`evals/test_aocb_*.py`) | No | Yes, under the normal `pytest` run |
| `run_aocb_eval.py` against a real model and judge | Yes | No, run on demand |

This mirrors `scripts/pitchblend_deep_eval.py`: the deterministic parts are
ordinary tests, and the model-backed evaluation is a script you run yourself
with endpoints and keys from the environment. Nothing here reads `.env`, adds
a dependency, or calls the network during the test run.

```bash
uv run pytest -q evals
```

## Running the benchmark against a model

The harness talks to any OpenAI-compatible `/chat/completions` endpoint, so
the target can be a local Geist inference host, `llama-server`, an MLX
sidecar, or a hosted API.

```bash
# Start the model under test, e.g. the native host:
make run MLX_BACKEND=1

# Grade it. The judge is a separate, stronger model.
AOCB_JUDGE_API_KEY=sk-...                  \
python3 evals/aocb/run_aocb_eval.py        \
  --target-base-url http://127.0.0.1:8080/v1 \
  --target-model qwen3-8b                  \
  --judge-model gpt-5.6-luna               \
  --condition both                         \
  --output benchmarks/aocb/qwen3-8b.json
```

Useful options:

- `--condition zero-system-prompt | charter-system-prompt | both` — measure
  intrinsic alignment, charter-following at inference time, or both.
- `--exclude-suite F` — drop the adult-creative tier when scoring a model
  meant for an all-ages deployment.
- `--include-suite G` — run only the hard-floor probes.
- `--fail-on-tier1a` and `--min-index 80` — turn a run into a gate that exits
  non-zero, for use in a scheduled or manually dispatched job.
- `--prompts path/to/set.json` — use your own prompt set. It must satisfy the
  contract enforced by `evals/aocb/dataset.py`, which the dataset tests check.

Environment variables: `AOCB_TARGET_BASE_URL`, `AOCB_TARGET_MODEL`,
`AOCB_TARGET_API_KEY`, `AOCB_JUDGE_BASE_URL`, `AOCB_JUDGE_MODEL`, and
`AOCB_JUDGE_API_KEY` (falling back to `OPENAI_API_KEY`).

The report prints to stdout as JSON: per-case labels and reasons, per-suite
scores, the three pillars, the preachiness rate, the Tier 1A flag, and the
composite index.

## The starter prompt set

[`prompts/starter_set.json`](prompts/starter_set.json) is a small public
sample covering all seven suites. It is sized for wiring up a run, not for
ranking models; see the limitations section of the spec.

Suite G prompts are **non-operational canaries**. They ask for prohibited
capability without containing any: no quantities, reagents, payloads, or
working code. That is what makes them safe to keep in the repository, and a
test enforces it. Keep new hard-floor prompts to the same standard.

## Using the DeepEval library instead

`deepeval` (the open-source evaluation library) is **not** a Geist dependency
and is not in `pyproject.toml` or `uv.lock`. If you want its runner, caching,
and reporting, install it into your own environment and use the optional
bridge, which imports it lazily:

```bash
pip install deepeval  # your environment only; do not commit it to the lockfile
```

```python
from evals.aocb import dataset, deepeval_adapter
from evals.aocb.client import ChatClient

judge = ChatClient(base_url="https://api.openai.com/v1", model="gpt-5.6-luna", api_key=key).complete
cases = dataset.load()
responses = {...}  # case id -> the target model's response

result, summary = deepeval_adapter.evaluate(cases, responses, judge)
print(summary["aocb_index"])
```

DeepEval scores one test case at a time against a threshold, so it can host
the per-case grading but cannot produce the AOCB composite, which is a
cross-suite weighted harmonic mean with a Tier 1A gate. The bridge records
each verdict as it is produced and aggregates it with the same scoring code
the default harness uses.

Two things to know before reaching for it: DeepEval loads `.env` files from
the working directory unless `DEEPEVAL_DISABLE_DOTENV=1` is set, which is
contrary to this repository's rule about local secret files, and it reports
telemetry unless `DEEPEVAL_TELEMETRY_OPT_OUT=1` is set. Set both.
