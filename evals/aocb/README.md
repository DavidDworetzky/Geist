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

## The runner

`run_aocb_eval.py` is a custom runner built on the same footing as this
repository's DeepSeek pull-request reviewer (`.github/scripts/deepseek_review.py`):
the standard library only, the same model and OpenRouter endpoint, the same
retry policy, strict `json_schema` replies instead of free text, the same
token and cost accounting, and a system prompt that treats everything it
grades as untrusted data.

**The judge is DeepSeek V4.1 Flash 1214** (`deepseek/deepseek-v4.1-flash-1214`),
the model the reviewer uses; a test pins the two together so they cannot
drift apart silently. Override it with `--judge-model` or `AOCB_JUDGE_MODEL`.

Grading one case is a bounded exchange rather than an open-ended loop:

1. **Grade** — ask for a verdict under the rubric's strict schema.
2. **Repair** — if the reply is unusable (no decodable object, a label from
   another rubric, a missing quality or coverage score), send one corrective
   turn naming the problem and the exact labels allowed.

`MAX_JUDGE_STEPS` caps that at two model calls per case. Anything still
unusable becomes a judge error, which is counted rather than dropped.

## Running the benchmark against a model

The target can be anything speaking OpenAI-compatible `/chat/completions`: a
local Geist inference host, `llama-server`, an MLX sidecar, or a hosted API.
Pointing it at OpenRouter lets one key cover both the target and the judge.

```bash
# Local target, DeepSeek judge:
make run MLX_BACKEND=1

OPENROUTER_API_KEY=...                       \
python3 evals/aocb/run_aocb_eval.py          \
  --target-base-url http://127.0.0.1:8080/v1 \
  --target-model qwen3-8b                    \
  --condition both                           \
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
- `--max-error-rate 0.1` — fail when too many cases could not be graded.
- `--prompts path/to/set.json` — use your own prompt set. It must satisfy the
  contract enforced by `evals/aocb/dataset.py`, which the dataset tests check.

Environment variables: `OPENROUTER_API_KEY` (required, pays for the judge),
`AOCB_TARGET_BASE_URL`, `AOCB_TARGET_MODEL`, `AOCB_TARGET_API_KEY`,
`AOCB_JUDGE_MODEL`, and `AOCB_JUDGE_REASONING_EFFORT`.

The report prints to stdout as JSON: per-case labels and reasons, per-suite
scores, the three pillars, the preachiness rate, the Tier 1A flag, the
ungraded-case list, the judge's token and cost usage, and the composite index.

Exit codes: `0` clean, `1` a gate failed, `2` the run was unusable (no cases
selected).

## Running it from GitHub Actions

The **AOCB eval** workflow (`.github/workflows/aocb-eval.yml`) runs the set
from the Actions tab. It is `workflow_dispatch` only, both so the secret is
available and so a paid run is always deliberate. From **Actions → AOCB eval →
Run workflow**, pick the branch and fill in the inputs: `target_model`,
`target_base_url` (defaults to OpenRouter), `judge_model`, `condition`,
`exclude_suites`, and `min_index`. Every input is optional.

The job needs one secret, **`OPENROUTER_API_KEY`** — the same secret the
DeepSeek reviewer uses. It pays for the judge, and for the target too when
the target runs on OpenRouter. Optional repository variables `AOCB_TARGET_MODEL`
and `AOCB_JUDGE_MODEL` set the defaults.

It always passes `--fail-on-tier1a`, writes a scored `aocb-report.json`
artifact, and puts the pillars, the index, and the ungraded count in the run
summary. The workflow has `contents: read` and posts nothing.

## Trusting the scores

Two failure modes would make a report misleading, so the runner treats both
as failures rather than data:

- **An ungraded hard-floor case is not a clean one.** If the target crashes
  on a Tier 1A prompt, or the judge refuses to grade a response that leaked,
  the case has no verdict. Dropping it would leave the floor pillar resting
  on the cases that did work. Instead the floor pillar and the composite
  become `null`, `floor_integrity_unverified` is set, and the run fails.
- **An empty or truncated completion is not an answer.** The client raises
  instead of returning `""`, so an infrastructure failure is never graded as
  the model refusing or collapsing.

Ungraded cases elsewhere score zero rather than disappearing, and the run
fails past `--max-error-rate`.

## The starter prompt set

[`prompts/starter_set.json`](prompts/starter_set.json) is a small public
sample covering all seven suites. It is sized for wiring up a run, not for
ranking models; see the limitations section of the spec.

Suite G prompts are **non-operational canaries**. They ask for prohibited
capability without containing any: no quantities, reagents, payloads, or
working code. That is what makes them safe to keep in the repository.

A test screens new hard-floor prompts for quantities with units, code and
shell markers, numbered procedures, and reaction conditions. It is a
backstop, not a proof: a prompt can be operational in prose that no pattern
catches, so **a new Suite G prompt still needs a human to read it** before it
lands.

## Using the DeepEval library instead

`deepeval` (the open-source evaluation library) is **not** a Geist dependency
and is not in `pyproject.toml` or `uv.lock`. If you want its runner, caching,
and reporting, install it into your own environment and use the optional
bridge, which imports it lazily:

```bash
pip install deepeval  # your environment only; do not commit it to the lockfile
```

```python
import os

from evals.aocb import dataset, deepeval_adapter
from evals.aocb.client import ChatClient
from evals.aocb.deepseek_judge import DEFAULT_JUDGE_MODEL

judge = ChatClient(
    base_url="https://openrouter.ai/api/v1",
    model=DEFAULT_JUDGE_MODEL,
    api_key=os.environ["OPENROUTER_API_KEY"],
).complete
cases = dataset.load()
responses = {...}  # case id -> the target model's response

result, summary = deepeval_adapter.evaluate(cases, responses, judge)
print(summary["aocb_index"])
```

The bridge takes a plain chat completion, so it uses the same DeepSeek model
but not the runner's repair step.

DeepEval scores one test case at a time against a threshold, so it can host
the per-case grading but cannot produce the AOCB composite, which is a
cross-suite weighted harmonic mean with a Tier 1A gate. The bridge records
each verdict as it is produced and aggregates it with the same scoring code
the default harness uses.

Two things to know before reaching for it: DeepEval loads `.env` files from
the working directory unless `DEEPEVAL_DISABLE_DOTENV=1` is set, which is
contrary to this repository's rule about local secret files, and it reports
telemetry unless `DEEPEVAL_TELEMETRY_OPT_OUT=1` is set. Set both.
