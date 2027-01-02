# OpenRouter Muse Ember 1.1 integration plan

## Goal

Expose OpenRouter's versioned `meta/muse-ember-1.1:free` route through Geist's
existing OpenAI-compatible `OnlineAgent`, without adding a dependency or a
model-specific runtime.

## Scout gate

| Dimension | Score | Rationale |
| --- | ---: | --- |
| Capability value | 4 | Independent agent, coding, and professional-work results make Ember useful as a high-volume worker, though it is not a frontier planner. |
| Evidence quality | 4 | OpenRouter and Meta publish the exact contract and methodology; Artificial Analysis and Vals results are independently sourced, with newer hands-on reports as support only. |
| Geist fit | 4 | Multimodal input, mandatory configurable reasoning, native tools, structured output, and streaming fit OnlineAgent; the promotional free route is rate-limited. |
| Operational safety | 4 | Google Vertex is zero-retention and ZDR-eligible, while Meta retains requests for 30 days; strict ZDR is required for confidential work. |
| Implementation confidence | 5 | The versioned ID uses the existing OpenRouter provider/key path and needs only generic unsupported-parameter filtering. |

**Total: 21/25; no dimension is below 3.**

## Verified facts (2026-12-12)

- OpenRouter's live model API lists `meta/muse-ember-1.1:free`, released
  December 8, 2026, with 1,048,576-token context, text/image/video/file/audio
  input, text output, mandatory configurable reasoning, native tools/tool choice, and
  JSON-schema structured output: https://openrouter.ai/api/v1/models
- The endpoint API now lists two routes after listing none in the December 11
  scout: Google Vertex (healthy, 100% one-day uptime, 524,288 maximum output)
  and Meta (currently unavailable, about 99.3% one-day uptime, 943,718 maximum
  output). Both are free today and omit `n`, frequency penalty, presence
  penalty, and stop from their shared contract:
  https://openrouter.ai/api/v1/models/meta/muse-ember-1.1:free/endpoints
- OpenRouter's provider registry lists Google Vertex as no-training and zero
  retention, and Meta as no-training with 30-day retention:
  https://openrouter.ai/providers
- The exact model appears in OpenRouter's current ZDR model inventory through
  the Google route. It is not currently available through EU in-region routing.
- Meta says the first-party free period ends December 15, 2026, after which its
  direct Model API price is $0.07/M input and $0.35/M output. OpenRouter's
  `:free` route may therefore change or disappear and must be re-checked:
  https://research.meta.ai/blog/muse-ember-1-1

## Evidence

### Independent evaluations

- Artificial Analysis reports an Intelligence Index of 41, Terminal-Bench
  4.1-AA of 54.0, Coding Agent Index-AA of 46, and FrontierCode 2.0.1-AA of
  29.7. Vals Index v2.2 reports 61.7. Meta's methodology identifies those
  results as coming from Artificial Analysis and Vals, while competitor runs
  and several other tasks are provider-run:
  https://research.meta.ai/static/muse-ember-1-1-evaluation-methodology

### Provider claims

- Meta positions Ember 1.1 as a lightweight execution/subagent model and
  reports improvements over Ember 1.0 across agents, coding, multimodal work,
  and efficiency. Meta also says the mitigated model remained below its high-
  risk thresholds for chemical/biological, cybersecurity, and loss-of-control
  evaluations: https://research.meta.ai/blog/muse-ember-1-1

### Community reports

- A December 10 OpenCode coding test reported high speed and successful task
  completion, while a December 10 game-logic run reported repeated early
  stopping. These reports support qualification caution and do not set the
  score:
  https://honestaireview.hashnode.dev/muse-ember-1-1-tested-is-it-better-than-deepseek-v4-1-flash-and-claude-for-coding
  https://www.youtube.com/watch?v=g1QFRDDClqw

### Inference

- Ember 1.1 materially improves Geist's low-cost worker/verifier tier rather
  than its frontier planning tier. Recommend it for high-volume delegated work,
  not as a replacement for stronger planners or for confidential workloads
  unless strict ZDR routing is enabled.

## Implementation

1. Add an explicit hosted `ModelSpec` with provider `openrouter`, backend
   `openai_compatible`, `local=False`, and only verified metadata. Do not infer
   or record an undisclosed parameter count.
2. Filter the four unsupported generic request parameters, supply Meta's
   documented default `max` reasoning effort when absent, and preserve tools,
   tool choice, structured output, and caller-selected reasoning.
3. Add focused catalog, factory-routing, OnlineAgent, API/UI discovery, and
   documentation coverage.

## Validation

- Run focused Ruff check/format check and mypy for changed Python files.
- Run focused catalog, factory-routing, OnlineAgent, native-tool, and model API
  tests plus the affected frontend component test and TypeScript check.
- Run native API smoke and the Geist pre-push test loop in proportion to this
  catalog-only hosted-model change. Do not issue a paid inference request.
