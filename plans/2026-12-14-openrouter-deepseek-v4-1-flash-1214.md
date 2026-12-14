# OpenRouter DeepSeek V4.1 Flash 1214 integration plan

## Goal

Expose OpenRouter's dated `deepseek/deepseek-v4.1-flash-1214` route through
Geist's existing OpenAI-compatible `OnlineAgent`, while retaining the dated
1017 snapshot and moving the mutable `deepseek/deepseek-v4.1-flash` request
alias to the current 1214 snapshot.

## Scout gate

| Dimension | Score | Rationale |
| --- | ---: | --- |
| Capability value | 5 | Provider-run agent results show a large gain over 1017, including parallel tool calling and computer-use training at the same low price. |
| Evidence quality | 3 | The exact checkpoint, weights, harness names, and benchmark table are public, but no established evaluator has independently rerun 1214 yet. |
| Geist fit | 5 | Multimodal input, optional reasoning, native parallel tools, structured output, streaming, and a 1M context fit the existing OnlineAgent and Pitchblend agent workloads. |
| Operational safety | 3 | Three live routes are no-training/zero-retention, but the first-party DeepSeek route retains and may train on prompts; the route is new and needs reliability qualification. |
| Implementation confidence | 5 | The stable dated ID uses Geist's existing OpenRouter provider/key path and the same request contract already covered for the 1017 snapshot. |

**Total: 21/25; no dimension is below 3.**

## Verified facts (2026-12-14)

- OpenRouter's live model API lists
  `deepseek/deepseek-v4.1-flash-1214`, created December 14, 2026, with a
  1,048,576-token context, text/image input, text output, optional/default-on
  reasoning, native tools/tool choice, strict tool schemas, structured output,
  and streaming-compatible chat endpoints:
  https://openrouter.ai/api/v1/models
- The OpenRouter endpoint API lists four currently callable routes. Relace,
  Cloudflare, and DeepSeek report 100% one-day endpoint uptime; Inferact is too
  new to show a one-day figure. The model-level API advertises a conservative
  393,216-token output ceiling, while three third-party route records expose
  943,718 tokens:
  https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1214/endpoints
- Relace is currently cheapest at $0.10/M input and $0.40/M output. The other
  routes list $0.15/M input and $0.60/M output, with the first-party DeepSeek
  route doubling those rates during weekday peak windows.
- OpenRouter's provider registry lists Relace, Inferact vLLM, and Cloudflare as
  no-training/zero-retention. It lists DeepSeek as training on prompts and
  retaining them. The exact model is present in OpenRouter's ZDR inventory:
  https://openrouter.ai/providers
  https://openrouter.ai/api/v1/models?zdr=true
- DeepSeek's official API documentation confirms that the mutable
  `deepseek-flash` API name now serves the 1214 checkpoint through an
  OpenAI-compatible API:
  https://api-docs.deepseek.com/

## Evidence

### Provider claims

- DeepSeek reports 61.1 on Terminal-Bench 4.1, 46.5 on Terminal-Bench Science
  0.1, 13.1 on SWE-sweep, 83.3 on OSWorld V2.1, and 65.7 on the private
  THU-ResearchMath set. The coding-agent runs used the Claude Code harness.
  DeepSeek also reports that parallel tool calls reduce tool-result waits at a
  similar output length:
  https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
- The official computer-use guide says 1214 is trained for computer use and
  that 1017 and V4 Pro are not recommended for that workload:
  https://api-docs.deepseek.com/guides/computer_use/

### Independent evaluations

- No established benchmark provider has published an exact-1214 independent
  rerun as of December 14. LLMBenchmark explicitly leaves the model unranked
  and labels the available launch numbers as DeepSeek-reported:
  https://llmbenchmark.ai/launches/deepseek-v4-1-flash-1214

### Community reports

- A same-day hands-on report found the model strongest at parallel and
  long-running tasks. A separate OpenCode report said it felt worse than 1017.
  These early reports are supporting evidence only and reinforce the need for
  qualification rather than determining the score:
  https://yavchn.com/story/hn/50890044
  https://www.reddit.com/r/opencode/comments/1ykl844/psa_deepseekv41flash1214_released/

### Inference

- The 1214 snapshot materially improves Geist's inexpensive coding-worker and
  computer-use tier if DeepSeek's published results hold. It should not replace
  a frontier reviewer until independent results and longer route reliability
  data arrive. Confidential workloads must use Geist Strict-ZDR mode so the
  prompt-retaining first-party DeepSeek endpoint is excluded.

## Implementation

1. Add an explicit hosted `ModelSpec` for the dated 1214 OpenRouter ID with
   provider `openrouter`, backend `openai_compatible`, `local=False`, and only
   verified metadata. Keep the dated 1017 entry and move the mutable request
   alias to 1214.
2. Preserve optional reasoning, tools, tool choice, structured output, and
   generic sampling parameters while filtering only the unsupported `n`
   parameter. Do not add a dependency or model-specific agent.
3. Add focused catalog, factory-routing, OnlineAgent, API/UI discovery, and
   documentation coverage.

## Validation

- Run focused Ruff check/format check and mypy for changed Python files.
- Run focused catalog, factory-routing, OnlineAgent, native-tool, and model API
  tests, plus the affected frontend component test and TypeScript check.
- Run native API smoke and the Geist pre-push test loop in proportion to this
  catalog-only hosted-model change. Do not issue a paid inference request.
