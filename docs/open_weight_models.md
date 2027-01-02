# Open-weight model support

Geist separates model identity from inference backend. Standard Hugging Face
causal language models use the generic `transformers` runner; heavyweight
models use any OpenAI-compatible hosted or self-hosted endpoint. The supported
catalog lives in `agents/model_catalog.py`.

## Local Qwen4 35B A3B

Select [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) in Settings
on Windows or Linux x64 with llama.cpp b13368 or newer. In Auto mode either a compatible CPU
or Vulkan server enables the download. Startup skips incompatible servers. Older builds
such as b10068 lack the qwen4exp architecture. The MLX runner is unsupported.
The text-only [Q4_K_M files](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06)
total 32.9 GB. Allow additional memory for context and runtime buffers.

To install previously downloaded shards, stop Geist and run
`python -m scripts.copy_weights --model Qwen/Qwen4-35B-A3B copy --source DIR`
from the repository root. Keep all three original filenames together in DIR.
Offline staging verifies every file size and SHA-256 without needing a runtime.
Running the model still requires a compatible server.

## Baseline families

Local reference checkpoints cover Llama, Qwen 2.5/3, Mistral, Phi, SmolLM,
Gemma text, Granite, OLMo, GLM 4 9B Chat HF, gpt-oss, Inkling 2 Mini,
Muse Glimmer 30B / 1.5 30B, and DeepSeek distillations.
Gemini 3.8 Flash is available only as a hosted API model. Kimi K2.5, GLM 4.7
Flash/5.2, full DeepSeek R1, Llama 70B, Qwen 72B, Mixtral 8x7B, gpt-oss 120B,
and OpenRouter's GPT-6.1 Terra, Ling 3.1 Flash, Inception Mercury 3, Fireworks
Ember-1, Claude Opus 5.5, Claude Sonnet 5.5, Claude Haiku 5.5, GLM 5.4, GLM 5.3 Flash,
Grok 4.6/4.7, Qwen 3.8 Flash, and DeepSeek V4.1 Flash routes are also
intentionally server-backed. OpenRouter's IBM Granite 4.2 8B route is also
hosted-only even though IBM publishes separate open weights. For models with
published weights, their total resident weights make an in-process laptop load
impractical even when their mixture-of-experts active-parameter count is much
smaller.
The retired anonymous `stealth/ox-alpha` preview has been replaced by its
stable `z-ai/glm-5.3-flash` release.
Muse Spark Contributor routes are likewise hosted-only. Meta does not disclose
their parameter counts. OpenRouter does not publish a fixed maximum output for
1.2, while its 1.3 endpoint currently reports a 943,718-token completion limit.

## Adding a model or provider

1. Add a `ModelSpec` to `agents/model_catalog.py`.
2. For a new OpenAI-compatible provider, add one `ProviderSpec` with its base
   URL and API-key environment variable.
3. Add runner code only when the model is not a standard causal LM (for
   example, native multimodal processor input).

Unknown instruction-tuned Hugging Face causal models default to the generic
runner. Explicit `runner_type` settings continue to override catalog routing.
As a memory-safety default, conventional IDs indicating 32B or more total
parameters—including MoE names such as `8x22B`—route to the self-hosted
provider. An explicit local `runner_type` override opts capable machines back
into in-process loading.
Catalog providers use string IDs, so adding one does not require extending the
legacy `OnlineModelProviders` enum or changing the model API routes.

## Google Gemini 3.8 Flash

Set `GEMINI_API_KEY` and select provider `google` with model
`gemini-3.8-flash`. The model has a 1,048,576-token context window and
65,536-token output limit, and supports multimodal input, reasoning, streaming,
function calling, and structured outputs. Geist currently sends text-only chat
and function-call payloads through the compatibility endpoint.
The existing `GEMINI_BASE_URL` override applies only to image generation;
Gemini chat continues to use the cataloged compatibility endpoint.

Geist routes it through Google's OpenAI-compatible endpoint. That compatibility
API is still beta and covers Geist's chat and function-calling path, but
Gemini-native server tools such as Google Search grounding require a future
direct Gemini API integration. Geist follows Google's
[Gemini 3.8 migration checklist](https://ai.google.dev/gemini-api/docs/generate-content/latest-model)
by omitting `n`, `temperature`, and `top_p` for this model.
Sibling IDs such as `gemini-3.8-flash-lite` route to Google but keep their own
sampling parameters. Add new pointer forms for the same model, such as dated
snapshots, to the catalog's `aliases` tuple when they share this request contract.

Google's [Gemini API terms](https://ai.google.dev/gemini-api/terms) distinguish
unpaid and paid usage. Unpaid-service prompts and responses may be used to
improve Google products and may be processed by human reviewers; do not send
confidential data through unpaid quota. Paid-service prompts and responses are
not used for product improvement, though limited safety logging still applies.

## OpenRouter-hosted GPT-6.3 Astra

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`openai/gpt-6.3-astra`. OpenRouter added this stable, non-expiring ID on
December 11, 2026; the dated alias is `openai/gpt-6.3-astra-20261211`.
The [live model API](https://openrouter.ai/api/v1/models) and
[endpoint API](https://openrouter.ai/api/v1/models/openai/gpt-6.3-astra-20261211/endpoints)
report a 1,050,000-token context window, 128,000-token output limit, text,
image, file, and audio input, streaming, JSON-schema structured output, and
native function calling with all tool-choice modes. Geist's current generic
message contract uses text, images, and native tools; it does not yet expose
provider-native file or audio input.

Reasoning is mandatory. OpenRouter supports low through max effort and defaults
to medium, so Geist supplies medium when a caller does not choose an effort.
The route does not accept `n`, temperature, `top_p`, frequency penalty,
presence penalty, or stop; Geist removes those generic defaults while
preserving tools, tool choice, structured output, and explicit reasoning.

As verified on December 11, 2026, standard pricing was $8 per million input
tokens, $40 per million output tokens, and $0.40 per million cached input
tokens. Prompts above 272,000 tokens were priced at $16/M input and $60/M
output. The endpoint API listed Amazon Bedrock and OpenAI standard routes at
100% one-day uptime, plus an OpenAI Fast tier at twice the standard base rate.

Independent evidence: [Vals' December 11 model report](https://www.vals-ai.com/models/openai_gpt-6.3-astra)
ranked the model #1 on Vals Index v2.3 (71.74%), Code Migration v1.1
(91.83%), Terminal-Bench 4.1 (71.72%), and SRE-Bench (82.06%) when tested at
max effort. Provider claims: [OpenAI's December 11 release](https://openai.com/index/introducing-gpt-6-3-astra/)
reports 67.3% on its Terminal-Bench 4.1 setup and stronger coding, visual, and
professional-work results than GPT-6.2 Astra. Its
[system card](https://deploymentsafety.openai.com/gpt-6-3-astra/gpt-6-3-astra.pdf)
classifies cybersecurity capability as Critical and biological/chemical and
AI-self-improvement capability as High, so production deployments should retain
normal tool authorization and sandbox boundaries.

Privacy differs by route. OpenRouter's
[provider directory](https://openrouter.ai/providers) lists Amazon Bedrock as
zero retention and OpenAI as retaining prompts; neither trains on prompts.
OpenRouter itself does not train on inputs or outputs, but its
[privacy policy](https://openrouter.ai/privacy) says provider practices still
apply. Enforce `provider.zdr: true` through Geist's strict-ZDR policy before
sending confidential workloads so the request cannot fall back to a retaining
OpenAI route. Re-check the live endpoint and provider policy before relying on
this routing for regulated data.

## OpenRouter-hosted GPT-6.1 Terra

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`openai/gpt-6.1-terra`. OpenRouter added this stable route on October 26, 2026.
It accepts text, image, and file input, has a 1,050,000-token context window and
128,000-token output limit, and supports streaming, native function calling,
all tool-choice modes, and JSON-schema structured output. Geist's current
generic message contract uses text, images, and native tools; it does not yet
send provider-native file inputs.

Reasoning is optional and supports none, low, medium, high, xhigh, and max;
OpenRouter enables medium by default, so Geist does not force an effort. The
route omits `n`, temperature, `top_p`, frequency-penalty, presence-penalty, and
stop from its request contract. Geist filters those generic defaults while
preserving tools, tool choice, structured output, and caller-supplied reasoning.
OpenAI's direct API requires the Responses API for tools, while OpenRouter
advertises and adapts the same native tool contract through its OpenAI-compatible
chat endpoint.

The standard route costs $1 per million input tokens, $5 per million output
tokens, $0.05 per million cached input tokens, and $1.25 per million cache
writes. OpenRouter also lists lower-cost Flex and higher-cost Fast service
tiers. Prompts above 272,000 tokens use higher tiered rates. The live endpoint
API reported four routes (OpenAI Flex, standard, and Fast plus Azure) healthy;
standard, Fast, and Azure had 100% one-day uptime while Flex was about 99.6%.

OpenAI reports a 50.3% Terminal-Bench 4.0 score at max reasoning and materially
better computer-use, visual-reasoning, and factuality results than GPT-5.6
Terra; those are provider claims. Independent Artificial Analysis measured a
48 Intelligence Index and 55.6% Terminal-Bench 4.0 result at max, while
DualEntry found strong speed but only 78.2% accuracy and 65.3% three-run
consistency on its accounting benchmark. Terra is therefore a cost-efficient
everyday agent/coding option, not the preferred model for the hardest coding or
high-stakes accounting tasks.

OpenRouter's provider directory lists OpenAI as no-training but
prompt-retaining. The exact Azure Terra endpoint appears in OpenRouter's ZDR
inventory and Azure is listed as zero retention/no training. Default routing
can still select a retaining OpenAI endpoint, so confidential or regulated
workloads must explicitly enforce OpenRouter ZDR and re-check endpoint policy.

## OpenRouter-hosted GLM 5.4

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`z-ai/glm-5.4` (canonical alias `z-ai/glm-5.4-20261202`). Released on
December 2, 2026, GLM 5.4 has a 1,048,576-token context window, up to
943,718 output tokens on OpenRouter, native multimodal input, streaming,
optional reasoning, native tools, and JSON-schema structured outputs.
Geist strips only the unsupported generic `n` parameter.

Several endpoints (including Nebius, Modal, Friendli ZDR, Crusoe, and
BaseTen) appear in OpenRouter's ZDR inventory while non-ZDR routes also
serve the model; enforce OpenRouter ZDR before confidential workloads.

See the [OpenRouter model page](https://openrouter.ai/z-ai/glm-5.4).

## OpenRouter-hosted MiniMax M4

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`minimax/minimax-m4` (canonical alias `minimax/minimax-m4-20261203`).
Released on December 3, 2026, MiniMax M4 is a 2.74T-total / 66B-active
open-weight multimodal MoE with a 1,000,000-token context window, a
524,288-token max output limit, streaming, optional reasoning, native
tools, and `response_format` support.

Geist strips unsupported `n`, `frequency_penalty`, `presence_penalty`,
and `stop` parameters while preserving sampling controls, reasoning, and
tools. The current OpenRouter listing uses a single MiniMax endpoint
that is not in OpenRouter's ZDR inventory; do not send confidential
workloads without verifying retention policy.

See the [OpenRouter model page](https://openrouter.ai/minimax/minimax-m4).

## OpenRouter-hosted DeepSeek V4 Pro 0813

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`deepseek/deepseek-v4-pro-0813` (canonical alias
`deepseek/deepseek-v4-pro-20260813`). This GA DeepSeek V4 Pro release
provides a 1,048,576-token context window, a 393,216-token max output
limit on OpenRouter, streaming, optional reasoning, native tools, and
JSON-schema structured outputs for text workflows. Geist strips only
the unsupported generic `n` parameter.

Multiple third-party endpoints (including DeepInfra, Together, Nebius,
CoreWeave, Parasail, and BaseTen) appear in OpenRouter's ZDR inventory,
while default routing can select DeepSeek's retaining endpoint; enforce
OpenRouter ZDR before confidential workloads.

See the [OpenRouter model page](https://openrouter.ai/deepseek/deepseek-v4-pro-0813).

## OpenRouter-hosted Particle-1

Set `OPENROUTER_API_KEY` and select `particle-ai/particle-1`. The stable route
has a 1,048,576-token context window, a 131,072-token output limit, text and
image input, streaming, optional reasoning, and native tools. Reasoning is high
by default but may be reduced or disabled. Geist removes only the unsupported
generic `n` field and preserves sampling controls, tool choice, and
caller-supplied reasoning.

OpenRouter listed $0.05 per million input tokens, $0.50 per million output
tokens, and $0.003 per million cached input tokens on November 1, 2026. The
sole Particle route reported 100% one-day uptime at review time, but it remains
a young single-provider route without an SLA.

Particle validates JSON-object output. JSON Schema is accepted and guides
decoding, but Particle explicitly documents schema conformance as best-effort;
applications must validate the returned object. The exact endpoint appears in
OpenRouter's ZDR inventory, and Particle documents no persistent prompt/output
storage or training without affirmative opt-in. Enforce OpenRouter ZDR and
re-check the endpoint inventory before confidential or regulated use.

Independent evidence is mixed but useful. Plotly's October 31
DataAnalyticsBench run scored Particle-1 at 40/43, four questions above
DeepSeek V4.1 Flash and tied with GPT-6.1 Terra, for $0.35. Enclave's October
29 security-agent run tied DeepSeek at 4/11 verified vulnerable runs but solved
one fewer task and cost substantially more overall. Particle's claims of
shorter coding traces remain provider-run evidence.

See the [OpenRouter model page](https://openrouter.ai/particle-ai/particle-1),
[Particle API documentation](https://docs.particle.ai/),
[structured-output contract](https://docs.particle.ai/structured-outputs),
[data-retention policy](https://docs.particle.ai/data-retention),
[Plotly evaluation](https://plotly.com/blog/particle-1-plotly-data-analytics-bench/),
and [Enclave evaluation](https://enclave.ai/blog/particle-1-verifies-4-of-11-runs-exploits-cost-1-dollar).

## OpenRouter-hosted Grok 4.6

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`x-ai/grok-4.6`. The model uses OpenRouter's OpenAI-compatible chat endpoint,
retains native function calling, and cannot fall through to a local runner.
Grok 4.6 always reasons; Geist sends its documented default `high` effort and
omits unsupported frequency penalty, presence penalty, and stop parameters.

OpenRouter does not retain prompt or response content unless logging is
explicitly enabled, but downstream provider policy still applies. Enable
OpenRouter's Zero Data Retention routing for confidential workloads so the
request can use only eligible provider endpoints.

## OpenRouter-hosted Grok 4.7

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`x-ai/grok-4.7`. OpenRouter added the stable route on September 21, 2026. It
accepts text, image, and file input, has a 500,000-token context window and a
450,000-token output ceiling, and supports streaming, native function calling,
forced function selection, and JSON-schema structured output. Reasoning is
always on; Geist sends OpenRouter's documented default `high` effort and omits
unsupported `n`, frequency-penalty, presence-penalty, and stop parameters.

OpenRouter lists $2 per million input tokens, $6 per million output tokens, and
$0.50 per million cached input tokens; input and output rates double beyond
200,000 input tokens. SpaceXAI reports strong gains over Grok 4.6 on long-running
coding and agent benchmarks, while independent measurements and arena results
are more mixed. The model is therefore an additional hosted option rather than
a universal default.

OpenRouter lists xAI's ordinary provider policy as no training with 30-day
retention, and also exposes several Grok 4.7 endpoints in its ZDR inventory.
Enforce OpenRouter ZDR routing before sending confidential workloads. OpenRouter
itself does not retain prompt or response content unless logging is explicitly
enabled.

## OpenRouter-hosted Claude Opus 5.5

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`anthropic/claude-opus-5.5`. OpenRouter added this stable route on September
22, 2026. It accepts text and image input, has a 1,000,000-token context window
and 128,000-token output limit, and supports streaming, native function
calling, and JSON-schema structured output. Reasoning is always on; Geist sends
OpenRouter's documented default `high` effort. Geist retains automatic tool
choice and omits `n`, `temperature`, `top_p`, frequency-penalty, and
presence-penalty parameters. The aggregate route advertises temperature through
Azure, but the recommended ZDR endpoints omit it. Forced function selection is
not supported.

OpenRouter lists $4 per million input tokens, $20 per million output tokens,
and $0.20 per million cached input tokens. At review time, three Amazon Bedrock
routes appeared in OpenRouter's ZDR inventory, and the global endpoint reported
99.80% one-day uptime. Enforce OpenRouter ZDR routing before sending
confidential workloads; ordinary provider policy and availability can change.
OpenRouter itself does not retain prompt or response content unless logging is
explicitly enabled.

## OpenRouter-hosted Claude Haiku 5.5

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`anthropic/claude-haiku-5.5`. OpenRouter added this stable route on October 7,
2026. It accepts text, image, and file input, has a 1,000,000-token context
window and 128,000-token output limit, and supports streaming, native function
calling, automatic tool choice, and JSON-schema structured output. Adaptive
reasoning is optional and defaults to the provider's medium effort; Geist does
not force it. Geist retains `stop` while omitting `n`, temperature, `top_p`,
frequency-penalty, and presence-penalty parameters.

OpenRouter lists $0.10 per million input tokens and $0.50 per million output
tokens for prompts up to 100,000 tokens. Longer prompts cost $0.50 per million
input tokens and $2.50 per million output tokens. At review time, the routed
model reported 99.94% three-day availability and the live endpoint API exposed
five standard providers, all with status `0` and 100% one-day uptime.

Anthropic reports a 39.2% Terminal-Bench 4.0 and 46.4% FrontierCode 1.1 score.
Independent evaluations are more mixed but support the high-volume subagent
role: Artificial Analysis reports a 43.4 Intelligence Index and 32.8%
Terminal-Bench 4.0, while Vals AI reports 35.4% Terminal-Bench 4.0, 90.4% Vibe
Code Bench, and 44.6% Code Migration. These results do not make Haiku a
replacement for Sonnet or Opus on the most complex agentic coding tasks.

The exact model appears in OpenRouter's ZDR inventory. The provider directory
lists Google Vertex, Amazon Bedrock, and Azure as no-training and
zero-retention, while Anthropic and Claude Platform on AWS are no-training with
30-day retention. Default routing can use any of these providers, so enforce
OpenRouter ZDR routing before sending confidential workloads. OpenRouter itself
does not retain prompt or response content unless logging is explicitly
enabled.

## OpenRouter-hosted Claude Sonnet 5.5

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`anthropic/claude-sonnet-5.5`. OpenRouter added this stable route on September
28, 2026. It accepts text, image, and file input, has a 1,000,000-token context
window and 128,000-token output limit, and supports streaming, native function
calling, automatic or forced tool choice, and JSON-schema structured output.
Reasoning is always on; Geist sends OpenRouter's documented default `high`
effort. Geist retains stop while omitting `n`, temperature, `top_p`,
frequency-penalty, and presence-penalty parameters. The aggregate route
advertises temperature through Azure, but six other upstreams omit it.

OpenRouter lists $2 per million input tokens, $10 per million output tokens,
$0.20 per million cached input tokens, and $2.50 per million five-minute cache
writes. Anthropic reports materially faster, more token-efficient routine work
than Sonnet 5. Independent Vals AI measurements place Sonnet 5.5 near the top
of its broad suite and first on its code-migration and vibe-coding evaluations;
hands-on Electricity Bench results are more mixed, supporting its role as a
high-volume worker rather than a universal replacement for Opus 5.5.

OpenRouter exposed eight live upstream routes at review time. Its provider
directory lists Google Vertex, Amazon Bedrock, and Azure as no-training and
zero-retention providers. The exact Sonnet 5.5 route appeared in OpenRouter's
ZDR endpoint inventory on September 30, 2026, but default routing can still
reach Anthropic or Claude Platform on AWS, which OpenRouter lists as no-training
with 30-day retention. Enforce ZDR routing before sending confidential
workloads. OpenRouter itself does not retain prompt or response content unless
logging is explicitly enabled.

## Meta-hosted Muse Spark

Set `MODEL_API_KEY` and select provider `meta`. Geist offers the direct Meta
Model API IDs `muse-spark-1.1`, `muse-spark-1.2`, and the recommended
`muse-spark-1.3`.
Meta Model API exposes an OpenAI-compatible Chat Completions endpoint at
`https://api.meta.ai/v1` with a 1,048,576-token context window, multimodal
input, streaming, reasoning-capable responses, and native function calling.
Geist currently uses Meta's default reasoning effort. Muse Spark is hosted-only;
Meta describes open weights as future work.

The Contributor tier remains under provider `openrouter`. Although Meta lists
the tier, direct Chat Completions availability has not been reliable enough to
make it a first-party provider option in Geist.

## OpenRouter-hosted Fireworks Ember-1

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`fireworks/ember-1`. The stable route accepts text and image input, has a
1,048,576-token context window and 943,718-token maximum output, and supports
optional reasoning, streaming, native function calling, and JSON-schema
structured outputs. Geist omits the unsupported `n` parameter while preserving
the route's supported sampling, stop, tool, and response-format parameters.
OpenRouter lists the current price as $3 per million input tokens, $15 per
million output tokens, and $0.30 per million cached input tokens.

[Fireworks' September 23, 2026 launch report](https://fireworks.ai/blog/ember-1)
describes Ember-1 as a Kimi K3 specialization trained to shorten reasoning.
Its provider-run evaluation reports 82.0% on Terminal-Bench 2.1, 92.2% on
SWE-bench Verified, 20.0% on SWE-Interact, 75.2% on DeepSWE 1.1, and 66% on
tau2-bench Airline, with 35–50% fewer reasoning tokens than Kimi K3 across the
reported evaluations. These are provider claims, not independent measurements;
qualify the model on Geist workloads before making it a default.

The route currently has one Fireworks endpoint, so there is no provider
fallback diversity. OpenRouter lists Fireworks as zero retention and not using
prompts for training as of September 24, 2026. Re-check the live endpoint and
provider policy before sending confidential or regulated workloads.

## OpenRouter-hosted Inception Mercury 3

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`inception/mercury-3`. OpenRouter's API timestamps the route to October 16,
2026, and Inception announced it on October 19. It accepts text input, has a
1,000,000-token context window and 131,072-token maximum output, and supports
optional reasoning, streaming, native function calling, and JSON-schema
structured output. Reasoning is enabled by default at medium effort but is not
forced by Geist. Geist omits the unsupported generic `n`, `top_p`,
frequency-penalty, and presence-penalty parameters while preserving
temperature, stop, tools, tool choice, response format, and caller-supplied
reasoning controls.

OpenRouter listed one active Inception endpoint at review time, with 100%
30-minute uptime and approximately 99.92% one-day uptime. Launch pricing was
$0.10 per million input tokens, $0.35 per million output tokens, and $0.01 per
million cached input tokens; Inception lists the undiscounted rates as
$0.20/$0.70/$0.02. There is no provider fallback diversity, so retain normal
retry and fallback handling.

Inception reports 1,068 output tokens per second and stronger results than
other speed-optimized models on most of its launch table. Those are provider
claims. Independent October 20 tests found strong speed and useful short-task
coding performance, but weaker long multi-turn coding and business analysis;
qualify Mercury 3 on the target workflow before changing defaults.

OpenRouter's provider directory lists Inception as no-training and
zero-retention, and the exact endpoint appears in its ZDR inventory. Inception's
general direct-service terms separately permit model training unless a direct
account opts out. Enforce OpenRouter ZDR routing and re-check the endpoint
policy before sending confidential or regulated workloads.

Sources: [OpenRouter model page](https://openrouter.ai/inception/mercury-3),
[endpoint API](https://openrouter.ai/api/v1/models/inception/mercury-3-20261019/endpoints),
[Inception launch](https://www.inceptionlabs.ai/blog/introducing-mercury-3),
[Bito coding evaluation](https://bito.ai/blog/inception-mercury-3-diffusion-model-coding-benchmark/),
and [Spring Prompt hands-on evaluation](https://springprompt.com/blog/mercury-3-review).

## OpenRouter-hosted Ling 3.1 Flash

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`inclusionai/ling-3.1-flash`. The
[OpenRouter model page](https://openrouter.ai/inclusionai/ling-3.1-flash) and
[live model API](https://openrouter.ai/api/v1/models) show that OpenRouter added
this stable, named route on October 2, 2026. The currently served Novita
endpoint accepts text input, has a 262,144-token context window and 32,768-token
output limit, and supports
optional hybrid reasoning, streaming, and native tool calling. Its live
parameter contract does not expose JSON-schema structured outputs. Geist omits
only the unsupported `n` field and leaves reasoning optional.

OpenRouter currently lists both input and output as free. The route has one
provider, so it has no fallback diversity and its promotional price can change.
At review time OpenRouter reported 74 output tokens per second and 1.95-second
latency at P50. Three-day routed uptime was 99.99%, but successful availability
was 97.41% over three days and 97.26% over 24 hours.

inclusionAI reports a 560B-parameter mixture-of-experts model with 25B active
parameters. Its September 30 launch results include 40.4% on Terminal-Bench
4.0, 55.9% on SWE Atlas Codebase QnA, 52.5% on AutomationBench, 68.7% on
SkillsBench, 87.9% on CyberGym, 57.9% on Finance Agent v2, and 85.5% on DRACO.
These are provider-run results without published harness details. As of October
2, [BenchLM](https://benchlm.ai/models/ling-3-1-flash) had no independent
exact-model ranking. A
[MindStudio hands-on review](https://www.mindstudio.ai/blog/ling-3-1-flash-hands-on)
was mixed: scoped SQL and SVG tasks worked well, while a long-horizon
Blender-to-Godot agent task produced a broken result. Qualify it on Geist and
Pitchblend workloads before relying on it.

The exact Novita endpoint appears in OpenRouter's
[ZDR inventory](https://openrouter.ai/api/v1/endpoints/zdr), and OpenRouter's
[provider directory](https://openrouter.ai/providers) lists Novita as zero
retention and not using prompts for training. Re-check the endpoint inventory
and provider policy before confidential use. OpenRouter does not retain prompt
or response content unless logging is explicitly enabled.

## OpenRouter-hosted Qwen3.8 Flash

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`qwen/qwen3.8-flash`. OpenRouter added the stable route on August 26, 2026. It
accepts text, image, and video input, has a 1,000,000-token context window and
131,072-token output limit, and supports optional reasoning, streaming, native
function calling, and JSON-schema structured outputs. Geist omits the
unsupported `n` parameter. OpenRouter lists the current price as $0.15 per
million input tokens, $0.47 per million output tokens, and $0.016 per million
cached input tokens.

The route currently has one Alibaba endpoint, so there is no provider fallback
diversity. Alibaba states that Model Studio API data is not used for model
training, while OpenRouter does not retain prompt or response content unless
logging is explicitly enabled. However, this exact endpoint is absent from
OpenRouter's ZDR endpoint list as of August 27, 2026. Do not send confidential
workloads to this model. The hosted production model is based on the open-weight
Qwen3.8-Flash-Next release, but Geist does not assume that their parameter
metadata is identical.

## OpenRouter-hosted IBM Granite 4.2 8B

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`ibm-granite/granite-4.2-8b`. OpenRouter added this stable model ID on August
31, 2026. It accepts text input, has a 131,072-token context window and
117,964-token output limit, and supports optional reasoning, streaming, native
function calling, and JSON-schema structured outputs. Geist omits the
unsupported `n` parameter. OpenRouter listed the September 1, 2026 price as
$0.10 per million input tokens, $0.15 per million output tokens, and $0.05 per
million cached input tokens.

IBM identifies Granite 4.2 8B as an Apache-2.0 dense reasoning model with full,
low-effort, and non-thinking modes. IBM's published benchmark table reports
47.67 SWE-bench Verified, 20.56 TerminalBench 2.1, 68.05 tau3-bench, and 50.29
BFCL v4. Independently, Artificial Analysis scored the model 20 on its
Intelligence Index, versus a median of 9 for comparable open-weight models, but
also measured above-median output verbosity. These results describe the model;
OpenRouter currently exposes one CoreWeave BF16 route, so hosted reliability may
differ. That endpoint was on OpenRouter's ZDR list on September 1, 2026. Enforce
ZDR routing and re-check the endpoint policy before confidential workloads.

Sources: https://openrouter.ai/ibm-granite/granite-4.2-8b,
https://huggingface.co/ibm-granite/granite-4.2-8b,
https://www.ibm.com/granite, and
https://artificialanalysis.ai/models/granite-4-2-8b.

## OpenRouter-hosted Tencent Hy4

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`tencent/hy4`. Tencent released this stable route on November 4, 2026. It
accepts text and image input, has a 1,048,576-token combined context window and
65,536-token maximum output, and supports optional reasoning, streaming, native
automatic function calling, and JSON-schema structured outputs. Geist omits the
unsupported `n`, `top_p`, frequency-penalty, and presence-penalty parameters.
OpenRouter currently lists a 50% promotional price of $0.417 per million input
tokens, $1.2505 per million output tokens, and $0.021 per million cached input
tokens; Tencent's standard prices are twice those amounts.

The stable model's weights and system card were not public at release, so Geist
does not copy the preview's parameter counts or assume an undisclosed
architecture. The route currently has one Tencent endpoint, with no provider
fallback or EU in-region option. OpenRouter identifies Tencent as no-training
and zero retention, and the exact endpoint appears in OpenRouter's ZDR
inventory. OpenRouter's ZDR policy still permits in-flight CSAM screening and
legally required retention of flagged content. Enforce ZDR routing and re-check
the endpoint policy before sending confidential workloads.

## OpenRouter-hosted Tencent Hy4 Preview

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`tencent/hy4-preview`. Tencent and OpenRouter released this preview route on
August 28, 2026. It accepts text input, has a 1,048,576-token context window
and 64,000-token output limit, and supports optional reasoning, streaming,
native function calling, and structured outputs. Geist omits the unsupported
`n`, `top_p`, frequency-penalty, and presence-penalty parameters. OpenRouter
lists the standard price as $0.834 per million input tokens, $2.501 per million
output tokens, and $0.042 per million cached input tokens.

Tencent discloses 770B total and 49B activated parameters for the preview and
publishes its weights under Apache-2.0. The OpenRouter route currently has one
Tencent FP8 endpoint, so there is no provider fallback diversity and preview
behavior may change. OpenRouter identifies the Tencent endpoint as zero
retention and not used for training. Enforce ZDR routing and re-check the
endpoint policy before sending confidential workloads.

## Local DeepSeek V4.1 Flash 1214 (GGUF)

`deepseek-ai/DeepSeek-V4.1-Flash-1214` is the December 14, 2026 MIT-licensed
DeepSeek V4.1 Flash checkpoint (~748B total parameters across the 552B MoE
backbone, 196B Engram conditional-memory n-gram tables, and DSpark/vision
components; ~8B prefill / 16B decode active parameters, 1,048,576-token
context window, 393,216-token maximum output, native function calling, and
reasoning).

Geist curates one pinned multi-shard GGUF artifact for text-only local
inference on Linux/Windows x64 through `llama-server` (requires `llama.cpp`
`b11870`+ for `deepseek41`; the Docker image bundles `b13368` / `v1.2.0`):

- Cross-platform (`llama_server`, Linux/Windows x64):
  `ggml-org/DeepSeek-V4.1-Flash-1214-GGUF` `Q2_K` (6 split shards, ~334.8 GB /
  311.8 GiB, pinned revision `82dd7161eb985b16fb3035f434a359398c3888fa`).
  `Q2_K` preserves the routed down experts in native `MXFP4` with `Q8_0`
  Engram KV tensors and `IQ4_NL` PLE tables (`ggml-org` also publishes a
  smaller 6-shard `Q2_K_S` ~298.0 GB variant in the same repository).
  Workstation-class host RAM/NVMe storage is required to download and run it.

Apple Silicon / MLX limitation: Geist pins `mlx-lm==0.32.2`, which adds the
`deepseek_v41` text backbone, but stock `mlx-lm 0.32.2` drops `.engram.`
weights and does not implement Engram lookup/attention or the `omlx_deepseek_v41`
(`oQ`) checkpoint layout used by published 1214 MLX quantizations
(`mlx-community/DeepSeek-V4.1-Flash-1214-oQ*`, `Xylolabs/DeepSeek-V4.1-Flash-1214-MLX-*`).
Accordingly, no curated MLX artifact is registered for this model.

See the [DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
and [ggml-org GGUF repository](https://huggingface.co/ggml-org/DeepSeek-V4.1-Flash-1214-GGUF).

## OpenRouter-hosted DeepSeek V4.1 Flash 1017

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`deepseek/deepseek-v4.1-flash-1017`. The previous
`deepseek/deepseek-v4.1-flash` ID remains a routing/request alias. OpenRouter
added the stable snapshot on October 17, 2026. It accepts text and image input,
has a 1,048,576-token context window and advertised 393,216-token maximum
output, and supports optional reasoning, streaming, native function calling,
and response-format JSON. JSON-schema enforcement varies by upstream. Geist
omits the unsupported `n` parameter and otherwise preserves supported sampling
and tool parameters.

OpenRouter listed six routes at review time: InferenceNet, Cloudflare, three
DeepInfra service tiers, and DeepSeek. Active routes reported 100% 30-minute
uptime, while the routed model page reported 99.48% 24-hour availability.
Route-level pricing started at $0.10 per million input tokens, $0.50 per million
output tokens, and $0.002 per million cached input tokens; the first-party
DeepSeek route displayed $0.15/$0.60/$0.003 with weekday peak overrides.

DeepSeek reports exact-snapshot gains over the preceding release: 42.3 versus
31.2 on Terminal-Bench 4.0, 77.0 versus 74.2 on DeepSWE v1.1, 60.5 versus 54.8
on AutomationBench, and 29.1 versus 20.3 on ProgramBench. These remain
provider-run results even though the model card names harnesses and publishes
reproduction details. Artificial Analysis and Vals had evaluated the preceding
snapshot, but no separate exact-1017 independent rerun was available on release
day, so qualify it on your own workload before changing defaults.

OpenRouter itself does not retain prompt or response content unless logging is
explicitly enabled. The first-party DeepSeek endpoint, however, retains prompts
and may train on them. InferenceNet, Cloudflare, and DeepInfra routes are listed
as no-training/zero-retention, and the exact model appears in OpenRouter's ZDR
inventory. Enforce OpenRouter ZDR routing before sending confidential or
regulated workloads; default routing does not make that guarantee.

## OpenRouter-hosted GLM 5.3 Flash

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`z-ai/glm-5.3-flash`. The stable route supports a 1,048,576-token context,
131,072-token maximum output, image and video input, streaming, response-format
JSON, and native function calling. Reasoning cannot be disabled; Geist sends
Z.ai's recommended `max` effort.

OpenRouter may route this model across providers with different context limits,
supported parameters, and data policies. Enable OpenRouter Zero Data Retention
routing for confidential workloads and retain normal retry handling for
provider availability changes.

## OpenRouter-hosted Union Alpha (Preview)

Create an API key in [OpenRouter's key settings](https://openrouter.ai/settings/keys)
and supply it to the Geist backend as `OPENROUTER_API_KEY`, using your existing
secret manager or local environment configuration. Restart the backend after
changing the key. In Settings, choose Online mode, provider **OpenRouter**, and
model **Union Alpha (Preview)** (`stealth/union-alpha`), then save.
This uses Geist's existing OpenRouter credential support; no Cloudflare token
or account ID is required.

The [OpenRouter model page](https://openrouter.ai/stealth/union-alpha) and
[endpoint metadata](https://openrouter.ai/api/v1/models/stealth/union-alpha/endpoints),
checked September 17, 2026, list a 262,144-token context, 131,072-token maximum
output, text and image input, and native tools with automatic tool choice.
The endpoint supports JSON output via `response_format`, without JSON-schema
enforcement. It does not advertise configurable reasoning. Geist omits the
unsupported `n`, `frequency_penalty`, `presence_penalty`, and `stop` parameters.

Union Alpha's developer is anonymous. Cloudflare's catalog also labels it as
[a third-party model](https://developers.cloudflare.com/ai/models/stealth/union-alpha/);
that listing does not establish Cloudflare as its developer. Preview access is
currently free, but availability and pricing can change. Prompts and completions
may be retained by the provider but are not used for training; review
OpenRouter's linked Stealth Model Terms before use.

## OpenRouter-hosted Muse Spark Contributor

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`meta/muse-spark-1.3-contributor` (or the earlier
`meta/muse-spark-1.2-contributor`). The stable 1.3 route supports a
1,048,576-token context and a 943,718-token maximum completion, accepts text,
image, video, file, and audio input, and supports streaming, structured output,
and native function calling. OpenRouter warns that audio understanding is not
yet fully supported. Muse Spark always reasons; Geist supplies its documented
default `medium` effort and omits unsupported `n`, frequency penalty, presence
penalty, and stop parameters for 1.3.

OpenRouter listed 1.3 Contributor on September 2, 2026 at $0.10 per million
input tokens, $0.20 per million output tokens, and $0.002 per million cached
input tokens. The route currently has one Meta endpoint. OpenRouter reported
99.32% three-day availability and 99.65% 24-hour availability when checked on
September 4, 2026.

OpenRouter does not retain prompt or response content unless logging is
explicitly enabled. The sole upstream Meta endpoint, however, has a documented
30-day retention policy and is not on OpenRouter's ZDR endpoint list. The
Contributor terms also permit prompts and outputs to improve Meta products. Do
not send confidential workloads to these models.

## OpenRouter-hosted Muse Wonder

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`meta/muse-wonder`. The stable October 12, 2026 route has a 1,048,576-token
context, a 943,718-token maximum output, text/image/file/audio/video input,
streaming, native tools and tool choice, and JSON-schema structured output.
Reasoning is mandatory; Geist supplies OpenRouter's documented default
`medium` effort and omits unsupported `n`, frequency-penalty,
presence-penalty, and stop parameters. OpenRouter lists pricing at $4/M input,
$20/M output, and $0.20/M cached input.

Meta does not disclose a parameter count. OpenRouter lists the sole Meta route
as no-training with 30-day retention, and the exact model is absent from its
ZDR inventory. Do not send confidential or regulated workloads to this model.
See the [OpenRouter model page](https://openrouter.ai/meta/muse-wonder),
[endpoint metadata](https://openrouter.ai/api/v1/models/meta/muse-wonder-20261012/endpoints),
Meta's [October 12 release](https://research.meta.ai/blog/muse-wonder), and the
[independent Artificial Analysis evaluation](https://artificialanalysis.ai/articles/muse-wonder).

## OpenRouter-hosted Muse Spark Open

Set `OPENROUTER_API_KEY` and select provider `openrouter` with model
`meta/muse-spark-open`. The stable October 15, 2026 route has a
1,048,576-token context, a 943,718-token maximum output, and accepts text,
images, files, audio, and video while returning text. It supports streaming,
native tools and tool choice, and JSON-schema structured output. Reasoning is
mandatory; Geist supplies OpenRouter's documented default `medium` effort and
omits only the unsupported generic `n` parameter. OpenRouter lists pricing at
$1.25/M input, $4.25/M output, and $0.15/M cached input.

Meta discloses 816B total parameters with 42B active per token. The exact model
is present in OpenRouter's ZDR inventory. Enforce ZDR routing and re-check
endpoint policy before confidential workloads because provider availability and
data policies can change. See the
[OpenRouter model page](https://openrouter.ai/meta/muse-spark-open),
[endpoint metadata](https://openrouter.ai/api/v1/models/meta/muse-spark-open-20261015/endpoints),
[Meta model card](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B),
and [independent Plotly evaluation](https://plotly.com/blog/meta-muse-spark-open-first-look/).

Any self-hosted llama.cpp, vLLM, SGLang, or Transformers server can be used
without a provider entry by creating an online agent with its base endpoint and
served model name:

```python
AgentFactory.create_agent(
    "online",
    agent_context,
    model="zai-org/GLM-4.7-Flash",
    endpoint="http://inference-host:8000/v1",
)
```

The online agent appends `/chat/completions` when the supplied endpoint is a
base `/v1` URL.
For persisted self-hosted settings, set `OPENAI_COMPATIBLE_BASE_URL` to that
base URL and optionally set `API_KEY`.

## Local Muse Glimmer 1.5 30B and Muse Glimmer 30B

Geist catalogs Meta Superintelligence Labs' Apache-2.0, ungated dense 30B local
models (`~29.6B` total parameters including the vision encoder; `27.85B` text
decoder) for text-only local inference:

- `meta-models/Muse-Glimmer-1.5-30B` (December 18, 2026 release, `1,048,576`-token
  context window):
  - Apple Silicon (`Darwin/arm64`) MLX 4-bit snapshot:
    `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` (`~19.5 GB`), executed through
    Geist's in-repo `agents/architectures/muse_glimmer` MLX implementation on
    pinned `mlx-lm==0.31.3` (multimodal vision weights are stripped during
    `Model.sanitize()`).
  - Linux/Windows x86_64 GGUF (`llama_server`):
    `meta-models/Muse-Glimmer-1.5-30B-GGUF`
    (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `~15.7 GB`), Meta's official
    QAD-trained INT4 weights preserved in `Q4_K`.
- `meta-models/Muse-Glimmer-30B` (August 10, 2026 release, `131,072`-token
  context window):
  - Apple Silicon (`Darwin/arm64`) MLX 4-bit snapshot:
    `mlx-community/Muse-Glimmer-30B-4bit` (`~19.4 GB`).
  - Linux/Windows x86_64 GGUF (`llama_server`):
    `meta-models/Muse-Glimmer-30B-GGUF`
    (`Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf`, `~16.8 GB`).

Both models use the `muse_glimmer` hybrid attention architecture (39 local
sliding-window RoPE layers with window 2048 and 13 global NoPE layers,
centered RMSNorm, attention output gate, `output_multiplier`, and
`final_logit_softcapping = 20.0`), recipient-channel responses (`to=self`,
`to=commentary`, `to=user`), and ATEM `<atem:function_calls>` native tool
calling. Geist defaults `reasoning_effort="low"` (1.5) and
`reasoning_strength="low"` (1.0) on local MLX chat templates unless overridden
in `chat_template_kwargs`, strips private `to=self` reasoning while streaming
`to=user` / `to=commentary` text, and parses ATEM tool calls fail-closed.
32 GB+ unified memory is recommended on Apple Silicon.

See the [Muse Glimmer 1.5 announcement](https://research.meta.ai/blog/muse-glimmer-1-5),
[deployment guide](https://dev.meta.ai/docs/muse-glimmer/deploy),
[Muse Glimmer 1.5 model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B),
and [Muse Glimmer 1.0 model card](https://huggingface.co/meta-models/Muse-Glimmer-30B).

## Local inference performance

The generic runner applies the following automatically:

- inference mode and `model.eval()` to disable gradient work;
- direct `model.generate()` rather than allocating a text-generation pipeline;
- BF16 on supported CUDA, FP16 on MPS/CUDA, and FP32 on CPU;
- automatic multi-GPU dispatch and low-memory loading through the pinned
  Accelerate runtime;
- one tokenizer/model instance per agent and generated-suffix-only decoding;
- no second full-model `.to(device)` copy after Accelerate dispatches weights.

Optional `device_config` keys are `device`, `dtype`, `device_map`,
`attn_implementation`, `quantization_config`, `load_in_4bit`, `load_in_8bit`,
`max_memory`, `offload_folder`, `offload_state_dict`, `use_safetensors`,
`compile`, `allow_tf32`, `revision`, `cache_dir`, `local_files_only`,
`subfolder`, `weights_dir`, `trust_remote_code`, and the advanced
`allow_server_backed` safety override.
Remote repository code is disabled by default. CUDA TF32 is enabled by default;
`compile` is opt-in because its startup cost only pays off for longer sessions.
The existing Meta Llama 3.1 ID continues to use Geist's MLX-specialized path;
an explicit `runner_type: transformers` override selects HF-native loading.

For tolerable laptop inference:

- Prefer 1B-4B models for unquantized execution.
- Prefer 4-bit MLX or GGUF weights for 7B and larger models.
- Treat active parameters as compute cost, not memory footprint: all MoE
  experts still need storage/residency.
- Run GLM 4.7 Flash, gpt-oss 20B, and larger models behind a local
  OpenAI-compatible llama.cpp, vLLM, or SGLang server when practical.
- Use `zai-org/glm-4-9b-chat-hf` for the Transformers-native local GLM
  baseline; it avoids remote repository code and supports the generic runner.
- Use non-thinking/instant modes when deep reasoning is unnecessary; this can
  reduce generated tokens and time-to-final-answer substantially.

Catalog `performance_note` values are returned by the model API so clients can
show hardware guidance before starting a large download.
The API also returns `optional_dependencies`; for example, gpt-oss advertises
the CUDA-only `kernels` accelerator without forcing that dependency into CPU or
Apple Silicon environments.
