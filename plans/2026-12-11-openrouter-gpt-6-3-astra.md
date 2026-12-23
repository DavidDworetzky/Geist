# OpenRouter GPT-6.3 Astra integration plan

## Goal

Expose OpenRouter's stable `openai/gpt-6.3-astra` chat model through Geist's
existing OpenAI-compatible `OnlineAgent`, without adding dependencies or a
model-specific runtime.

## Verified contract (2026-12-11)

- OpenRouter model API: 1,050,000-token context, 128,000-token output, text,
  image, file, and audio input, mandatory reasoning, native tools/tool choice,
  structured output, and no expiration date.
- OpenRouter endpoint API: standard pricing is $8/M input and $40/M output,
  rising to $16/M input and $60/M output above 272,000 prompt tokens. Amazon Bedrock and OpenAI
  standard routes reported 100% one-day uptime. The contract omits `n`,
  temperature, `top_p`, frequency penalty, presence penalty, and stop.
- Privacy: OpenRouter lists Amazon Bedrock as zero retention and OpenAI as
  retaining prompts. Confidential workloads must enforce OpenRouter ZDR
  routing rather than relying on the default route.
- Evidence: Vals reported GPT-6.3 Astra at #1 on its Index (71.74%), Code
  Migration v1.1 (91.83%), Terminal-Bench 4.1 (71.72%), and SRE-Bench
  (82.06%) on 2026-12-11. OpenAI's release and system card provide additional
  provider-run capability and safety evidence.

## Implementation

1. Add an explicit hosted `ModelSpec` and dated alias to the catalog. Mark the
   model non-local, OpenRouter-backed, OpenAI-compatible, tool-capable,
   streaming-capable, vision-capable, and mandatory-reasoning.
2. Encode the unsupported generic sampling parameters so `OnlineAgent` removes
   them without affecting native tools or structured output.
3. Add focused catalog, routing/key-discovery, and payload-constraint tests.
4. Document exact metadata, pricing, evidence, and privacy caveats.

## Validation

- Ruff check and format check for changed Python files.
- Mypy for changed Python files.
- Focused catalog, factory-routing, OnlineAgent, native-tool, and API model
  tests.
- Affected frontend model-selection tests and TypeScript checks.
- Native API smoke and the applicable Geist pre-push test loop. Do not issue a
  paid inference request.
