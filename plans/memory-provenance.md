# Memory provenance

Apply the additive migration after the local media migration in #468.
Record the user message that produced each new profile or folder fact. Use the
same content-bound identifier as conversation citations. Keep the first matching
turn when extraction deduplicates a fact. Do not copy message text into metadata
or infer exact sources for existing records from a revision range. An explicit
edit clears the reference while retaining the source chat for lifecycle cleanup.

Memory Explorer distinguishes extracted facts, edits, summaries and unknown
origins. Resolve an excerpt on demand and again before opening the original
message. Check workspace read access, active fact, current chat and folder
scope, memory settings, privacy, unique source identity and extraction against
the saved fact. Never send the preview to a model. Return the same unavailable
response for changed, inaccessible, ambiguous and missing evidence.

Exercise migration in both directions, extraction, scope changes, stale
references, encrypted storage and preview/navigation behavior.
