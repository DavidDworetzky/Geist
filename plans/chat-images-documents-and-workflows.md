# Image turns, document extraction and workflow validation

## Boundaries

A screenshot is private to a conversation. It is never a general file, media artifact, memory item or tool argument. A document becomes searchable only when extraction has produced useful text. A workflow may contain unsupported steps while it is a draft. Execution requires validation of the entire graph before any side effect.

## Model request and storage

1. The composer sends references and its current model selection to `/agent/vision/preflight`. Verify local installation or online model support. Return the destination and a short-lived, single-use ticket scoped to the operator, workspace, conversation, image IDs, model, endpoint, privacy mode and retention choice. Ask the user about any new destination for saved images.
2. Validate the actual bytes, count and dimensions. Re-encode PNG and JPEG pixels without metadata. Recheck the ticket and current privacy settings before dispatch. Send the pixels only on transient copies of provider-bound user messages. Disable routing, tools and backup providers for image turns.
3. Write new images and endpoint grants with a successful regular turn under the workspace storage policy. Keep opaque references in history. Reuse saved images on explicit selection. Deleting a conversation cancels active work, clears dependent records and prevents an append from recreating the chat.
4. In Incognito, hold images only in the open composer and allow only local inference. Text may persist. Clear temporary images on navigation, reload or a mode change.
5. Use a verified GGUF and matching projector for llama.cpp, or a pinned processor and model snapshot with MLX. The user elects to download weights. Broken or incomplete installations must not advertise readiness.

## Other inputs

Run bounded document parsing in a disposable process, including in frozen builds. Separate pending, searchable, recognition-needed, unsupported and failed uploads throughout file selection and retrieval. Recheck draft workflow steps at admission and worker execution. Stop stale unsupported jobs permanently and return durable run state.

## Verification

Exercise fake provider payloads and denial paths, real local model replies from randomized pixels, restart, cancellation, deletion and temporary retention. Test CPU, Vulkan and Apple Silicon independently. Run the frozen feature probe against a disposable workspace to cover document processing, search, workflow rejection and model readiness without downloading weights.
