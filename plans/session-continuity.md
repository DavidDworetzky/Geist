# Session continuity

## Scope

Give the local operator a queue, branches, history budgets and interruption review in saved chats. Keep the existing immediate steering path. Temporary side conversations and unsent drafts never enter the scheduler.

## Storage and ownership

- Add a cascading session policy row for lineage, compression settings and interruption markers. Keep the parent link nullable so a branch survives deletion of its source. Use a stable source turn and a one-based position for older transcripts.
- Store queued prompts with the at-rest text decorator. Scope every operation to the authenticated workspace and a saved conversation. Restrict the routes to local operators. Queue metadata and previews stay out of sync, plugins and model prompts.
- Pin the current model and provider at enqueue. Recheck the owner, destination, privacy and expiry before each generation. Background turns are single-pass text with no tools, backup providers, attachments, external memory or approvals. A repeat needs an explicit expiry, a minimum interval and a hard occurrence cap.

## Execution

1. Serialize changes against the parent chat. Claim a ready item only when the chat is idle. Run it through the existing orchestrator under its owner's profile. Keep normal steering independent.
2. Back off after a connection error only before the first response on a tool-free attempt. Preserve the same record and deadline. Treat interrupted claims, partial answers and ambiguous tool outcomes as requiring review. Never retry from a review decision.
3. Before an interactive action, record a durable guard. On interruption require acknowledgement and isolate the affected goal checkpoint. Keep the original transcript. Stop cancels pending and future repeats, including when racing a finishing turn.
4. Expose counts, pause, resume and cancellation to the desktop lifecycle. Recover safe waits on restart. Do not catch up missed repeat ticks.

## Branches and prompt budgets

Fork through the selected turn or branch before it with the original prompt as an unsent draft. Copy visible text, privacy restrictions and exclusions. Give each copied turn a new identity. Leave images, tool calls, checkpoints, approvals and queued work with the source.

Build an extractive preview locally from eligible text. Reserve recent complete turns, pending decisions, intact tool blocks and active goal constraints. Report serialized character counts per source. Reject a stale preview or a budget that cannot fit protected content. Recompute from the original history under the saved policy. Exclusions apply before extraction. Prepare later previews in the background only after a manual measurement, without applying them automatically.

## Verification

Use isolated SQLite and synthetic model streams to exercise workspace boundaries, queue ordering, reconnect, restart, cancellation races, ambiguous actions, protected context, stale previews, independent branches and deletion. Exercise the React controls with mocked requests and run the focused chat regression suite. Verify migration upgrade, downgrade and re-upgrade.
