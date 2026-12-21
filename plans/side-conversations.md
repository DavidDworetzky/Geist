# Temporary side conversations

A user can ask a related question while a main run continues. The browser
keeps one side transcript for the selected chat. It snapshots recent visible
text, including an in-progress answer, and sends a bounded window of that text
and subsequent side turns with each question. Switching chats or closing the
panel discards the transcript. The main composer and its run stay independent.

Use an authenticated POST /agent/side_conversation with the existing chat SSE
events. Accept text pairs, a question and privacy metadata. For saved chats,
check the source chat's current local-only flag before online dispatch.
Use the configured
model, privacy policy, media reservation, capacity and cancellation controls.
Run one model turn without tools. Keep the endpoint outside chat persistence,
memory, recall, steering and goal execution. Never call a legacy completion
fallback that can write history. No database migration is needed.

Verify the API contract, context bounds, isolation, cancellation and cleanup
with a synthetic backend. Test slash commands, follow-ups, concurrent main
work, draft preservation and navigation in the client.
