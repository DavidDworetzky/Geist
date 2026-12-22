# Conversation message search

Expose a workspace-read POST endpoint for literal message search, with optional folder scope.
Scan owned histories through the existing encryption-aware model. Return up to 50 matching
user or assistant messages, newest sessions and turns first, with bounded snippets and an
absolute turn index. Keep search text out of URLs and avoid a second persistent plaintext store.

The chat drawer retains title filtering and opens a message result at its original turn,
including older pages. Pitchblend exercises this flow through the installed desktop UI.
