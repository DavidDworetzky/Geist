# Reviewed workspace skills

Create an editable, unsaved draft from explicitly selected, completed turns
of a public chat with memory enabled. Exclude local-only, private and folder
chats because approved instructions can cross chat boundaries. Start with
the user's requests and corrections. Exclude tool traces, attached file
contents, model replies and detected secrets. Approval rechecks the live
sources and stores the reviewed text with optional source hashes. Deleting
a chat removes the links while preserving approved procedures.

Keep workspace IDs, stable skill IDs and mutable display names separate.
Approval appends an immutable revision. Restoring an earlier version makes
a fresh revision without changing existing routine pins. Disablement and
deletion invalidate every pin. Use the existing plugin registry to reserve
installed names and resolve explicit workspace pins. Never expose stored
instructions through automatic plugin discovery or write plugin files.

Chat and scheduled runs resolve authorized pins at use time and apply the
instructions at user privilege. Export only names and instructions, in
selection order. Review an entire local file before atomically importing it
as new skills. Test scope changes, draft rejection, name collisions, stale
edits, ordered invocation, rollback, revocation and the chat and routine UI.
