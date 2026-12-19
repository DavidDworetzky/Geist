# Shared conversation search and evidence

Keep the authenticated drawer POST from #452 and its literal, newest-first pagination.
Use one encrypted-history scanner with two entry points. Explicit browsing may include
disabled and private chats. Internal recall requires a persisted destination, verifies
workspace ownership and memory settings before loading history, and restricts public
chats to public sources, folders to their own members and private threads to themselves.
Only an already restricted destination in a local-only workspace may recall restricted
sources. Do not expose destination or policy switches on the drawer API.

Store a random turn ID and UTC timestamp in each new encrypted history entry. Read old
entries without rewriting them. Use a content-bound reference per speaker and turn,
with the original position for legacy entries. Recheck scope and content on resolution.
A reference identifies evidence, never authorizes access. No new index or migration.

Limit each ordinary page to 32 eligible chats. The agent can rank across four pages.
Support cancellation and explicit date bounds.
Exclude undated entries when filtering by date. Rank recall within the scanned window
and return no continuation when ranked results overflow. Narrow the query when
truncated. The drawer uses resume_at for the first unreturned message, including
a split user/assistant pair. Otherwise before_chat_id advances whole windows.
Verify with API, storage, encryption and scope regressions.
Agent tools, outbound enforcement and rendering citations are separate changes.
