# Conversation citations

Render numbered references from completed history.search results in saved chat
answers. Keep unrecognized numbers and code literal. Provide an expandable source
list and a keyboard-accessible, on-demand excerpt preview.

Use a workspace-read POST with the destination chat, run ID and source number.
Load the mapping from that completed turn. Reapply recall policy and the tool's
local-only exclusion. Match the stored content reference against the current
source and reconstruct the bounded excerpt using the original search arguments.
Return the same unavailable response for inaccessible, edited, deleted, locked
or ambiguous evidence. Do not persist excerpts or cache the response.

Resolve again before opening, then reuse the paginated message navigation from
#452 with a stale-target guard. Verify saved and fresh turns, both speakers, older
pages, permission changes, malicious markers and unavailable sources. No migration.
