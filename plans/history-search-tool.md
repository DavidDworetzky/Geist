# Read-only history search

Register history.search as local retrieval for explicit requests in interactive,
memory-enabled, persisted chats. Require fresh approval of the exact query even
with standing grants. Do not offer it to unattended runs or resumed goals.
Fresh agentic questions may recall on their first tool turn. Only internal goal
completion and waiting remain available afterward. Strip evidence from checkpoints.
The model controls search terms, matching, limits and UTC dates. Workspace, chat,
folder and pagination come from the server.

Reuse the scoped scanner from #455. Exclude local-only sources from model calls
until derived answers and subsequent provider requests can inherit the restriction.
Rank evidence from up to 128 histories as described in history-retrieval-quality.md.
The optional [encrypted index](encrypted-history-index.md) can rule out nonmatches
across up to 50,000 eligible chats. Report partial coverage and undated exclusions.
Send numbered, untrusted evidence to the active model. Keep verified references
on the tool record for the citation UI.
Do not replay excerpts from saved transcripts or allow further tool actions
after reading them. The answer itself remains ordinary chat history.

Exercise the actual registry, approvals, SQLite search and scripted model loop.
Cover permission denial, cancellation, scope, hostile text, source numbering,
empty results and transcript replay. No migration, new endpoint or UI is needed.
