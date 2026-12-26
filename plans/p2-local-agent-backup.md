# Local backup and restore

## Goal and boundaries

Let the local operator back up explicitly selected saved conversations, skill versions, safe preferences and approved routine definitions. Restore the reviewed archive into a fresh profile in a single database transaction. Never mutate an existing profile. Reuse the profile, settings, chat, skill and routine tables.

## Format and validation

Use a versioned, bounded UTF-8 JSON document with an explicit allowlist at every level. No compression, extraction, system paths or embedded files. Reject unsupported versions, repeated keys, malformed input, excess nesting, non-finite numbers, ambiguous references and sensitive instruction text. The readable file may still contain private conversation text. Warn before download.

- Keep completed chat turns as plain text. Remove composed attachment content, tools, transcripts, source identifiers and operational metadata. Keep privacy restrictions and local-only taints. Private folders restore as private conversations without links to existing folders.
- Bring skill revisions across with fresh local identities, no provenance links and disabled until reviewed. Bind routine references to archive positions. Require explicit selection of dependencies and reject missing revisions or cycles.
- Carry scheduling and budget settings. Restore as paused suggestions requiring review, with no execution state, source approval, grants or account access. Reject public-page links containing query strings or credentials.
- Allow only portable model and generation preferences. Keep credentials, providers' access tokens, vault references, account configuration, permissions and device paths out of the archive. Always preserve the privacy mode and require fresh approvals.

## Lifecycle

The backup panel offers a paged selection and a local file download. The profile-scoped API previews a selected file and returns counts, restrictions and a short-lived one-use receipt bound to the archive digest and owner. The preview cache holds no file content. Revalidate the archive and receipt on restore, create the fresh profile and its records together, then offer to switch profiles and reconnect accounts. Leave live jobs and connections on the original device.

Each file can hold up to 4 MiB, 100 items per group, 1,000 turns per chat and 100 revisions per skill. A preview expires after ten minutes. Preserve the strictest privacy mode in the file, preview and destination. Sensitive text detection is a heuristic, so the operator should treat every downloaded archive as private.

## Verification

Use isolated SQLite profiles and synthetic sessions, tool payloads, credentials and routine references. Test release of no sensitive fields, profile isolation, malformed and oversized archives, receipt expiry or reuse, fresh identity mapping, privacy, paused schedules and full rollback on late failure. Check the browser component's selection, download, preview, restore and error states plus Python and TypeScript contracts.
