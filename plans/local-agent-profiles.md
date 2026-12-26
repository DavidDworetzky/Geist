# Local agent profiles and controlled work

A person can keep a personal conversation and a work task in different local profiles under one operator workspace. The device login, managed server and installed model files remain shared. A profile is a data and execution boundary for trusted operators on that device. It is not a new account or a remote authorization mechanism.

## Ownership

- Retain the existing owner ID for Personal. Create an owner row and a child profile record atomically for each additional profile. Resolve only opaque keys under this installation's root. Never treat an arbitrary owner ID, other user row or supplied profile name as authority.
- Authenticate first. Bind the chosen owner for the entire HTTP or WebSocket request, including streaming and background work. Do not change global selection when another tab switches. Never fall back to Personal on a bad selector. Profile selectors cannot expand remote inference or peer sync.
- Use the bound owner for conversation, retrieval, skills, settings, connections, grants, usage, scheduled work and tool dispatch. Include owner in cached online routes. Scope the UI's document and requests together when switching profiles.
- Keep notifications generic. Only the trusted desktop can resolve a receipt to its owning profile and validated route. Host controls expose counts and fixed actions, without chat or tool content.

## Controlled work

Reviewers run with selected excerpts, an explicit model, a bounded deadline, read-only policy and a small set of tools. Separate their model budget and evidence from the original answer. Child cancellation must propagate and a single local device may serialize generation. Expose large catalogs on demand only after filtering and check the live definition on every call.

The optional browser session uses a separate local process, isolated browser context and a navigation policy. A person must be able to take control or close that session. Managed shutdown stops owned resources. The application must never close unrelated browsers or processes.

## Export and recovery

Preview a bounded, versioned local export before restoring it into a new profile in one transaction. Include only selected data. Exclude grants, credentials, authorization decisions and live resources. Imported schedules are paused and require review, and restored conversations cannot reissue actions.

## Verification

Use two independent clients and a shared database to test same-name skills, searches, notification routing, selected model settings and overlapping runs. Exercise cancellation, stale identifiers, missing tools and failed imports with synthetic content. Validate the desktop contract using a temporary Windows profile and native CI on each target. No network messaging, billing changes or sync migration is required to exercise the local paths.
