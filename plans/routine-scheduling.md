# Routine scheduling and supervision

## Stored contract

Keep the existing routine and run tables. The occurrence key remains the pair of routine ID and UTC scheduled time. A routine may specify an interval, an IANA-zone cron expression, or one absolute future timestamp. The editor requests the next three times from the same scheduling code used for creation. It renders those instants in the viewer's local time zone. Cron skips nonexistent minutes and uses the first occurrence of a repeated minute.

Store an optional total number of scheduled claims. A successful atomic claim spends one slot, including a claim that later fails, times out, or is interrupted. A manual test saves the normal next occurrence and restores it after claim. It never spends a slot or enables a disabled routine. A completed schedule requires a new future timestamp or a larger total before it can resume.

On wake, find the last occurrence at or before the current time. The default policy runs only that occurrence. With skip selected, occurrences over two minutes late are recorded as skipped without inference. The grace period covers normal one-minute scheduler polling. Record the first and last missed times together on the run. An expired one-shot ends. Never retry a run with an uncertain outcome automatically.

## Authorization and review

Store suggestions disabled and pending. Accept and dismiss are explicit, workspace-bound decisions. Reject direct edits and test runs for pending suggestions. Recheck sources and pinned instructions on acceptance. The scheduler claims approved routines only, including after restart.

Pin an exact skill ID and revision on the routine and the run. Validate on save and again before execution. Pause on revocation or a missing revision. The runner gets only the approved instructions. Check the page and predecessor graph on changes and advance monitored state in the same transaction as the final outcome. Limit turns, tool calls and time for each routine. Tool selection can only narrow workspace access. A missing list inherits the workspace policy and an empty list disables all tools.

Keep the optional read-only profile, connection IDs and versions, and recipient list together in an encrypted column when workspace encryption is enabled. A missing list inherits the workspace policy. An empty list denies all matches. Verify enabled accounts in the same workspace on save, approval, claim, tool discovery and dispatch. A stale connection pauses the routine before a claim can consume a slot. Recheck after a provider returns to avoid publishing a success after revocation.

## Lifecycle and verification

The local operator can check health and the next due time, pause new claims, cancel an active run, resume or drain. Serialize claims with pause and use one worker even after cancellation. Report stalled workers until they exit. Notify the result service only after committing the outcome. Keep the standalone polling loop independent of the desktop.

Test schedule calculations at both daylight-saving transitions, missed windows, claim races, finite completion, stale skills, suggestion decisions and manual runs. Exercise authentication, ownership, limits, pause during a batch, cancellation and draining. Verify the editor sends only changed fields and previews the saved schedule without dispatching work.
