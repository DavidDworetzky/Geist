# Local skill review

## Decisions and data flow

Open **Skill library** and choose **Review skills** to enable review for the
current profile. Choose **Review or correct** on an individual skill to begin
with its current instructions. Local review is off until the operator opts in.
Turning it off deletes the profile's counters, review dates, rejection marks
and pending proposals. Approved revisions, explicit pins and archived skills
survive this change.

The chat orchestrator records usage once, after a successful public turn is
persisted. A turn must have begun after opt-in. The service rechecks chat
ownership and privacy with a query that selects only its ID. Memory-off,
private, folder, vision and local-only turns are excluded. This includes
memory-off test chats. Routine runs pass the exact skill revision to the same
hook as interactive turns. Preflight, source previews and tool authorization
checks never increment counters.

The opt-in tables contain no chat IDs, raw chat material, provider responses,
tool inputs, images, credentials or results. The usage record holds a count
per skill plus last-use, review and dismissal information. Curation reads only
the approved instructions and corrections submitted in this panel. Known
sensitive values, hidden control characters and structured transcript markers
are rejected. Review does not call a model, provider, network service or tool.

## Changes a person can review

- A correction appends an instruction or replaces a unique passage in the
  current revision. Geist validates the proposed text and shows a diff with
  the reason before offering approval. Only one proposal can be pending per
  skill. The proposal body uses the existing at-rest encryption type.
- **Approve new revision** appends an immutable revision in the same
  transaction that retires the proposal. Review checks the profile, skill,
  proposal ID and base revision. Editing or restoring a revision invalidates
  an outstanding suggestion. Repeated or stale decisions cannot add a second
  revision.
- **Reject proposal** removes the suggestion and suppresses further automatic
  suggestions for that revision. It leaves every scheduled pin untouched.
  A person can still submit another correction.
- **Pin skill** protects a library item from deletion or archive. A routine's
  version pin independently prevents archive, including for a paused routine.
  An approved archive hides the skill from normal selection while preserving
  its complete version history and previous enabled state. Restore returns it
  to the library. Existing explicit disable and delete actions continue to pause
  dependent routines.

## Idle work

Once per minute an idle check can consider one due, opted-in profile. A pass
inspects at most 12 of its least recently reviewed skills. It stops starting
work after half a second or when a new run becomes active. The next automatic
pass for that profile is due in one hour. **Review now** invokes the same
bounded selection on demand.

A skill used three or more times may receive a proposal to collapse adjacent
identical instruction lines. After 90 days of inactivity a skill may instead
receive an archive suggestion. The inactivity period starts no earlier than
opt-in, the latest approved revision or the last eligible use. New use or a
library pin cancels a pending archive. Approval checks scheduled versions
again. The idle path has no operation that changes approved instructions or
archives a skill.

## Verification

`tests/api/test_skill_curation.py` exercises isolated profiles, both chat
completion paths, opt-out cleanup, concurrent approvals, revision history,
scheduled version protection, sensitive input rejection and idle bounds.
`SkillCuration.test.tsx` covers opt-in, review, rejection, pinning and
restoration inside the existing skill library.
