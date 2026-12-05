# Batched Tests YYYY-MM-DD

## Batch Summary

- Outcome: `MERGED` | `PARTIAL` | `STOPPED` | `REVERTED`
- Operator:
- Batch input: <PR numbers or search query>
- Merge order and reason: <stack bottom-up, dependency, risk>
- `main` SHA before batch: `<MAIN_BEFORE>`
- `main` SHA after batch: `<MAIN_AFTER>`
- Batched suite ran on SHA: `<MAIN_AFTER or revert SHA>`
- Record location (release verification issue or PR description; do not commit under `plans/`): <URL>
- Commits in batch: `git log --oneline <MAIN_BEFORE>..<MAIN_AFTER>`
- Host: <OS, architecture, Docker version, Apple silicon yes/no>

## Pull Requests

| PR | Title | Head SHA | Merge SHA | Approver | CI | Local tests | Reviews | Iterations | Status |
|---|---|---|---|---|---|---|---|---|---|
| #000 | <title> | `<sha>` | `<sha>` | pitchblend-ai[bot] / <login> | pass | pass | resolved | 1 | merged |

Excluded or stopped PRs:

| PR | Title | Reason | Failing gate | Evidence |
|---|---|---|---|---|
| #000 | <title> | <draft, over size limit, iteration limit, needs human review> | <A, B, C, approval> | <link or log excerpt> |

## Test Suites Run

| Suite | Command | Result | Duration | Notes |
|---|---|---|---|---|
| Pre-commit | `pre-commit run --all-files` (or `BLOCKED` if unavailable) | pass / fail / blocked | | |
| Backend pytest (Docker) | `docker compose up -d backend && docker compose exec -T backend /bin/bash -lc 'cd /opt/geist && PYTHONPATH=/opt/geist pytest'` | <passed/failed/skipped counts> | | |
| Frontend install | `cd client/geist && npm ci --ignore-scripts --audit=false --fund=false` | | | |
| Frontend lint | `cd client/geist && npm run lint` | | | |
| Frontend unit | `cd client/geist && CI=true npm test -- --watchAll=false --passWithNoTests` | | | |
| Browser e2e | `cd client/geist && npm run test:e2e` | | | |
| Docker smoke | `docker compose up -d --build && docker compose ps` | | | |
| Docker logs | `docker compose logs --tail=120 backend frontend` | <errors found or none> | | |
| Backend health | `curl -fsS http://localhost:5001/health/ready` | | | |
| Frontend curl | `curl -fsS http://localhost:3000` | | | |
| Browser UI smoke | chat and settings per geist-test-loop | | | |
| Native MLX | `make run MLX_BACKEND=1` | pass / fail / blocked / not applicable | | |

### Targeted Tests per Merged PR

| PR | Area | Command | Result |
|---|---|---|---|
| #000 | <services/agents/frontend area> | `<focused pytest or playwright command>` | |

## Skipped Tests

| Suite or test | Reason | Risk of skipping | Follow-up owner |
|---|---|---|---|
| <name> | <host cannot run MLX, missing model weights, not applicable to diff> | | |

## Failures and Regressions

| Suite or test | First failing SHA | Responsible PR | Evidence | Action |
|---|---|---|---|---|
| <name> | `<sha>` | #000 | <log excerpt or link> | <fixed in #000, reverted in #000, accepted as known issue> |

Reverts performed:

- None, or `#000` reverted by `#000` (merge SHA `<sha>`), batched suite rerun on `<sha>`.

## Release Recommendation

- Recommendation: `RELEASE` | `RELEASE WITH KNOWN ISSUES` | `DO NOT RELEASE`
- Rationale:
- Known issues and mitigations:

## Human Sign-Off

- [ ] Batch contents and merge order reviewed.
- [ ] Every merged PR had a valid approval on its merged head SHA.
- [ ] No force-push, rebase, admin merge, or dismissed review occurred.
- [ ] `main` CI is green on the post-batch SHA.
- [ ] Batched suite results reviewed, including skipped and blocked lanes.
- [ ] Failures, regressions, and reverts are understood and resolved or accepted.
- [ ] Native MLX validation completed or its absence is accepted.
- [ ] Release approved by: ____________ on ____________
