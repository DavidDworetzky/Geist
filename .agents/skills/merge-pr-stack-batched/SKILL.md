---
name: merge-pr-stack-batched
description: This skill should be used when Codex must take a set of open Geist pull requests (by number or search query), order any stacked PRs, drive each one through CI, local test, and review-comment gates until green, merge approved PRs one at a time into main without rebasing or force-pushing, run a combined batched test suite on the post-batch main SHA, and record the results in plans/batched-tests-YYYY-MM-DD.md for human release review.
---

# Geist Batched PR Stack Merge

Merge a batch of open Geist pull requests into `main` one at a time, with evidence for every gate, then prove the combined result on `main`. Treat this as an operator workflow that stops and reports instead of forcing a merge through.

## Non-negotiable rules

1. Never force-push, rebase, amend, or rewrite a branch that has been pushed. Sync branches only with `git merge`.
2. Never merge without a valid approval on the exact current head SHA. David authors all PRs, so each PR needs a Pitchblend approval or another write collaborator's `APPROVED` review, and the `Pitchblend approval gate` status must pass.
3. Never merge with `--admin`, `--auto`, or any branch-protection bypass. Never approve your own work, dismiss reviews, or resolve another reviewer's thread without replying to it.
4. Merge one PR at a time. Every merged PR must target `main` at merge time.
5. Post `@pitchblend-ai review` only when the human operator asks for it. The comment body must be exactly that text and nothing else.
6. Keep each PR under Pitchblend limits: at most 20 changed files and 1,000 changed lines (additions plus deletions). Pitchblend refuses `pyproject.toml`, `uv.lock`, `package.json`, `package-lock.json`, Dockerfiles, compose files, `.github/`, migrations, database models, shared contracts, and security-sensitive paths. Keep those changes in separate PRs that need a human collaborator's approval.
7. Stop the batch and report when `main` is red. Do not merge onto a failing `main`.
8. Never read `.env` or `.env.*`. Do not install packages, models, or toolchains without explicit approval.
9. Do not comment on, approve, or merge PRs outside the requested batch.

## Inputs

- PR numbers, for example `#431 #432 #433`, or a `gh` search query, for example `is:open author:DavidDworetzky label:batch-2026-12`.
- Optional: maximum fix iterations per PR (default `3`).
- Optional: whether native MLX validation is available on this host.

## Step 1: Resolve the batch and its order

Start from a clean, current `main`:

```bash
git status --short
git fetch origin main
git switch main
git merge --ff-only origin/main
MAIN_BEFORE=$(git rev-parse HEAD)
gh run list --branch main --limit 5
```

Stop when `git status --short` shows unrelated changes or the latest `main` CI run is failing.

List the candidate PRs:

```bash
gh pr list --state open --search "<query>" \
  --json number,title,headRefName,baseRefName,headRefOid,isDraft,additions,deletions,changedFiles
gh pr view <number> \
  --json number,title,headRefName,baseRefName,headRefOid,isDraft,mergeable,reviewDecision,files
```

Build the merge order:

1. A PR whose `baseRefName` is another batch PR's `headRefName` is stacked on that PR. Order each stack bottom-up: the PR based on `main` first.
2. Order independent PRs by dependency (shared files, migrations, contracts) and then by risk, lowest first.
3. Alembic migrations must stay linear. When two batch PRs add sibling revisions, update `down_revision` in the later PR with a normal commit after the earlier PR merges.
4. Exclude draft PRs, PRs over the Pitchblend size limits that have no human reviewer, and PRs whose base is outside the batch and is not `main`. Report each exclusion.

Record the ordered list with title, head branch, base branch, head SHA, files, and changed lines.

## Step 2: Prepare the next PR

Work on exactly one PR at a time, in order.

When the PR is stacked and its parent has merged, retarget it to `main` and merge `main` into it so its diff contains only its own changes:

```bash
gh pr edit <number> --base main
git fetch origin main <head-branch>
git switch <head-branch>
git merge --ff-only origin/<head-branch>
git merge --no-edit origin/main
git push origin <head-branch>
```

Use the same merge-sync whenever `main` has moved since the PR's last push. Resolve conflicts in a normal merge commit. Never run `git rebase` or `git push --force` or `--force-with-lease`.

Recheck the size after syncing:

```bash
gh pr view <number> --json changedFiles,additions,deletions,headRefOid
```

## Step 3: Run the gate loop

Repeat until every gate passes or the iteration limit is reached. One iteration is: check all gates, fix what failed, commit, merge-sync if needed, push, and wait for CI on the new head.

### Gate A: CI checks

```bash
gh pr checks <number> --watch --fail-fast
gh pr checks <number> --required
```

Every check must be `pass` or an explicitly expected `skipping`. For a failure, read the log before changing code:

```bash
gh run view <run-id> --log-failed
```

The `Pitchblend approval gate` is expected to stay pending until Step 4; it is not a Gate A failure.

### Gate B: Local tests

Follow `AGENTS.md` and `.agents/skills/geist-test-loop/SKILL.md`. Select lanes from the diff; run the backend and Docker lanes for every backend or runtime change.

```bash
pre-commit run --from-ref origin/main --to-ref HEAD

docker compose up -d db backend
docker compose exec -T backend /bin/bash -lc 'cd /opt/geist && PYTHONPATH=/opt/geist pytest'

docker compose up -d --build
docker compose ps
docker compose logs --tail=120 backend
docker compose logs --tail=120 frontend
curl -fsS http://localhost:5001/health/ready
curl -fsS http://localhost:3000

cd client/geist
npm ci --ignore-scripts --audit=false --fund=false
npm run lint
CI=true npm test -- --watchAll=false --passWithNoTests
npm run test:e2e
```

Run native MLX validation when the PR touches local inference, MLX runners, model loading, tokenization, generation, or `MLX_BACKEND=1` code paths:

```bash
make run MLX_BACKEND=1
```

Treat Docker startup errors, repeated tracebacks, failed health checks, and a failed `curl` as blocking. Mark a lane `BLOCKED` with its reason when the host cannot run it; never substitute another lane's pass.

### Gate C: Review comments

List unresolved review threads and the latest review state per reviewer:

```bash
gh api graphql -F owner=DavidDworetzky -F repo=Geist -F number=<number> -f query='
query($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      reviewDecision
      reviewThreads(first: 100) {
        nodes { isResolved isOutdated path line comments(first: 20) { nodes { author { login } body url } } }
      }
      latestReviews(first: 50) { nodes { author { login } state commit { oid } } }
    }
  }
}'
gh pr view <number> --comments
```

The gate passes when:

- No reviewer's latest review is `CHANGES_REQUESTED`.
- Every Claude, Qwen, Codex, Pitchblend, and human thread is either fixed and resolved, or answered with a reply that explains why no change is needed.
- Top-level review summaries with actionable findings have a reply.

Fix valid findings in code. Reply to invalid findings with the reason. Leave `CHANGES_REQUESTED` from a human for that human to clear.

### Iteration limit

Stop the PR after the configured maximum (default `3`) fix iterations, or immediately when a failure needs a product decision, a dependency or lockfile change, secret access, or work outside the PR's scope. Report the PR number, head SHA, failing gate, evidence, and the attempted fixes. Continue with the next independent PR only when it does not depend on the stopped PR; stop the whole stack otherwise.

## Step 4: Obtain approval

Approvals are bound to a commit. Any new push, including a merge-sync, invalidates them, so request approval only after Gates A to C pass on the final head.

Check for a valid approval on the current head:

```bash
HEAD_SHA=$(gh pr view <number> --json headRefOid --jq .headRefOid)
gh api repos/DavidDworetzky/Geist/pulls/<number>/reviews \
  --jq '.[] | select(.state == "APPROVED") | {user: .user.login, commit: .commit_id}'
gh api repos/DavidDworetzky/Geist/commits/$HEAD_SHA/status \
  --jq '.statuses[] | select(.context == "Pitchblend approval gate") | {state, description}'
```

A valid approval is `pitchblend-ai[bot]` or a collaborator with write access, with `commit_id` equal to `HEAD_SHA`, and the gate status is `success`.

When no approval exists, report that the PR is ready for approval. When the human operator asks for Pitchblend, post exactly:

```bash
gh pr comment <number> --body "@pitchblend-ai review"
```

Pitchblend evaluates only non-draft PRs targeting `main`. When it answers "human review required", wait for a human collaborator; do not split, rename, or reshape the PR to evade its policy.

## Step 5: Merge one PR

Confirm immediately before merging:

```bash
gh pr view <number> --json baseRefName,headRefOid,mergeable,mergeStateStatus,reviewDecision,isDraft
gh pr checks <number> --required
```

Require `baseRefName` = `main`, `isDraft` = `false`, `mergeable` = `MERGEABLE`, all required checks passing, and an approval on `headRefOid`. Then merge, pinned to the approved SHA:

```bash
gh pr merge <number> --squash --match-head-commit <approved-head-sha>
```

Prefer squash merge. Do not delete a parent branch until every child PR has been retargeted to `main`.

After each merge:

1. Record the merge SHA: `gh pr view <number> --json mergeCommit --jq .mergeCommit.oid`.
2. Wait for `main` CI: `gh run list --branch main --limit 3` and `gh run watch <run-id>`. Stop the batch if it fails.
3. Return to Step 2 for the next PR. Merge-sync it from `main`, rerun all gates, and obtain a fresh approval.

## Step 6: Run the batched suite on main

After the last PR in the batch merges and `main` CI is green:

```bash
git fetch origin main
git switch main
git merge --ff-only origin/main
MAIN_AFTER=$(git rev-parse HEAD)
git log --oneline "$MAIN_BEFORE..$MAIN_AFTER"
```

Run every suite against `MAIN_AFTER`, from a clean worktree:

1. `pre-commit run --all-files`
2. Full backend pytest in Docker (Gate B command).
3. Frontend lint and unit tests, then `npm run test:e2e`.
4. Docker smoke: `docker compose up -d --build`, `ps`, `logs`, and both `curl` checks.
5. Browser UI smoke for chat and settings from the geist-test-loop skill.
6. Native `make run MLX_BACKEND=1` when any merged PR touched native or local-model behavior.
7. Targeted tests for each merged PR's area, for example `PYTHONPATH=/opt/geist pytest -q tests/services/<area>` or a single Playwright spec with `npx playwright test e2e/<spec>.spec.ts`.

Record the exact command, result, and duration of each suite. Never mark a skipped suite as passed.

## Step 7: Handle batch failures

When the batched suite fails on `main`:

1. Stop further merges. Identify the responsible PR with the targeted tests, `git log`, and, when needed, `git bisect run` on a local branch (never pushed).
2. Revert through a new PR; never push to `main` directly or force-push:

   ```bash
   git switch -c revert-pr-<number> origin/main
   git revert --no-edit <merge-sha>
   git push -u origin revert-pr-<number>
   gh pr create --base main --title "Revert #<number>: <title>" --body "<failure evidence>"
   ```

3. Run the revert PR through Steps 3 to 5 like any other PR, including approval.
4. When several PRs are implicated, revert newest first, one PR at a time.
5. Rerun the batched suite on the new `main` SHA and record both runs.

## Step 8: Record results

Copy [references/batched-tests-template.md](references/batched-tests-template.md) to `plans/batched-tests-YYYY-MM-DD.md` using the date the suite ran. Append `-2`, `-3`, and so on when a file for that date already exists. Fill every section, including skipped suites and failures.

Commit the file on a new branch and open a documentation PR targeting `main` for David to review. Do not merge it; the human sign-off checklist in that file gates the release.

## Final response

Lead with the batch outcome: merged, stopped, or reverted. Then provide:

- `main` SHA before and after the batch.
- Each PR with head SHA, merge SHA, approver, and gate results.
- Every PR that was skipped or stopped, with the failing gate and evidence.
- Batched suite results and blocked lanes with reasons.
- The URL of the batched-tests PR.
