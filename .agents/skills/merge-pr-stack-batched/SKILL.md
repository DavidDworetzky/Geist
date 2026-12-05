---
name: merge-pr-stack-batched
description: This skill should be used when Codex must take a set of open Geist pull requests (by number or search query), order any stacked PRs, drive each one through CI, local test, and review-comment gates until green, merge approved PRs one at a time into main without rebasing or force-pushing, run a combined batched test suite on the post-batch main SHA, and record the results in a release verification issue or PR description for human release review.
---

# Geist Batched PR Stack Merge

Merge a batch of open Geist pull requests into `main` one at a time, with evidence for every gate, then prove the combined result on `main`. Treat this as an operator workflow that stops and reports instead of forcing a merge through.

## Non-negotiable rules

1. Never force-push, rebase, amend, or rewrite a branch that has been pushed. Sync branches only with `git merge`.
2. Never merge without a valid approval on the exact current head SHA. David authors all PRs, so each PR needs a Pitchblend approval or another write collaborator's `APPROVED` review, and the `Pitchblend approval gate` status must pass.
3. Never merge with `--admin`, `--auto`, or any branch-protection bypass. Never approve your own work, dismiss reviews, or resolve another reviewer's thread without replying to it.
4. Merge one PR at a time. Every merged PR must target `main` at merge time.
5. Post `@pitchblend-ai review` only when the human operator asks for it. The comment body must be exactly that text and nothing else.
6. Respect Pitchblend scope limits for automated approval: at most 20 changed files and 1,000 changed lines (additions plus deletions), and no blocked paths (`pyproject.toml`, `uv.lock`, `package.json`, `package-lock.json`, Dockerfiles, compose files, `.github/`, migrations, database models, shared contracts, or security-sensitive paths). PRs exceeding these limits or touching blocked paths cannot use Pitchblend auto-approval; exclude them from automated-only batches unless they are split or explicitly assigned a human write collaborator to review and approve them without bypassing branch protection.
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
4. Exclude draft PRs, PRs whose base is outside the batch and is not `main`, and PRs exceeding Pitchblend limits or touching blocked paths unless a human write collaborator is explicitly designated to review and approve them (matching Rule 6). Report each exclusion.

Record the ordered list with title, head branch, base branch, head SHA, files, and changed lines.

## Step 2: Prepare the next PR

Work on exactly one PR at a time, in order.

When the PR is stacked and its parent has merged, retarget it to `main` and merge `main` into it so its diff contains only its own changes. Before merging `main`, verify that the local PR branch matches `origin/<head-branch>` so stale or unintended local commits are never pushed:

```bash
gh pr edit <number> --base main
git fetch origin main <head-branch>
git switch <head-branch>
if [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/<head-branch>)" ]; then
  echo "Local <head-branch> differs from origin/<head-branch>; stop and inspect before syncing."
  exit 1
fi
git merge --no-edit origin/main
git push origin <head-branch>
```

If no local branch `<head-branch>` exists yet, create it from `origin/<head-branch>` with `git switch -c <head-branch> --track origin/<head-branch>`. Use the same merge-sync whenever `main` has moved since the PR's last push. Resolve conflicts in a normal merge commit. Never run `git rebase` or `git push --force` or `--force-with-lease`.

Recheck the size after syncing:

```bash
gh pr view <number> --json changedFiles,additions,deletions,headRefOid
```

## Step 3: Run the gate loop

Repeat until every gate passes or the iteration limit is reached. One iteration is: check all gates, fix what failed, commit, merge-sync if needed, push, and wait for CI on the new head.

### Gate A: CI checks

The `Pitchblend approval gate` commit status is set to `pending` on every `synchronize` and stays `pending` until Step 4. Do **not** run `gh pr checks --watch` or `gh pr checks --required` in Gate A, because both wait on or fail against the pending approval gate before approval exists.

Instead, inspect non-gate checks via JSON and wait until none are `pending`:

```bash
gh pr checks <number> --json name,state,bucket \
  --jq '[.[] | select(.name != "Pitchblend approval gate")]'
```

Gate A passes when no non-gate check has `bucket == "pending"` and every non-gate check has `bucket` equal to `pass` or `skipping` (with any skipped job explicitly expected). For a failure, read the log before changing code:

```bash
gh run view <run-id> --log-failed
```

Save `gh pr checks <number> --required` for Step 5 after approval is granted.

### Gate B: Local tests

Follow `AGENTS.md` and `.agents/skills/geist-test-loop/SKILL.md`. Select lanes from the diff; run the backend and Docker lanes for every backend or runtime change.

```bash
if command -v pre-commit >/dev/null 2>&1; then
  pre-commit run --from-ref origin/main --to-ref HEAD
else
  echo "BLOCKED: pre-commit not installed (do not install without explicit approval)"
fi

docker compose up -d backend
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

If `pre-commit` is unavailable, do not install it without explicit approval; mark the pre-commit lane `BLOCKED` (or run equivalent manual checks using already-installed tools with explicit approval, and record that `pre-commit` itself did not run).

Run native MLX validation when the PR touches local inference, MLX runners, model loading, tokenization, generation, or `MLX_BACKEND=1` code paths:

```bash
make run MLX_BACKEND=1
```

Treat Docker startup errors, repeated tracebacks, failed health checks, and a failed `curl` as blocking. Mark a lane `BLOCKED` with its reason when the host cannot run it; never substitute another lane's pass.

### Gate C: Review comments

List unresolved review threads and the latest review state per reviewer. Paginate `reviewThreads` (and check `pageInfo.hasNextPage` / `totalCount` on nested connections) so busy PRs never miss an unresolved thread or review:

```bash
gh api graphql --paginate -F owner=DavidDworetzky -F repo=Geist -F number=<number> -f query='
query($owner: String!, $repo: String!, $number: Int!, $endCursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      reviewDecision
      reviewThreads(first: 100, after: $endCursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          isResolved
          isOutdated
          path
          line
          comments(first: 50) {
            pageInfo { hasNextPage }
            nodes { author { login } body url }
          }
        }
      }
      latestReviews(first: 50) {
        pageInfo { hasNextPage }
        nodes { author { login } state commit { oid } }
      }
    }
  }
}'
gh pr view <number> --comments
```

If any nested `comments.pageInfo.hasNextPage` or `latestReviews.pageInfo.hasNextPage` is `true`, paginate that connection explicitly or stop and report truncation before treating Gate C as complete.

The gate passes when:

- No reviewer's latest review is `CHANGES_REQUESTED`.
- Every Claude, Qwen, Codex, Pitchblend, and human thread is either fixed and resolved, or answered with a reply that explains why no change is needed.
- Top-level review summaries with actionable findings have a reply.

Fix valid findings in code. Reply to invalid findings with the reason. Leave `CHANGES_REQUESTED` from a human for that human to clear.

### Iteration limit

Stop the PR after the configured maximum (default `3`) fix iterations, or immediately when a failure needs a product decision, a dependency or lockfile change, secret access, or work outside the PR's scope. Report the PR number, head SHA, failing gate, evidence, and the attempted fixes. Continue with the next independent PR only when it does not depend on the stopped PR; stop the whole stack otherwise.

## Step 4: Obtain approval

Approvals are bound to a commit. Any new push, including a merge-sync, invalidates them, so request approval only after Gates A to C pass on the final head.

The `Pitchblend approval gate` commit status on `HEAD_SHA` is the authoritative approval check: `.github/scripts/pitchblend_review.py` (`approval_gate_source`) enforces the latest-decisive-review rule (so later `CHANGES_REQUESTED` or `DISMISSED` reviews override earlier approvals), `user.type` (`Bot` for Pitchblend, `User` for humans), PR author exclusion, and collaborator write permission (`/collaborators/{login}/permission`).

Check the gate status on `HEAD_SHA`, and optionally inspect paginated reviews as supporting context:

```bash
HEAD_SHA=$(gh pr view <number> --json headRefOid --jq .headRefOid)
gh api repos/DavidDworetzky/Geist/commits/$HEAD_SHA/status \
  --jq '.statuses[] | select(.context == "Pitchblend approval gate") | {state, description}'
gh api --paginate repos/DavidDworetzky/Geist/pulls/<number>/reviews \
  --jq '.[] | {user: .user.login, type: .user.type, state: .state, commit: .commit_id, submitted_at: .submitted_at}'
```

Approval is valid only when the `Pitchblend approval gate` status on `HEAD_SHA` is `success`. Treat the paginated review listing as supporting audit information only, not as a substitute for the gate.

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

Require `baseRefName` = `main`, `isDraft` = `false`, `mergeable` = `MERGEABLE`, all required checks passing (including `Pitchblend approval gate`), and a passing gate on `headRefOid`. Then merge, pinned to the approved SHA:

```bash
gh pr merge <number> --squash --match-head-commit <approved-head-sha>
```

Prefer squash merge. Do not delete a parent branch until every child PR has been retargeted to `main`.

After each merge:

1. Record the merge SHA: `MERGE_SHA=$(gh pr view <number> --json mergeCommit --jq .mergeCommit.oid)`.
2. Wait for `main` CI specifically for `MERGE_SHA` (not an arbitrary recent run):

   ```bash
   RUN_ID=$(gh run list --branch main --event push --limit 10 \
     --json databaseId,workflowName,headSha,status,conclusion \
     --jq "[.[] | select(.headSha == \"$MERGE_SHA\" and .workflowName == \"CI\")][0].databaseId")
   gh run watch "$RUN_ID" --exit-status
   ```

   If `RUN_ID` is empty, wait briefly for the push workflow to register and re-query before watching. Stop the batch if `main` CI fails.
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

1. Pre-commit: if `pre-commit` is installed, run `pre-commit run --all-files`; otherwise mark this lane `BLOCKED` (do not install without explicit approval) or run equivalent manual checks only with explicit approval.
2. Full backend pytest in Docker (`docker compose up -d backend` followed by the Gate B pytest command).
3. Frontend dependencies and suites: run `cd client/geist && npm ci --ignore-scripts --audit=false --fund=false`, then `npm run lint`, `CI=true npm test -- --watchAll=false --passWithNoTests`, and `npm run test:e2e`.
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

Do **not** commit batched test records into `plans/` — per `AGENTS.md` (SDLC -> planning), `/plans` is reserved strictly for backend-architecture plans, and verification records belong outside `/plans`.

Instead, populate [references/batched-tests-template.md](references/batched-tests-template.md) with the run date and every section (including skipped suites and failures), and publish it where David can review and sign off without violating `AGENTS.md`:

- Preferred: open a release-verification GitHub issue (for example, `Batched Tests YYYY-MM-DD`) containing the completed template for David's sign-off checklist.
- Alternative: include the completed template in the release PR description (or operator handoff summary) when the batch is tracked by a release PR.

## Final response

Lead with the batch outcome: merged, stopped, or reverted. Then provide:

- `main` SHA before and after the batch.
- Each PR with head SHA, merge SHA, approver, and gate results.
- Every PR that was skipped or stopped, with the failing gate and evidence.
- Batched suite results and blocked lanes with reasons.
- The URL of the batched-tests verification issue or PR description.
