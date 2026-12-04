---
name: sync
description: Commit all staged changes with a conventional message, then confirm the push target and push — the complete commit + push sequence in one action
argument-hint: (no arguments — reads current git state)
allowed-tools: Bash(git status), Bash(git diff *), Bash(git log *), Bash(git add *), Bash(git commit *), Bash(git remote *), Bash(git push *)
cluster: ship
priority: 50
when_to_use: When the user says "sync" meaning commit and push in one action
disable-model-invocation: true
user-invocable: true
---

# Sync

Sync = commit + push. Two phases, one gate.

## Phase 1: Commit

### Step 1: Read Current State

!`[ "$(git rev-parse --is-inside-work-tree 2>/dev/null)" = true ] && { git status --short | grep . || echo "(working tree clean)"; } || echo "STOP: $(pwd) is not a usable git work tree ($(git rev-parse --is-inside-work-tree 2>&1 | head -1)); cd into the repo before this skill writes git state"`
!`[ "$(git rev-parse --is-inside-work-tree 2>/dev/null)" = true ] && { git diff HEAD --stat 2>/dev/null | grep . || echo "(no changes against HEAD, or no commits yet)"; } || echo "STOP: $(pwd) is not a usable git work tree ($(git rev-parse --is-inside-work-tree 2>&1 | head -1)); cd into the repo before this skill writes git state"`
!`[ "$(git rev-parse --is-inside-work-tree 2>/dev/null)" = true ] && { git log --oneline -5 2>/dev/null | grep . || echo "(no commits yet)"; } || echo "STOP: $(pwd) is not a usable git work tree ($(git rev-parse --is-inside-work-tree 2>&1 | head -1)); cd into the repo before this skill writes git state"`

### Step 2: Stage Relevant Files

Stage all modified/untracked files by name. Never stage `.env*`, `node_modules/`, `.next/`, `*.pem`, `*.key`.

If working tree is already clean, skip to Phase 2.

### Step 3: Commit

Write a conventional commit message matching recent commit style. Commit with Co-Authored-By trailer.

## Phase 2: Push

### Step 4: Delegate to `/safe-push`

Run `/safe-push`'s procedure for the remote-confirmation-and-push gate (Steps 1-4 of that skill: show remotes and branch, confirm the target explicitly with the user, run the project's quality gate, then push). Do not re-implement that gate here — `/safe-push` is the one place this scaffold states "confirm remote → quality gate → push" (per CLAUDE.md's Git Remotes section), and this skill's own job is Phase 1 (commit) plus naming the push as the thing to confirm, not restating the confirmation mechanics.

After the push succeeds:
```
Synced: <commit-hash> pushed to <remote>/<branch>
Commits pushed: <count>
```
