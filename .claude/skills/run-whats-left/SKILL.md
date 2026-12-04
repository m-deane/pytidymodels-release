---
name: run-whats-left
description: Scan open plan files (if any), git status, and recent activity to produce a prioritised punch list of remaining work
argument-hint: (no arguments — reads plan files and git state)
allowed-tools: Bash, Read
cluster: session
priority: 50
when_to_use: When the user asks what work remains, what's left to do, anything else, or what's next
disable-model-invocation: false
user-invocable: true
---

# What's Left

## Step 1: Collect Signals

> **Host note** (hosts without Claude Code's tool runner, such as Grok Bot and Cursor on Grok; Claude Code behaves as written):
> - Each bang line (a line that starts with an exclamation mark and a backticked command) is a command to run. Run each, keep the output, and use only that output in Step 3. A failing line does not stop the skill: record it as a signal gap and go on.

Each line below must exit 0, because a failing `!` line stops the skill from loading. Each one also prints a message when it has nothing to show, so an empty result is never mistaken for a failed command.

Plan files (most recent first):
!`ls -t .claude_plans/ 2>/dev/null | head -5 | grep . || echo "(no plan files: .claude_plans/ is missing or empty in $(pwd))"`

Git status (uncommitted work):
!`[ "$(git rev-parse --is-inside-work-tree 2>/dev/null)" = true ] && { git status --short | grep . || echo "(working tree clean)"; } || echo "(no git work tree at $(pwd): $(git rev-parse --is-inside-work-tree 2>&1 | head -1); cd into the repo and re-run /run-whats-left)"`

Stash (interrupted work):
!`[ "$(git rev-parse --is-inside-work-tree 2>/dev/null)" = true ] && { git stash list | grep . || echo "(no stashes)"; } || echo "(no git work tree: $(git rev-parse --is-inside-work-tree 2>&1 | head -1))"`

Recent commits (what just shipped):
!`git rev-parse --git-dir >/dev/null 2>&1 && { git log --oneline -5 2>/dev/null || echo "(no commits yet)"; } || echo "(no git work tree at $(pwd): $(git rev-parse --git-dir 2>&1 | head -1))"`

## Step 2: Read the Most Recent Plan (if present)

If `.claude_plans/` exists and contains files, read the most recent one. Otherwise skip to Step 3. Scan for:

- Unchecked checkboxes: `- [ ]`
- Lines containing `TODO`, `FIXME`, `PENDING`, `NOT DONE`, `SKIPPED`
- Any section marked as incomplete, deferred, or "next session"

## Step 3: Produce the Punch List

Output a single "REMAINING WORK" block. Constraints:

- Maximum 15 lines total
- Sort by priority: blocking issues first, then quick wins, then deferred items
- Each line: `[P1/P2/P3] <one-sentence description>`
- Flag uncommitted files as `[IN PROGRESS]`
- If Step 1 printed `(no git work tree at …)`, make the first line `Git state not checked: no usable git work tree at {path} ({the git message shown}).` and do not claim the working tree is clean
- If nothing remains: "Nothing outstanding — working tree is clean and all plan items are checked off."

Do not execute any items. This is a read-only audit.
