---
name: run-proceed
description: Execute the action Claude described in its most recent turn — with a brief acknowledgment, a safety check for irreversible actions, and immediate execution otherwise
argument-hint: (no arguments needed — reads prior turn context)
allowed-tools: Read, Write, Edit, Bash, Grep, Glob
cluster: orchestrate
priority: 30
when_to_use: When the user says "proceed", "go ahead", "do it", "run it", "yes do that", "execute that", or "make it so"
model: sonnet
disable-model-invocation: false
user-invocable: true
---

# Proceed

Execute the action described in the immediately preceding assistant turn.

## Step 1: Reconstruct Intent

From the prior turn, extract:

1. **Action**: What was Claude about to do? (e.g., "create a module for X", "run the test suite", "push a PR")
2. **Files**: Which files would be created, modified, or deleted?
3. **Commands**: Which shell commands would be run?
4. **Reversibility**: Can this be undone easily? (git reset, file restore, etc.)

State this out loud in one sentence before acting:

> "Proceeding with: [one-sentence summary of the action]."

## Step 2: Safety Gate

Proceed unless `P(irreversible harm)·cost > cost of one interruption`.

- **P(irreversible harm)** — High: push, PR, delete, production migration, external API/email/webhook. Medium: overwrite a file not tracked by git. Low: git-tracked edit, lint, test, read, new in-repo file.
- **cost** — blast radius if the action is wrong (shared remote, data loss, external side effect).
- **cost of one interruption** — one user confirm (yes/no).

Escalate (confirm) when the product is High, or Medium with shared/untracked blast. Proceed without confirm when the product is Low — the user can undo with `git checkout` / `git reset`.

### Requires explicit confirmation before proceeding (High / Medium-shared):
- `git push` / opening a pull request (affects remote/shared state)
- File deletion (especially outside the project directory)
- Database migrations (against production)
- Any operation that overwrites a file not tracked by git
- Sending external requests (email, webhooks, API calls)

If the action hits any of the above, say:

> "This action is [irreversible / affects shared state]: [describe exactly what will happen]. Confirm? (yes/no)"

Wait for confirmation. Do NOT proceed until the user replies affirmatively.

### Safe to execute immediately (Low — no confirmation):
- File edits that are tracked in git
- Running lint, build, or test commands
- Creating new files within the project
- Reading files or searching the codebase
- Any operation the user can undo with `git checkout` or `git reset`

## Closed choices

Use this section when the pending action is a choice among named options, including a tool call the model is about to make. Step 2 still applies.

1. List the options, and always include `escalate`.
2. Class each option as read-only, reversible, or destructive. Destructive covers delete, push, pay, send, and sign. It also covers any write a rerun could repeat.
3. If a score is attached to an option and the chosen option has no score of its own, refuse. That refusal ends the section. Copying the highest score from a different option is a refusal, and a missing score means the choice fails closed.
4. If a judge was supposed to return a score and the return is missing, malformed, or unauthenticated, the case fails. Treat that return as a failure. That failure ends the section.
5. Apply the bands only when a score or a judge return is already attached. Act only when the top option is at least 0.80 and leads the runner-up by at least 0.20, and the safety gate in Step 2 also allows it. Otherwise escalate.
6. When no score and no judge return is attached, end the section on one exit: a human choice of a named option, `escalate`, or refuse. Step 2 applies alone to that choice. Leave the 0.80 and 0.20 test unused on that choice.
7. Generate when the output is unknown beforehand. Score when the option list is known.

These bands are a starting policy for this procedure. Raise them when the consequence is high. Calling an external decision service is out of scope for this skill.

## Step 3: Execute

Run the action. Follow the project's quality gates:

- After editing source files: run lint (if applicable) to catch immediate issues
- After completing an implementation task: offer to run the project's quality gates (build + tests)
- After creating a new module: remind the user to register it in the project's entry/registry file (if applicable)
- After a schema change: remind the user to run schema generation and migration commands (if applicable)

## Step 4: Report

After execution, provide:

1. **Done**: What was completed
2. **Files touched**: List each file created or modified
3. **Next step**: What the user should do or say next (if anything)

Keep it brief. The user said "proceed" — they want action, not narration.

## Dry Run Mode

If the user says "proceed (dry run)" or "proceed — show me what you'd do first":

- List every file that would be created or modified with a one-line description
- List every command that would be run in order
- Do NOT execute anything
- End with: "Ready to proceed. Say 'proceed' to execute."

## Edge Cases

**If the prior turn described multiple options**: Apply Closed choices. With no score and no judge return, a human choice of a named option, escalate, or refuse ends the section, and Step 2 applies alone. Leave the 0.80 and 0.20 test unused, and treat borrowing a probability from a different option as a refusal.

**If the prior turn was ambiguous about scope**: State your assumption explicitly before acting. Example: "I'm interpreting this as [scope]. Proceeding." Give the user one sentence to stop you if wrong.

**If nothing was described in the prior turn**: Say "I don't have a pending action from our last exchange. What would you like me to do?" and stop.
