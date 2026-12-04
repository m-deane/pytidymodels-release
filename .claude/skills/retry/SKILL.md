---
name: retry
description: "Re-dispatch a failed agent — classifies the failure type first (stream idle timeout, tool-permission denial, objective drift, verification failure, context overflow, or external dependency failure), then applies that type's repair path. Invoke immediately after seeing \"API Error: Stream idle timeout - partial response received\" or any other classified agent-dispatch failure."
argument-hint: (no arguments — infers failed agent from context)
allowed-tools: Read, Write, Bash, Agent
cluster: orchestrate
priority: 50
when_to_use: "Immediately after an agent returns \"API Error: Stream idle timeout - partial response received\", or after any other agent-dispatch failure classified in §Failure classification below. Do not invoke for errors unrelated to agent dispatch (e.g. a failing unit test — use /debug-test-failure)."
disable-model-invocation: false
user-invocable: true
---

# Retry

**Jurisdiction:** Claude Code template · stream idle timeout recovery · agent re-dispatch

Invoke when an agent dispatch returns `API Error: Stream idle timeout - partial response received`. Do not retry automatically more than twice on the same task — escalate to the user instead.

> **Host note** (hosts without Claude Code's tool runner, such as Grok Bot and Cursor on Grok; Claude Code behaves as written):
> - No `Agent` tool or `model` parameter: re-dispatch as a Task subagent (Cursor) or an `executor` subagent (Grok Bot). Where Step 3 and Step 4 say `model: "sonnet"`, read it as "narrow the scope and cap the inline return at 150 words". Pass no model name.

---

## Step 1 — Find the failed agent's checkpoint

```bash
# List the most recent sprint checkpoint dir
ls -lt .claude/checkpoints/ | head -5

# Find any checkpoint file that is suspiciously small (< 200 bytes = likely partial)
find .claude/checkpoints/ -name "*.md" -size -200c 2>/dev/null
```

If no checkpoint is identifiable, ask: "Which agent timed out? Briefly describe its scope so I can re-dispatch."

---

## Step 2 — Check for partial work

Read any existing checkpoint file for the failed agent. Content that IS present is recoverable — identify:
- Sub-tasks completed (do not re-do these)
- Sub-tasks remaining (these go into the retry prompt)

If the checkpoint is a skeleton only (all TBD / empty sections), treat as no partial work.

---

## Step 2b — Read Autonomy Level

```bash
grep "autonomy-level" .claude/checkpoints/$(ls -t .claude/checkpoints/ 2>/dev/null | head -1)/session-conditions.md 2>/dev/null | tail -1
```

- `autonomous`: proceed with retry without asking the user; apply the decision tree below and dispatch immediately
- `supervised` or `assisted` (default): describe the retry plan and wait for user confirmation before dispatching

## Step 2c — Failure classification (run before Step 3)

Classify the failure before choosing a repair path. **A retry must change strategy or abort —
never re-dispatch the same agent with the same prompt twice.**

| Failure type | Signal | Repair path |
|---|---|---|
| Stream idle timeout | `API Error: Stream idle timeout - partial response received` | narrower scope + `model: sonnet` (Step 3 below) |
| Tool-permission denial | agent's checkpoint or transcript shows a denied/blocked tool call | correct `allowed-tools` or the L4 constraint that forbade it, then re-dispatch — retrying unchanged repeats the denial |
| Objective drift | `/synthesis-validator` or manual read flags output solving an adjacent problem | rewrite the L3 objective to be unambiguous, re-dispatch |
| Verification failure | `/checkpoint-gate` or fact-checker marks the checkpoint MISSING/DRIFTED | correct the L5 Facts / Conditions block the agent got wrong, re-dispatch with the correction named |
| Context overflow | output truncated, or `/context-budget` reports RED for the agent's scope | split scope in half per Step 3's first row; do not just retry at the same size |
| External dependency failure | network/API error unrelated to model behaviour (rate limit, outage) | **abort, do not retry** — surface to the user; blind retries waste cycles against a failure the agent cannot fix |

**Four-field failure signature** — record `{failure_type, step/location, error_summary,
strategy_tried}` for each attempt. Compare consecutive signatures: if `step/location` moved
further downstream than the prior attempt, the failure is making progress — treat this as
progress and reset the re-dispatch counter, rather than counting it against the cap. If the
signature is identical to the prior attempt (same type, same location, same strategy), that is
not a retry — do not re-dispatch; escalate per the ladder below instead.

**Escalation ladder** (four attempts, then stop — never label these `L1`–`L4`, that namespace
is reserved for this scaffold's Conditions layers):

| Attempt | Action |
|---|---|
| 1 | Change approach per the repair path table above — never repeat the failed strategy verbatim |
| 2 | Run a five-step investigation before re-dispatching: read the checkpoint, check tool permissions, check the Conditions block, check scope size, compare against the failure signature of attempt 1 |
| 3 | Apply a seven-point pre-flight checklist before dispatch: scope size, model, brief written, Conditions block complete, tools allowed, prior signature compared, checkpoint path defined |
| 4 | Do not re-dispatch. Write a structured failure report (failure type, all four signatures, repair paths already tried) and stop — surface to the user |

*Adapted from yan-labs/yan-skills@3e67348 (MIT) and cookys/autopilot@af580d9 (MIT) — see
`.claude/ATTRIBUTIONS.md`.*

## Step 3 — Decide retry strategy

Apply this decision tree exactly:

| Condition | Action |
|-----------|--------|
| Scope had >5 files OR task combined research + implementation | Split into two agents, each with half the scope. Keep original model. |
| Scope ≤5 files, focused single-type task (implementation only or research only) | Retry same scope with `model: "sonnet"`. Enforce ≤150-word inline constraint. |
| Second consecutive timeout on same task (this is already a retry) | Retry with `model: "sonnet"` AND split scope in half, regardless of original size. |

When in doubt: sonnet + smaller scope is always safer than opus + full scope.

---

## Step 4 — Construct and dispatch retry prompt

The retry agent prompt MUST include all of these:

1. The original L3 objective (from context or the failed checkpoint)
2. Only the remaining sub-tasks (exclude anything already in checkpoint)
3. This constraint verbatim at the top of the prompt:

> **TIMEOUT PREVENTION — read this first:**
> Write your checkpoint file BEFORE generating any inline content. After writing the checkpoint, return ≤150 words inline only: files touched, 3 decisions, result. No code blocks inline. Stop immediately after the summary.

4. The checkpoint path: `.claude/checkpoints/{sprint_id}/{agent_name}-retry.md`

Set `model: "sonnet"` on the Agent tool call if Step 3 determined sonnet is needed.

---

## Step 5 — Verify

After the retry agent completes:

```bash
# Verify checkpoint was written and is substantive
[ -f ".claude/checkpoints/{sprint_id}/{agent_name}-retry.md" ] \
  && wc -c ".claude/checkpoints/{sprint_id}/{agent_name}-retry.md" \
  || echo "MISSING: retry checkpoint not written"
```

- Checkpoint exists and > 200 bytes → success, proceed with sprint synthesis
- Checkpoint missing or tiny → "Second timeout. Recommend: break this task into 3 sequential single-file agents with `model: 'sonnet'` each rather than one parallel agent."

Do not retry a third time automatically — surface to the user.

---

## Switch variables

| Variable | Correct assumption | Wrong assumption → consequence |
|----------|-------------------|-------------------------------|
| model-parameter | Set `model` on the Agent tool call itself | Pass model as a prompt instruction → has no effect, agent still uses default model |
| scope-check | Check the most recent sprint's checkpoint dir | Check all checkpoints → identifies wrong sprint's agent as failed |
| partial-recovery | Read checkpoint before re-dispatching | Skip checkpoint check → re-does completed work unnecessarily |
