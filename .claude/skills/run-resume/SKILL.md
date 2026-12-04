---
name: run-resume
description: Detect and resume an interrupted sprint — reads checkpoint directory, identifies incomplete agents, re-dispatches only the failed units
argument-hint: "[sprint-id] | (omit to use most recent)"
allowed-tools: Read, Write, Bash, Agent
cluster: orchestrate
priority: 50
when_to_use: When the user wants to resume interrupted work, recover from a timeout, or continue a partially completed agent sprint
disable-model-invocation: false
user-invocable: true
---

# Resume Interrupted Sprint

## Detect Incomplete Work

> **Host note** (hosts without Claude Code's tool runner, such as Grok Bot and Cursor on Grok; Claude Code behaves as written):
> - Each bang line (a line that starts with an exclamation mark and a backticked command) is a command to run. Run both and use the output for the analysis below.

Find checkpoints:
!`ls -lt .claude/checkpoints/ 2>/dev/null | head -10`

Read the most recent (or specified) manifest:
!`cat .claude/checkpoints/$(ls -t .claude/checkpoints/ 2>/dev/null | head -1)/manifest.json 2>/dev/null || echo "No checkpoints found"`

## Analysis

1. Compare agents listed in manifest vs. output files present in the checkpoint directory
2. An agent is **complete** if its `.md` output file exists and is non-empty
3. An agent is **incomplete** if its output file is missing or empty
4. Record the runtime ID the incomplete unit was running on. If resumption moves that unit to another runtime, record the destination runtime ID as well
5. Same-runtime continuation reuses the session. A runtime change requires a fresh session: reject a session ID that belongs to another runtime, and do not pass it to the destination

List completed agents and incomplete agents. Include the source and destination runtime IDs (they match when the session is reused).

## Summarise Completed Work

Before re-dispatching incomplete agents, compress each completed agent's output into a 3-line summary:
1. **What was done**: one sentence on the agent's completed work
2. **Key decisions**: one sentence on non-obvious choices the agent made
3. **Blockers found**: one sentence on issues flagged (or 'none')

Include these summaries in the re-dispatch prompt for incomplete agents as context: 'The following agents have already completed: {summaries}'. This prevents re-dispatched agents from duplicating or contradicting completed work.

## Read Autonomy Level

```bash
grep "autonomy-level" .claude/checkpoints/$(ls -t .claude/checkpoints/ 2>/dev/null | head -1)/session-conditions.md 2>/dev/null | tail -1
```

Default to `supervised` if not found.

## Confirm Before Re-Dispatching

Show the user:
- Sprint goal (from manifest)
- Completed agents and what they produced (one-line summary per file)
- Incomplete agents that will be re-dispatched
- Source runtime ID and destination runtime ID (the same ID when the session is reused)

**If `autonomy-level: autonomous`**: skip confirmation — print the re-dispatch plan and proceed immediately.
**Otherwise** (`assisted` or `supervised`): wait for confirmation before dispatching.

## Re-Dispatch

Re-dispatch only the incomplete agents with their original scope instructions (read from manifest). Include the same checkpoint-write instruction at the end of each agent prompt.

**Runtime change.** When the destination runtime differs from the source, open a fresh session. The re-dispatch prompt is a handoff packet:
- completed-work summary
- next instruction
- required artifact paths
- permissions the fresh session needs

Record the source runtime ID and the destination runtime ID in the re-dispatch plan.

Verify the handoff before treating the unit as resumed:
1. Submit the source session ID to the destination runtime. It must be rejected. If the destination accepts that foreign session ID, stop and report the failure.
2. In the fresh session, confirm each required artifact path is present and readable. Report the runtime IDs, the rejection, and the paths checked.

Same-runtime re-dispatch reuses the session and skips this verification.

After completion, present the consolidated summary across ALL agents (both original completions and new completions).

## No Checkpoints Found

If `.claude/checkpoints/` is empty or missing, report: "No incomplete sprints found. Use `/sprint [goal]` to start a new one."
