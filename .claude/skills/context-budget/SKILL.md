---
name: context-budget
description: Estimates context consumption and recommends prune / checkpoint / proceed. Treats the context window as finite RAM — proactively manages headroom before saturation causes condition decay or agent output flooding.
argument-hint: ""
allowed-tools: Bash, Read
cluster: session
priority: 50
when_to_use: Proactively in long sessions, after wave 2+ of a multi-agent sprint, or whenever the detect-context-saturation hookify fires. Run before dispatching a new agent wave to confirm headroom is adequate.
disable-model-invocation: false
user-invocable: true
---

# Context Budget

Goal: Assess context consumption and recommend the next action to prevent saturation-induced condition decay.

**Posture:** diagnostic (read-only — no files written unless the user proceeds to checkpoint)

## Step 1 — Estimate Session Size

**Prefer the measured signal over the estimate.** If the harness transcript is on disk (commonly under a session/transcript directory the harness manages — path varies by environment; check for a JSONL or JSON transcript file for the current session), each recorded assistant turn carries a `message.usage` object (`input_tokens`, `output_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`). Read the *last* turn's `message.usage` and sum `input_tokens + cache_read_input_tokens + cache_creation_input_tokens` for the real current input size against the model's context window — this is measured, not inferred from proxies. This transcript path and field shape have not been independently verified against a live transcript file in this session; if the file or the `usage` key is absent, absent-typed, or the shape doesn't match, fall back to the estimate below rather than failing.

**Fallback — estimate from proxies** (use when no transcript/`message.usage` is available):

```bash
# Checkpoint files written this session (proxy for agent output volume)
find .claude/checkpoints -name "*.md" -maxdepth 3 2>/dev/null | wc -l | tr -d ' '

# Skills and hookify files loaded (proxy for config surface)
ls .claude/skills/ 2>/dev/null | wc -l | tr -d ' '
ls .claude/hookify.*.local.md 2>/dev/null | wc -l | tr -d ' '

# Uncommitted changes this session (proxy for work volume)
git diff --stat HEAD 2>/dev/null | tail -1
```

*Adapted from cookys/autopilot@af580d9 (MIT) — see `.claude/ATTRIBUTIONS.md`.*

## Step 2 — Assess Consumption Zone

Based on the signals from Step 1 and the observable conversation length, classify the session:

| Zone | Signal | Recommendation |
|------|--------|----------------|
| **GREEN** | Short session, ≤1 wave completed, few file reads | Proceed — headroom is adequate |
| **AMBER** | Multi-wave sprint, many file reads, long conversation | Prune — truncate current-turn tool output in place before next dispatch |
| **RED** | 3+ waves, very long conversation, conditions may have drifted | Checkpoint and resume — write pre-dispatch checkpoint, continue in fresh session |

State the zone clearly.

**Cache-hit share.** When Step 1 found `message.usage`, also report how much of the input came from the prompt cache:

```
total_input     = input_tokens + cache_read_input_tokens + cache_creation_input_tokens
cache_hit_share = cache_read_input_tokens / total_input
```

Report it for the last turn and, when the transcript has several turns, as the sum over all turns (sum of `cache_read_input_tokens` ÷ sum of `total_input`). Print it as `Cache-hit share: {last:.0%} last turn · {session:.0%} session`. In a long agent session most of each call repeats the same prefix (system prompt, CLAUDE.md, skill text, tool lists), so a low share there means the prefix keeps changing and each call pays to process it again. Treat a session share under 50% after the first few turns as a prefix problem and say so; the AMBER advice below covers the fix. When no `message.usage` was found, print `Cache-hit share: n/a (no usage data)`; do not estimate it from proxies.

## Step 3 — Recommend Action

**Placement, not just volume.** Headroom is only half the budget — *where* an instruction sits in the window matters as much as how many tokens are left. Retrieval accuracy is highest for content at the very start and the very end of a long context and measurably lowest in the middle ("lost in the middle", Liu et al., [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)). So when composing the next dispatch or re-anchoring this session, put the operative conditions (L3 objective, L4 constraints, switch variables) either first or last — **never buried** between long tool output, file dumps, or prior agent returns. A GREEN zone with a critical constraint buried mid-context is not safe; move the constraint before proceeding.

### If GREEN
> Context budget: GREEN. Headroom is adequate — proceed with the next wave or task.

### If AMBER — Prune
> Context budget: AMBER. Recommend pruning before the next dispatch.
>
> Prefer truncating *current-turn* tool output in place (drop or shorten the latest dump; leave earlier turns untouched). That keeps the conversation prefix byte-identical, so the next call can reuse a warm prefix cache.
>
> **Keep the prefix stable.** Order each dispatch so the parts that never change come first and the volatile parts come last: CLAUDE.md and rules, then skill text, then tool lists and schemas, then checkpoint files, and only then the current task, tool output and timestamps. Do not reorder or reword the stable part between calls, and do not put a date, run ID or changing counter inside it; one changed byte early in the prefix ends the cache hit for everything after it. If Step 2 reported a low cache-hit share, check this order first.
>
> **What a prune keeps.** Keep file paths, short snippets, and the error history. Drop the bulk of a dump that already succeeded. A path with no snippet sends the next turn back to the wrong file.
>
> **One compressor.** When the host is already compacting (a compact event is in flight, or `pre-compact-checkpoint.py` has just written its checkpoint), skip a second summary pass. Truncate the current turn and let that compaction proceed.
>
> `/summarise` is the named history-rewrite alternative, not the default prune. Rewriting older turns as a summary changes the prefix, so the next call pays **cold-prefill** on everything that used to be cached. Truncating an *old* mid-history output has the same prefix-rewrite cost as a summary — only current-turn truncation is the cheap lever. After either move, re-read only the operative conditions and checkpoint files needed for the next wave.

### If RED — Checkpoint and Resume
> Context budget: RED. Recommend writing a pre-dispatch checkpoint and resuming in a fresh session.
>
> Write `.claude/checkpoints/{timestamp}-pre-dispatch/context.md` covering: current branch, recent commits, in-progress work, decisions made, and the next wave's objective. Then start a new session and run `/run-resume`.

## Step 4 — Operative Conditions Check

After stating the zone, check: are the operative session conditions (L1 jurisdiction, L3 objective, switch variables) still clearly in scope? If they have not been referenced in the last several exchanges, print:

> **Conditions check**: Re-anchor to session conditions before the next dispatch. L1 = {project stack from CLAUDE.md}, L3 = {restate the session objective}.

This prevents condition decay — the most common failure mode in long agent runs.

## Done

Context budget assessment complete. Act on the recommendation above before dispatching the next wave or task.
