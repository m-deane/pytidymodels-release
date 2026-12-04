---
name: detect-give-prompt
enabled: true
event: prompt
conditions:
  - field: user_prompt
    operator: regex_match
    pattern: (?:give\s+me\s+a\s+prompt|generate\s+(me\s+)?a\s+prompt|write\s+(me\s+)?a\s+prompt|create\s+(me\s+)?a\s+prompt)(?!.*(?:\band\s+(?:run|execute|apply|use)\s+it|\bthen\s+(?:run|execute)|bayesian.{0,60}evo|evo[- ]?prompt))
action: warn
---

Invoking `/generate-prompt`. The user asked only to generate a prompt. Do not execute the described task, do not invoke `/sprint`, and do not bounce to `/run-prompt-scaffold` (that skill emits a skeleton plus section guidance; this path fills one copy-paste prompt).

The generated prompt must incorporate the prompting-template always-sections even though the user did not name them: Risk Tier first (tag + Tier A/B/C + execution mode + irreversible flag), Role with a posture label, Objective as an observable definition of done, Context/stack, grounding facts, ≥2 switch variables from CLAUDE.md Critical Patterns, hard constraints, numbered success criteria, tool-grounded verification commands, ≥1 example, deliverables. Choose execution mode with C-1: parallel work is `/sprint`, not `/launch-agent-team`; sequential multi-phase is `/run-workflow-orchestrator` or `/compose`, not parallel agents. If the task is itself "launch an agent team", still generate only — emit a multi-agent dispatch prompt whose runner instruction is `/sprint`.

Output the prompt as a single copyable fenced block.
