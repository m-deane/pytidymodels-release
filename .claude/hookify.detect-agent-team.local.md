---
name: detect-agent-team
enabled: true
event: prompt
conditions:
  - field: user_prompt
    operator: regex_match
    pattern: (?<!prompt to )(?<!prompt for )(?:launch\s+(an?\s+)?agent\s+team|dispatch\s+parallel\s+agents|spin\s+up\s+agents|run\s+agents\s+in\s+parallel|parallel\s+agents|(launch|dispatch|start|run|spin\s+up|create|build)\s+(an?\s+)?agent\s+team)
action: warn
---

Invoking `/sprint` for parallel-agent work that needs checkpoint persistence. The overlap table in `router.md` picks `sprint` over `launch-agent-team` for "run agents in parallel" / "launch agents" because `/sprint` writes checkpoints. Before responding, invoke the `sprint` skill.

If the user asked to *generate* a prompt ("give me a prompt to launch…"), this rule does not fire — that is `/generate-prompt` (multi-agent shape, execution mode `/sprint`). Invoke `/launch-agent-team` only when the user asked for a dispatch *prompt* without the generate-only convention, or a one-shot team without a sprint id. Do not default to `/launch-agent-team` on the parallel-agents phrase.
