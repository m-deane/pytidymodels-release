# Skill Router

Reference for skill disambiguation when multiple skills could match or no hookify rule fires.

> **Executing a task once it is routed?** See `.claude/manuals/INDEX.md` — tool-grounded
> operational runbooks (preconditions, if/then decision procedures, runnable verification gates,
> escalation criteria) that make each domain's tasks reproducible to Fable-level accuracy. The
> manuals' routing table mirrors the intent clusters below.

## Intent Clusters

| Cluster | Core skills | Discriminating signals | Negative signals (NOT this cluster) |
|---------|------------|----------------------|-------------------------------------|
| build | run-spec-first, run-tdd-feature, full-project, run-eval-harness, mcp-builder, run-generate-tests, refactor-code, run-project-rails, run-layer2-handoff, run-voice-dna | "implement", "create", "add feature", "build", "write code for", "project rails", "scaffold a new project", "productionise this POC" | "review", "check", "audit" |
| review | code-review, architecture-review, security-scan, review-schema-changes, red-team, hallucination-check, rubric-eval, run-prompt-critique-rewrite, parity-audit, run-corpus-vs-claude-template (claude-template only — not synced) | "review", "check", "audit", "evaluate", "is this safe", "feature parity", "corpus vs template" | "implement", "build", "create" |
| debug | debug-test-failure, verify-implementation, explain-code, profiling | "fix", "failing", "broken", "error", "debug", "why isn't", "slow", "latency", "memory growth" | "implement new", "add feature" |
| orchestrate | sprint, launch-agent-team, run-resume, retry, run-qa-iterate, goal-gate, compose, evidence-injection-template, generate-workflow-prompt | "sprint", "agents", "parallel", "orchestrate", "recipe", "evidence injection template", "pre-fill the conditions block before dispatch", "cost-effective workflow", "haiku subagents" | single-file changes |
| prompt-eng | generate-prompt, generate-prompt-all (claude-template only — experimental, not synced), run-prompt-all (claude-template only — experimental, not synced), generate-agent-prompt, evo-review, run-stability-test, run-prompt-ab-test, marginal-evidence-audit, run-condition-audit, run-version-prompt, run-eval-runner, run-evalkit, run-extrinsic-eval (claude-template only — not synced), condition-budget-auditor, skill-regression-test, run-trace-to-regression (claude-template only — not synced) | "prompt", "skill", "stability", "regression", "version", "snapshot", "promote", "eval across the dataset", "evalkit", "mlflow", "condition budget", "over-specified conditions", "regression test this skill", "failed trace into a regression input" | "implement", "deploy" |
| session | session-start, session-conditioner, checkpoint-gate, synthesis-validator, calibration-retrospective, context-budget, summarise, run-whats-left, run-todo | "start", "status", "summarise", "what's left", "checkpoint", "bayesian", "condition the session", "switch variables" | implementation requests |
| ship | commit, create-pr, release, housekeeping, branch-consolidation, dependency-update, huggingface-deploy | "commit", "push", "release", "deploy", "sync", "PR" | "implement", "review" |
| reason | clarify, run-reverse-prompt, run-debate, run-steelman, run-ultra-think, run-success-criteria, run-bias-check, run-balanced-research, run-ask-me-questions, run-ask-me-questions-bayesian, run-ask-me-questions-evoprompt, run-ask-me-questions-gepa, run-ask-me-questions-all (claude-template only — not synced) | "clarify", "think deeply", "debate", "steelman", "argue for", "what am I missing", "check my bias", "balanced view", "ask me questions first", "full interview", "grill me", "belief-updating interview", "evolve the question set", "pareto-select the next question" | direct implementation requests |
| ui-ux | ui-ux (dispatcher → 16 sub-skills) | "animate", "animation", "motion", "transition", "UI polish", "UX", "design review", "dashboard", "make it feel native", "toast/Sonner", "Swift", "prototype variants", "stress-test the UI" | "code review of logic", "schema", "deploy" |

## Overlap Resolution

When two skills match, use this tiebreaker:

| Prompt pattern | Winner | Loser | Why |
|---------------|--------|-------|-----|
| "launch agents" / "run agents in parallel" | sprint | launch-agent-team | sprint has checkpoint persistence; prefer it for any multi-agent work |
| "give me a prompt to…" / "generate a prompt to…" | generate-prompt | sprint, launch-agent-team, generate-agent-prompt | generate-only convention: emit a filled prompt, never dispatch. Multi-agent wording still generates; the emitted execution mode is `/sprint` (C-1). `generate-agent-prompt` only when the user asked for scoped sub-prompts without the generate-only phrase |
| "orchestrate agents" / "multi-phase parallel agents" | sprint | run-workflow-orchestrator | sprint checkpoints parallel agents; run-workflow-orchestrator is a sequential multi-phase workflow (`disable-model-invocation: true`). Not a greenfield one-shot — that is `/full-project` |
| "review this code" / "check this PR" | code-review (project) | code-review:code-review (plugin) | project skill has project-specific context |
| "run it" / "go ahead" / "proceed" | run-proceed | run-prompt | run-proceed is the conversational convention; run-prompt is for generated prompts |
| "check the checkpoints" / "agents done?" | checkpoint-gate | synthesis-validator | checkpoint-gate is the precondition; run it first, then synthesis-validator |
| "generate a prompt to..." | generate-prompt | generate-agent-prompt | generate-agent-prompt is only for multi-agent dispatch prompts |
| "prompt based on bayesian and evoprompt principles" / "evo-prompt review" / "evolutionary search over change sets" | evo-review | generate-prompt, goal-gate | evo-review runs both layers (priors + fitness-ranked evolutionary selection) and verifies the output contract; generate-prompt is generic, goal-gate is session conditioning only |
| "implement the survivors" / "build the change set" / "now do the review's findings" | run-spec-first | evo-review (in-session Step 5), sprint | a completed review's survivors go through the Step 5a spec and a human approval gate before dispatch; `/sprint` directly bypasses the only guard against implementing a false premise |
| "gepa" / "evolve this prompt" / "EA over prompts" / "multi-gen EA" | gepa | evo-review, run-prompt-critique-rewrite | `/gepa` evolves *prompt wording* (or `--workflow` answers to one task); `/evo-review` evolves change sets inside a review; `/run-prompt-critique-rewrite --optimize` is the critique-then-same-selector path |
| "run evalkit" / "log this eval to mlflow" / "deepeval faithfulness" | run-evalkit | run-eval-runner | `/run-evalkit` logs KEY/TRAP/Jaccard (+ optional DeepEval) to MLflow; `/run-eval-runner` still wins for a stability+rubric+faithfulness **scorecard** |
| "review the architecture" / "evaluate design" | architecture-review | code-review | architecture-review evaluates system-level design; code-review is file-level |
| "implement with TDD" / "test first" | run-tdd-feature | run-generate-tests | run-tdd-feature is the full workflow; run-generate-tests is test-only |
| "spec for this new project" / "set up project docs before coding" | run-project-rails | run-spec-first | run-project-rails owns the project-level day-0 scaffold (blueprint, timeline, AGENTS.md); run-spec-first owns single-feature specs inside an already-tracked project |
| "what's next on the timeline" / "next unchecked item" | run-project-rails | run-whats-left | when `docs/PRODUCT_TIMELINE.md` exists it is the authoritative tracker; run-whats-left derives from git state and plan files |
| "productionise this POC" / "promote throwaway" / "layer 2 handoff" | compose (layer2-productionise) / run-layer2-handoff | feature-development, run-tdd-feature | ingest a labelled spike first; feature-development already has a spec |
| "autopilot" / "full auto" / "unattended" / "just do it, don't ask" | full-project or goal-gate with `autonomy-level=autonomous`; or `/run-autopilot` when the user types it | any external skill named `autopilot` | `autopilot` is a reserved **mode word** (autonomy override), never a skill name. It suppresses questions, never the push/PR/delete reversibility gate (`.claude/skills/run-prompt-scaffold/SKILL.md:52`). External scaffolds that ship an `autopilot` skill invert this meaning. `/run-autopilot` is this repo's explicit entry point for the mode word, not an inversion: it runs only when typed, keeps the same floor (no push to a default branch, no force-push, delete, database write, external side effect, secret or merge), and commits, pushes a branch or opens a PR only for classes passed in `--allow` |
| "L3" / "L4" / "L5" / "L6" as an autonomy or delegation level | run-condition-audit (Conditions layers) | any autonomy-level reading | `L1`–`L6` in this scaffold are the six Conditions layers graded by `run-condition-audit`; they are never delegation tiers. For autonomy, name the `autonomy-level` switch value instead |
| "slow" / "latency" / "CPU spike" / "memory growth" / "profile this" | profiling | debug-test-failure | profiling is a performance investigation (tools → logs → code); debug-test-failure is a correctness failure. "failing / error / broken" stays with debug-test-failure |
| "write an article" / "draft a report" / "rewrite the README" / "slide deck" / "PR description" | the authoring skill **and** run-voice-dna | nothing: run-voice-dna layers on top | `run-voice-dna` never replaces the skill that authors content; it adds the voice rules and the `voice-lint.py` gate to that skill's output. `detect-human-facing-output` is a guardrail, so it co-fires with the router rule |
| "which skill should I use" / "what skill handles this" | run-router-skill | run-autoprompt | `run-autoprompt` classifies only bayesian-vs-deterministic *meta-prompt* requests and dispatches into that lineage; `run-router-skill` is general-purpose across every skill in this scaffold and reads `router.md` + `.claude/recipes/*.yml` at runtime rather than owning a lineage itself |
| "run a retro" / "retrospective on this session or work" | run-retro | calibration-retrospective | `calibration-retrospective` only judges whether a sprint's Conditions-block entries were load-bearing; `run-retro` is a general what-worked/what-didn't retrospective for any completed work, with an optional append to `.claude/lessons.md` |
| "ask me questions" with no framing named | run-ask-me-questions | the 3 variants below | the base skill is the default; a variant only wins when its specific framing word appears |
| "grill me" / "--grill" | run-ask-me-questions | the 3 variants below | one question per turn with a labelled suggestion, stop at a plan; `--grill` on a variant still follows the base skill and skips that variant's selector |
| "turn this failed trace into a regression input" | run-trace-to-regression (claude-template only — not synced) | skill-regression-test, debug-test-failure | authors one input after a deterministic oracle and a human yes; the regression skill runs an existing library; debug-test-failure fixes a red project test |
| "ask me questions, bayesian framing" / "belief-updating interview" | run-ask-me-questions-bayesian | run-ask-me-questions | selects the next question by which answer would most change the current L1-L6 working assumption |
| "ask me questions, evoprompt framing" / "evolve the question set" | run-ask-me-questions-evoprompt | run-ask-me-questions | maintains and evolves a population of candidate question SETS across rounds, scored by coverage minus redundancy minus burden |
| "ask me questions, gepa framing" / "pareto-select the next question" | run-ask-me-questions-gepa | run-ask-me-questions | drafts a batch of candidate next-questions and keeps the one(s) best on informativeness vs. burden — gepa-ea.py's selection spirit applied to questions |
| "ask me questions, all framings" / "-all interview" | run-ask-me-questions-all | run-ask-me-questions, the 3 variants above | composes all three selectors (Bayesian layer pick, GEPA question pick, EvoPrompt carried pool) plus a deterministic round log; recommended answer on every question; earlier session messages count as answered |
| "/generate-prompt-all" / "prompt with all four principles and an interview first" | generate-prompt-all | generate-prompt, evo-review, gepa | interview first, then 3 candidates evolved and Pareto-selected, mechanical structure gate; generate only. Experimental: plain generate-prompt stays the default until the extrinsic eval decides |
| "/run-prompt-all" / "run it with the -all checks" | run-prompt-all | run-prompt | priors per criterion, PASS/FAIL from exit codes, one reflective fix; plain "run the prompt" stays run-prompt |
| "review the animations" / "review the motion" | ui-ux | code-review | Motion review belongs to the ui-ux dispatcher, which reads review-animations. Kits under `assets/dashboard-design-kit/`, `assets/cinematic-web-kit/`, `assets/cinematic-web-kit-v2/`, and `assets/mobile-touch-kit/` are assets only. |
| "break this UI with worst-case data" / "stress-test the UI" | ui-ux | webapp-testing | Worst-case data belongs to break-ui inside ui-ux. The same kits are assets, not skills: `assets/dashboard-design-kit/`, `assets/cinematic-web-kit/`, `assets/cinematic-web-kit-v2/`, `assets/mobile-touch-kit/`. |
| "design a dashboard" / "UI design" / "make this feel native" | ui-ux | ui-ux-designer (agent) | Dashboard and UI design route through the ui-ux skill. The kits in `assets/dashboard-design-kit/`, `assets/cinematic-web-kit/`, `assets/cinematic-web-kit-v2/`, and `assets/mobile-touch-kit/` stay assets. |

## Adjacent Skill Suggestions

After routing a prompt to a skill — or answering a request that a skill would have handled —
name the adjacent skills the user did not ask for, each with **one sentence saying why it is
relevant to this specific prompt**. The scaffold ships 111 skills; the failure mode is not
mis-routing, it is a user who never learns that the right skill exists.

**Form: ask in the chat, as numbered options.** Not `AskUserQuestion` — that opens a modal
picker which blocks the turn, and a suggestion is not worth blocking on. Write the offer as the
**last thing in the reply**, after the answer is complete, in this exact shape:

    **Next step?** Reply with a number, or ignore this.
    1. `/skill-name` — {why it applies to *this* request, one sentence}.
    2. `/skill-name` — {why it applies to *this* request, one sentence}.
    3. none — carry on.

Rules on the block itself:

- **Last in the reply, always.** Never mid-answer, never before the deliverable it follows.
- **`none` is always the final numbered option**, so declining costs one keystroke.
- **Numbers are the contract.** A bare `1` or `2` in the next turn invokes that skill; a bare `3`
  (or `none`) means stop offering these. Treat any other reply as a normal prompt that silently
  declines — do not re-ask.
- **No preamble.** No "you might also want to…", no explaining that suggestions exist.

**When to offer vs. when to stay quiet.** Offer when the turn *hands something over* — a
deliverable is done, a gate set has run, a question is answered. Stay quiet mid-task. A chat
block does not interrupt the way a modal does, but it still costs the reader attention, and an
offer attached to unfinished work is noise.

**Where candidates come from**, in priority order. Stop at three:

| Source | Why it earns a suggestion |
|--------|---------------------------|
| The routed skill's own cluster row above | Same intent, different posture — the user may have wanted the neighbour |
| The losing side of an Overlap Resolution row | The tiebreaker went one way; say what the other way would have given them |
| A Recipe Index chain containing the routed skill | Names the step before or after, so a one-off becomes a pipeline |
| A Dark Skill Trigger the prompt nearly matched | Dark skills have no Layer-1 rule and are otherwise invisible |

**One exemption to a cluster's negative signals.** A *completed* `/evo-review` is exempt from the
`prompt-eng` row's `"implement"` negative signal (line 18): the review has already run, so
`/run-spec-first` and `/sprint` are its successors rather than a mis-route. Without this the block
can never offer the handoff the `evo-review-to-implementation` recipe exists to chain. The
exemption is for a review that has produced a §2, not for a prompt that merely mentions one.

**Caps and suppression** — these are what keep the block from becoming noise:

- **Maximum three.** Fewer is correct when fewer are genuinely relevant; zero is a valid answer.
- **Never pad.** A skill you cannot justify in one concrete sentence about *this* prompt does not
  get listed. "You might also like `/summarise`" is padding; "`/summarise` — this sprint's four
  checkpoints exceed the wave-2 context budget" is a suggestion.
- **Never repeat within a session.** Suggest a given skill once; a user who declined it once has
  answered.
- **Suppress on trivia.** A single factual question, a one-line edit, or a direct answer gets no
  block.
- **Under `autonomy-level: autonomous`, fire option 1 rather than waiting.** Autopilot is a
  standing instruction to keep moving, so print the block *and* immediately execute the
  highest-ranked option that clears the reversibility gate, naming it in one line: "Autopilot:
  firing 1 (`/skill`)." The block still prints — the user sees what was not chosen and can
  redirect on the next turn. At `assisted` or `supervised`, nothing fires; wait for a number.
- **Every auto-fire carries a re-anchor.** Emit these three, together, immediately before the
  fired skill runs — never the fire alone:

      **Autopilot re-anchor**
      - Objective (L3): {the observable end state this fire serves, one sentence}
      - Switch variables: {var: value (`user-stated {date}` | `assumed default`) | ...}
      - Success criteria: {2-4 numbered, measurable, tool-checkable — how this fire is judged done}

  The reason is positional, not ceremonial. An auto-fire happens late in a long window, and
  retrieval accuracy is lowest in the middle of a long context ("lost in the middle", Liu et al.,
  [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)) — so a skill fired at turn 40 inherits
  conditions that decayed thirty turns ago unless they are restated at the end, where retrieval
  is strongest. Read the values from `CLAUDE.md` §Critical Patterns and the session's recorded
  conditions; never restate them from memory, and carry the provenance tag so an assumed default
  is visibly not a user decision.
- **An unstateable re-anchor cancels the fire.** If the objective, the switch variables, or the
  success criteria cannot be written concretely from what is on disk and in session, do not
  auto-fire — print the block and wait. Autopilot firing into an undefined objective is the
  failure this whole mechanism exists to prevent, and "keep moving" is not a licence to move
  without one.
- **Auto-fire never chains.** One per turn: the skill you auto-fire may print its own block, but
  that block waits for a human even under autopilot. Otherwise autopilot walks the router
  indefinitely on a single prompt. A skill already auto-fired is not offered again this session.
- **An option that trips the reversibility gate is never auto-fired**, at any autonomy level. It
  stays a numbered option needing an explicit reply. If option 1 pushes, opens a PR, deletes, or
  calls an external API, autopilot skips to option 2; if nothing clears the gate, nothing fires.
- **A number does not dissolve the reversibility gate.** If the chosen skill pushes, opens a PR,
  deletes, or calls an external API, state what is about to happen in one sentence and get a yes
  first. Replying `1` to `/safe-push` is not consent to push — and neither is autopilot.
- **Rank for the auto-fire.** Because option 1 is what autopilot executes, ordering is a decision,
  not a formatting choice: put the option that is most likely to be right *and* cheapest to undo
  first. A costly-but-plausible skill belongs at 2, where a human has to choose it.
- **Never offer twice.** One block per turn, and a skill already declined does not come back. A
  reply of `3` / `none`, or a next prompt that simply ignores the block, both end it — the next
  turn stays quiet unless genuinely new candidates appear.

**Worked example.** Prompt: *"the release script keeps failing on the worktree step"* → routes to
`debug-test-failure` (Layer 1, "failing"). Once the failure is diagnosed and handed back, the
reply ends with:

    **Next step?** Reply with a number, or ignore this.
    1. `/profiling` — if the step hangs rather than errors, this is a performance investigation,
       not a correctness failure.
    2. `/verify-implementation` — the debug-to-fix recipe puts this after the fix, to prove the
       failure is gone rather than intermittent.
    3. none — carry on.

`/release` is *not* offered: the user is already in it, so naming it teaches nothing. Had this
been mid-diagnosis rather than a handover, no block would appear at all.

## Dark Skill Triggers

Skills with no hookify rule — route manually when these phrases appear:

| Phrase pattern | Route to |
|---------------|----------|
| "document the architecture" / "generate arch docs" | create-architecture-documentation |
| "build an MCP server" / "create a tool server" | mcp-builder |
| "evaluate the prompt" / "score against rubric" | rubric-eval |
| "review this prompt" / "improve this prompt" | run-prompt-critique-rewrite |
| "run the eval" / "scaffold an eval suite" | run-eval-harness |
| "workflow for this" / "multi-phase task" | run-workflow-orchestrator (sequential; parallel agents → sprint; greenfield one-shot → full-project) |
| "am I being biased?" / "check my assumptions" / "bias check" | run-bias-check |
| "version this skill" / "snapshot this prompt" / "promote v2" / "roll back the skill" / "version history" | run-version-prompt |
| "evaluate this prompt across the dataset" / "score this summariser on all examples" / "dataset scorecard" | run-eval-runner (Layer-2 backstop — `detect-eval-runner` is the Layer-1 trigger) |
| "run evalkit" / "log this eval to mlflow" / "deepeval faithfulness" | run-evalkit (Layer-2 backstop — `detect-evalkit` is the Layer-1 trigger) |
| "remeasure manual parity" / "ACHIEVED aggregator" / "verify manuals structure" | manual-parity (claude-template only — not synced) |
| "does meta-prompting help" / "compare prompting styles" / "extrinsic eval" / "human-scored" / "baseline vs bayesian vs evoprompt" | run-extrinsic-eval (claude-template only — not synced) |
| "failed trace to a regression input" / "turn this failure into a regression case" | run-trace-to-regression (claude-template only — not synced) |
| "corpus vs template" / "newsletter audit against claude-template" / "improve generate-prompt from DDODS/Medium/IG" | run-corpus-vs-claude-template (claude-template only — not synced) |
| "generate API docs" / "document the endpoints" / "docs from the routers" | generate-api-documentation |
| "approve the spec" / "sign off before implementation" / "gate this phase" | run-phase-gate |
| "which skill should I use" / "what skill handles this" / "route this for me" (general-purpose, not just meta-prompt requests — that is `autoprompt`) | run-router-skill |
| "run a retro" / "retrospective on this session" / "retrospective on this work" (general-purpose; narrower Conditions-block-only focus is `calibration-retrospective`) | run-retro |
| "what sections should my prompt have" / "scaffold a prompt" / "what am I missing from my prompt" | run-prompt-scaffold |
| "update the docs" / "sync the docs with the code" | update-docs |
| "test the notebooks" / "validate notebooks" / "check notebooks still work" | validate-notebooks |
| "test the web app" / "check the frontend with Playwright" / "screenshot the browser" | webapp-testing |
| "bayesian prompting" / "apply bayesian principles" / "shift the posterior" / "reduce prior dominance" | goal-gate (Layer-2 backstop — `detect-bayesian-prompting` is the Layer-1 trigger) |
| "condition the session" / "condition the model on the project" / "set the switch variables" | session-conditioner (Layer-2 backstop — `detect-session-start-opportunity` is the Layer-1 trigger) |
| "run a calibration retrospective" / "did the conditions hold" | calibration-retrospective (Layer-2 backstop — `detect-post-sprint-complete` is the Layer-1 trigger) |
| "audit the switch variables" / "audit the conditions block" | run-condition-audit |
| "productionise this POC" / "promote throwaway" / "layer 2 handoff" | run-layer2-handoff (or `/compose layer2-productionise`) |
| "save a checkpoint" / "checkpoint before compact" / "resume from checkpoint" / "checkpoint then compact" | run-checkpoint-resume |
| "meta prompt" / "autoprompt" / "bayesian or deterministic prompt" / "route this prompt for me" | run-autoprompt |
| "bayesian x evoprompt" / "evo-prompt review" / "fitness function" / "culled ledger" | evo-review (Layer-2 backstop — `detect-evoprompt-review` is the Layer-1 trigger) |
| "gepa" / "evolve this prompt" / "EA over prompts" / "multi-gen EA" | gepa (Layer-2 backstop — `detect-gepa` is the Layer-1 trigger) |
| "restart the dev server" / "kill the server and relaunch" / "the app won't reload" | launch-app |
| "animate" / "add motion" / "animation" / "transition" | ui-ux |
| "UI polish" / "UX" / "design review" | ui-ux |
| "dashboard" / "design a dashboard" | ui-ux |
| "make it feel native" | ui-ux |
| "toast" / "Sonner" | ui-ux |
| "Swift" / "write Swift" | ui-ux |
| "prototype variants" | ui-ux |
| "stress-test the UI" / "try the worst case" | ui-ux |

## Recipe Index

Multi-skill chains — invoke via `/compose {recipe-name}`:

| Recipe | Chain | Trigger |
|--------|-------|---------|
| feature-development | run-spec-first -> run-phase-gate -> run-tdd-feature -> code-review -> verify-implementation | "full feature pipeline", "end-to-end feature" |
| layer2-productionise | run-layer2-handoff collect/validate/skeleton -> run-spec-first -> run-phase-gate -> run-tdd-feature -> optional run-eval-harness + run-evalkit -> code-review -> verify-implementation -> run-layer2-handoff gate | "productionise this POC", "promote throwaway", "layer 2 handoff" |
| skill-authoring | marginal-evidence-audit -> run-stability-test -> run-prompt-ab-test | "ship this skill", "prepare skill for sync" |
| post-sprint | checkpoint-gate -> hallucination-check -> synthesis-validator | "validate sprint results", "post-sprint checks" |
| debug-to-fix | debug-test-failure -> run-generate-tests -> verify-implementation | "fix and verify", "debug to green" |
| prompt-engineering | generate-prompt -> run-prompt-critique-rewrite -> run-stability-test | "create and test a prompt" |
| bayesian-evo-review | goal-gate -> evo-review -> calibration-retrospective | "bayesian x evoprompt review with calibration", "evo review and resolve the priors" |
| evo-review-to-implementation | evo-review -> run-spec-first -> sprint -> post-sprint | "implement the evo-review survivors", "evo review then build it", "review to implementation handoff" |
| eval-summarisation | run-stability-test -> rubric-eval -> hallucination-check (--source) | "evaluate summarisation", "run summarisation eval", "test summarisation quality" (one email; for the whole dataset use the `/run-eval-runner` skill, which loops this recipe per example) |
| prompt-versioning | run-version-prompt create -> eval -> compare -> promote | "version this skill", "ship this skill change", "promote this prompt" |
| manual-parity-remeasure (claude-template only — not synced) | session-conditioner -> run-stability-test (K=5) -> hallucination-check --source -> rubric-eval -> manual-parity aggregate | "remeasure manual parity", "K=5 manual parity", "ACHIEVED aggregator" |
