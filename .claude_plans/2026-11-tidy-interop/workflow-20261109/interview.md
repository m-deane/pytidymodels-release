# Interview — Bayesian x GEPA x EvoPrompt workflow prompt for remaining review items
Depth: --standard (10 questions)
Redundancy pool (already known, not asked): review file .claude/reviews/2026-11-08-...md; steps 1-14 merged (#481-#504); remaining Medium A2-08, A3-04, A3-06, A1-02, A2-06; ~45 unchecked Low + confirmed Low A2-14, A6-12, A2-17, A1-12; session items CI runners, standalone py_tidysignals, chapter_sources_asof prose, .claude persistence; spec-first + falsifying ACs + independent verifier pattern; "generate a prompt" = generate only; lessons.md 2026-11-09 entries.
## Rounds
### Round 1 (3 Q)
- Scope: "Everything" — all 5 Medium + all ~49 Low fixed in code + session items (user-stated)
- Evo target: "Both" — EvoPrompt over change sets AND GEPA reflective mutation on brief wording (user-stated)
- Autonomy: "Push + PR, you merge" — PR per spec after independent verifier; design-level spec sign-off waits for user; no merges (user-stated)
### Round 2 (3 Q)
- Budget: waves of <=8 agents; Opus orchestrator+verifiers, Sonnet implementers+mutators; pop 4 x 2 gens per Medium; Low clusters 1 candidate + verifier; ~40-60 agents, gated between waves (user-stated)
- Design calls A1-02, A3-06, A2-06: evolve 2-3 ranked candidate designs with fitness/risk/falsified spec draft, stop for user's pick on these three only (user-stated)
- Persistence: copy specs, AC scripts, review, lessons.md, retrospective into .claude_plans/ and commit in own PR (user-stated)
### Round 3 (2 Q)
- Mirror: attach standalone repo, port py_signals changes (#484, #500, this run), run test_standalone_sync.py against real checkout, PR there (user-stated)
- CI: local gate parity — run the commands in .github/workflows/*.yml locally before each PR, results in PR body; one runner-diagnosis note (user-stated)
### Terminated: all layers answered (8/10 questions)
Verified after interview: m-deane/py-tidysignal exists (private, can_push); main = 6ce1dc14 (#505); .claude_plans/ is gitignored (.gitignore:64) but 72 files tracked via force-add.
Prompt written: .claude/checkpoints/20261109-140349/prompt.md
