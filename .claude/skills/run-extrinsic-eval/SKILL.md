---
name: run-extrinsic-eval
description: Human-scored extrinsic evaluation of prompting STYLES — baseline vs deterministic vs bayesian vs evoprompt. Each arm turns the same task into a prompt, the prompt is run, and a human blind-scores the resulting OUTPUT. Emits a registry-shaped scores.json that bootstrap-ci.py / posterior-improvement.py / pareto-report.py / desirability.py consume unmodified. Not a gate; never read by promotion_gate.py.
argument-hint: "[slug] [--tasks N] [--seed N]"
allowed-tools: Read, Write, Bash, Skill
cluster: prompt-eng
priority: 45
when_to_use: When the user wants to know whether meta-prompting actually helps — comparing prompting styles (no-meta-prompting baseline, /generate-prompt, /goal-gate+/session-conditioner, /evo-review, /gepa) by the quality of the FINAL OUTPUT on real tasks, scored by a human. Not for comparing two versions of one prompt (that is /run-prompt-ab-test) and not for scoring a prompt's own text (that is /run-stability-test, which cannot measure long free-form output).
disable-model-invocation: false
user-invocable: true
---

# Extrinsic evaluation of prompting styles

Goal: answer "does meta-prompting help, and which style helps most?" — a question
nothing else in this repo asks.

**Jurisdiction:** prompting-style comparison · extrinsic (output-level) evaluation ·
human scoring · blind + order-randomised · paired per-task design · registry-shaped
output consumed by the existing version statistics.

## Why this exists

Every other measurement here is **intrinsic and relative**: it scores a prompt
against another version of the same prompt. That leaves two holes.

1. **The instrument fails on meta-prompting output.** Root `CLAUDE.md` records
   `prompt-critique-rewrite` at token-Jaccard **0.3455 / 0.3117 / 0.3372** against an
   *unedited control* at **0.3773**. A number that lands on its own control is
   measuring the instrument. The prompt these skills emit is long free-form prose and
   is not measurable this way at any dataset size.
2. **Nothing has an un-meta-prompted arm.** So "is a generated prompt better than one
   you'd have written anyway?" has never been asked.

This skill fixes both by moving the measurement downstream: stop scoring the prompt,
score what the prompt **produces**.

It also breaks a circularity the repo already names. Today the model authors the
prompt, executes it, and judges the result — three layers of one prior.
`.claude/evals/summarise-email/CALIBRATION.md` flags exactly this and records **0/4**
of its own calibration boxes ticked. A human scorer cuts the judging layer. **Do not
substitute an LLM judge here** — that forfeits the only thing the design buys.

## Switch variables

| Variable | Default | Wrong value → consequence |
|---|---|---|
| `scoring-authority` | `human` | an LLM judge restores the self-reference this exists to break |
| `blinding` | `enforced` (checked by `verify-blind`) | the scorer rates the label, not the output |
| `baseline-arm` | present and fair | a strawman baseline makes every style look good and teaches nothing |
| `n-tasks` | ≥ 15 | below the boundary both `bootstrap-ci.py` and `posterior-improvement.py` flag, every interval comes back WIDE |

## The arms

`extrinsic-eval.py init` writes these five. Keep `baseline` first and never drop it.

| Arm | Style | How its prompt is produced |
|---|---|---|
| `baseline` | none | State the task plainly. No meta-prompting skill. **Control.** |
| `deterministic` | deterministic | `/generate-prompt` (or `/run-prompt-scaffold`) — fixed recipe, no elicitation |
| `bayesian` | bayesian | `/goal-gate` → `/session-conditioner` — switch variables + L3 objective seeded, conditioned prompt runs |
| `evoprompt-review` | evoprompt | `/evo-review` — priors with credences, graded evidence, evolutionary search over change sets |
| `evoprompt-gepa` | evoprompt | `/gepa` — Genetic-Pareto search over prompt wording, winner via `gepa-ea.py` |

The bayesian/deterministic split mirrors `/run-autoprompt` Step 0, which classifies a
request into those two lineages. Read that skill before editing the arm list so the
two definitions do not drift.

## Step 1 — Scaffold and author the tasks

```bash
python3 .claude/scripts/extrinsic-eval.py init --slug {slug} --tasks 15
```

Then **author each task's `brief`** in `.claude/evals/extrinsic/{slug}/manifest.json`.
This is the irreducibly-human part, exactly as `/run-eval-harness` Step 4 says of dataset
golds: a generated task set inherits one author's blind spots and the arms then compete
on a distribution nobody uses.

Pick tasks that resemble the user's real work. Results generalise **only** to the
distribution chosen — say so when reporting.

## Step 2 — Produce one output per arm per task

```bash
python3 .claude/scripts/extrinsic-eval.py plan --slug {slug}
```

For each row: take the task brief, produce a prompt **in that arm's style** (table
above), run that prompt, and save **only the final output** to the stated path. Do not
save the prompt into the output file — the scorer must not be able to infer the arm.

Run arms in a fixed order per task but produce each output in an isolated context, so
one arm's reasoning cannot leak into the next.

## Step 3 — Build the blind sheet and check it

```bash
python3 .claude/scripts/extrinsic-eval.py sheet --slug {slug} --seed {n}
python3 .claude/scripts/extrinsic-eval.py verify-blind --slug {slug}
```

`sheet` refuses while any output is missing — otherwise blinding would be decided by
which files happen to exist. It writes opaque per-task labels in a seed-derived order
that **varies per task**, so no column is consistently one arm.

`verify-blind` greps the human-facing files for every arm name and style and fails on
a leak, and fails if arm order is identical across tasks. Run it before handing the
sheet to anyone. Do not open `key.json` until scoring is done.

## Step 4 — Human scoring

The scorer reads `scoring/sheet.md`, scores each label 0.0–1.0 per criterion in
`scoring/sheet.csv`, and never sees which arm is which.

Criteria score the **output**: `correctness` (0.35), `completeness` (0.25),
`actionability` (0.25), `efficiency` (0.15).

**One rater gives no inter-rater agreement measure** — you cannot distinguish
consistent from correct. Cheapest mitigation: a second rater on a random subset,
then report agreement alongside the result. `CALIBRATION.md` targets **κ ≥ 0.75**
for judge–human agreement; borrow that bar for rater–rater agreement here.

## Step 5 — Ingest, emit, and read the statistics

```bash
python3 .claude/scripts/extrinsic-eval.py ingest --slug {slug}
python3 .claude/scripts/extrinsic-eval.py emit   --slug {slug}
```

`ingest` refuses blank or out-of-range cells — a partly scored sheet compares arms on
different evidence. `emit` refuses unequal arm coverage, which the paired statistics
require.

`emit` writes `.claude/evals/extrinsic/{slug}/scores.json` in the **registry shape**
(`versions` → arm → `per_example` → `{example, rubric}`), so these run unmodified:

```bash
F=.claude/evals/extrinsic/{slug}/scores.json
python3 .claude/scripts/bootstrap-ci.py           $F --from baseline --to bayesian
python3 .claude/scripts/posterior-improvement.py  $F --from baseline --to evoprompt-review
python3 .claude/scripts/pareto-report.py          $F --from baseline --to deterministic
python3 .claude/scripts/desirability.py           $F
```

Compare **every style against `baseline` first**. Style-vs-style is the second
question; "does any of this beat writing the prompt yourself" is the first.

`desirability.py` ranks all arms at once and is non-compensatory — an arm that is
strong on three criteria and at the floor on one scores near zero, which is usually
the honest verdict for a prompting style that trades correctness for polish.

## Verification gate

- `python3 .claude/tests/test_extrinsic_eval.py` passes (17 tests, including a
  contract test that loads the emitted file with `posterior-improvement.py`'s own
  `load_per_example`)
- `verify-blind` exits 0 before any scoring happens
- every arm has scored every task (`emit` enforces it)
- n ≥ 15, or the WIDE-interval caveat is stated in the report

## What this cannot tell you

- **Absolute quality.** Same limit as every judged score here: valid for
  arm-vs-arm comparison, not for "this style is good".
- **Why** a style won. It measures effect, not mechanism.
- **Anything outside the chosen task distribution.**
- **Consistent vs correct**, with a single rater.
- It cannot run in CI, and it is **not a gate**. `promotion_gate.py` is frozen and
  does not read this.

## Scope boundaries

- Comparing two versions of ONE prompt → `/run-prompt-ab-test`
- Scoring one prompt's own output stability → `/run-stability-test`
- Sweeping a summarisation dataset for one prompt → `/run-eval-runner`
- Evolving prompt wording → `/gepa`; evolving change sets → `/evo-review`

This skill is **template-local** — deliberately not in `GENERIC_SKILLS`. It depends on
a human scorer and a task set authored for one codebase, neither of which travels.
