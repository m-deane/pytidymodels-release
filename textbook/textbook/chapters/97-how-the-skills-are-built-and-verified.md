# Chapter 187: How the skills are built and verified

A skill is only useful if what it says is true. Chapter 185 showed five traps the skills catch. This chapter explains how those claims were found, written down and checked, so you can judge how far to trust them, and so you can apply the same method to your own documentation. It covers four layers: the pinned commit, the static checks, the executed examples, and a loop that rebuilt the library's notebooks from the skills alone and used every gap it hit to repair them.

## Learning Objectives

- Explain why the skills are pinned to one library commit, and what "at 4c363bf" means in a skill
- Name the four checks and say what each catches and what it cannot
- Describe the skills-only notebook reproduction: the sandbox, the comparison with the original, and the audit
- Follow the Bayesian triage of a documentation gap from prior to decision, with the arithmetic
- Read the results honestly, including what remains open
- Recognise the failure modes the process itself hit, and how each was fixed

## The pin is the contract

The library changes every week. A skill that tracked HEAD would be right on the day it was written and wrong some time later, with no signal when. So every skill is written and checked against one commit, stored in `PINNED_SHA`: `4c363bf`. The repository's own rules follow from that:

- Never edit a skill to match HEAD. If a claim holds at the pin but not at HEAD, keep it, mark it "at 4c363bf" and add a one-line note on HEAD.
- Run every check with an interpreter that has the library installed at the pin.
- Before writing a signature, default or behaviour into a skill, run it.
- Moving the pin is a separate, deliberate change, and every check runs again after it.

The last rule is the one people skip, so it is worth a concrete case. `initial_split(df, prop=0.75, seed=3)` runs without complaint, so it looks right. Inspecting the signature shows why it is not.

```python
import inspect
from py_rsample import initial_split, time_series_cv

for f in (time_series_cv, initial_split):
    params = inspect.signature(f).parameters
    takes_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
    print(f"{f.__name__:<20} has seed: {'seed' in params!s:<6} accepts **kwargs: {takes_kwargs}")
```

```text
time_series_cv       has seed: False  accepts **kwargs: False
initial_time_split   has seed: False  accepts **kwargs: True
```

`initial_split` is `initial_time_split` under another name. It has no `seed` parameter, but it accepts `**kwargs`, so the misspelt or meaningless keyword disappears. A wrong keyword to `time_series_cv` raises `TypeError` at once. The same keyword to `initial_split` is silently dropped. Checking names alone would pass this call. Only running it, or reading the signature, shows what it does.

## Four checks

The repository runs four checks on every change. Each catches something the others miss.

| Check | Script | Catches | Cannot catch |
|---|---|---|---|
| Format | `check_skill_format.py` | missing template sections, a `SKILL.md` over 500 lines, fewer than 3 evals, a skill missing from the marketplace | anything about the library |
| API surface | `check_api_surface.py --check-defaults` | unknown functions, unknown keyword arguments, private imports, wrong literal defaults in written signatures | wrong behaviour; keywords swallowed by `**kwargs` |
| Coverage | `coverage_matrix.py`, `check_item_coverage.py` | a package, model type, recipe step or workflow method that no skill names | whether what a skill says about it is right |
| Examples | `run_examples.py` | wrong behaviour: every `## Example` block and every `examples/*.py` runs against the pinned library | traps no example exercises |

At the time of writing, every check passes at the pin: 28 skills with no format problems, 2,361 calls checked with no unknown symbols or keywords, 275 written defaults checked with no mismatch, 333 of 333 required items covered, and 201 of 201 examples passing.

The examples carry most of the weight, because only they test behaviour. Each runs in a fresh temporary directory with `MPLBACKEND=Agg` and `PYTHONHASHSEED=0`, uses seeded synthetic data or a dataset shipped with scikit-learn or statsmodels, and prints values it computed. A line that demonstrates a wrong call on purpose is marked `# api-check: ignore`, so the surface check lets it through.

> **Note:** A passing example proves the claim on the machine that ran it. One skill claim depended on the BLAS kernel (Chapter 185, trap 5). Its example passed on one machine and failed on another until it was rewritten to run the check under both kernels.

## Rebuilding the library's notebooks from the skills alone

Static checks and examples test what the skills say. They do not test what the skills leave out. To find omissions, the repository asks an agent to rebuild real analyses using only the skills, and records every place it got stuck.

The material is the library's own notebooks. Each one is split into sections at its `##` headings, which gives 152 function-level sections across 16 packages, plus 22 package-level notebooks. For each section, an isolated `claude -p` run gets:

- a temporary project with the skills copied into `.claude/skills`,
- a `SOURCE.md` holding that section's cells and their recorded outputs, plus the earlier cells that define any name the section uses,
- the section's data files, if any,
- a prompt that says to use only what the skills document, never to read library source or introspect, to write `notebook.py`, `compare.json` and `GAPS.json`, and to run the notebook until it exits cleanly.

`GAPS.json` is the useful part. Each entry says where the author got stuck, what it needed, which skill should have had it, and whether the skill was missing something, unclear or wrong.

Three checks run on each result.

1. **Build.** The notebook is executed as a Jupyter notebook against the pinned library.
2. **Compare.** The author prints headline numbers as `METRIC name=value` lines and writes a regular expression that finds the same number in the original cell's output. The harness matches the two within a stated tolerance. A section whose source cells only raise errors or print warnings has nothing to compare, and is marked N/A rather than failed.
3. **Audit.** The transcript is scanned for reads of library source or site-packages, and for `help()`, `dir()` or `inspect`. A hit means the author looked behind the skills, and the run is discarded.

> **Important:** The audit earned its place. In the first round, four authors read the original notebooks straight from the library checkout or fetched them with `gh api`. Since then each author's project carries permission rules that deny reads of the library checkout, the installed library and site-packages, and deny `gh`, `curl`, `wget` and `git clone`. A probe run confirmed that every one of those routes is blocked.

## Triage: deciding what a gap means

A gap is a symptom. The same entry, "the skill doesn't say how to do X", can mean the skill is missing X, or that the skill has X and the author missed it. It can also mean the library is broken, the original notebook is broken, or the section was staged without a definition it needed. Only one of those calls for a skill edit. Editing on the wrong diagnosis makes the skills longer and no more correct.

```mermaid
flowchart LR
    G["Gap"] --> P["Prior from 137 earlier gaps"]
    P --> E["Analyst evidence with capped ratios"]
    E --> S["Script computes posterior"]
    S --> C{"Contested?"}
    C -- "yes" --> A2["Second analyst, pool evidence"]
    A2 --> S
    C -- "no" --> D{"Top posterior at least 0.75 and executed evidence?"}
    D -- "yes" --> ED["Edit the skill"]
    D -- "no" --> N["No edit"]
```

So each gap is triaged as a choice between seven hypotheses: `skill_missing`, `skill_wrong`, `author_missed`, `library_defect`, `source_broken`, `stale_at_pin` and `harness_context`. The procedure is Bayesian:

1. **Prior.** It depends on the kind of gap and comes from how 137 earlier gaps turned out. For a "missing" gap the prior on `skill_missing` is 0.50, on `author_missed` 0.18, and on `harness_context` 0.09.
2. **Evidence.** An analyst agent gathers evidence. Each piece bears on one hypothesis with a likelihood ratio, and is graded by how it was obtained. A ratio from reading text is capped at 4 (and floored at 0.25). A ratio from inference is capped at 2. Only evidence from running code at the pin may go further.
3. **Posterior.** The script computes it from the prior and the clamped ratios. The analyst does not report it, so the arithmetic can always be checked.
4. **Second opinion.** A contested item gets an independent second analyst. A contested item is one with no executed evidence, a top posterior below 0.75, or a top hypothesis of `skill_wrong` or `library_defect`. The second analyst does not see the first one's conclusion, and the two evidence lists are pooled.
5. **Decision.** A skill is edited only when the top posterior is at least 0.75, at least one piece of evidence was executed, and, for an edit, the analyst has stated the exact verified fact to write.

Here is one real gap from round 1. The author of a backtesting section reported that it could not tell which data and folds produced the original's results. The skill named in the gap had no such text, so the prior favours `skill_missing`. The code below recomputes the recorded posterior from the recorded evidence.

```python
HYPOTHESES = ["skill_missing", "skill_wrong", "author_missed", "library_defect",
              "source_broken", "stale_at_pin", "harness_context"]
PRIOR_MISSING = {"skill_missing": 0.50, "skill_wrong": 0.05, "author_missed": 0.18, "library_defect": 0.09,
                 "source_broken": 0.07, "stale_at_pin": 0.02, "harness_context": 0.09}
CAPS = {"executed": (1 / 50, 50), "read": (0.25, 4), "inferred": (0.5, 2)}


def posterior(prior, evidence):
    """Multiply each hypothesis by its clamped likelihood ratios, then normalise."""
    w = dict(prior)
    for grade, hypothesis, lr in evidence:
        lo, hi = CAPS[grade]
        w[hypothesis] *= min(max(lr, lo), hi)
    total = sum(w.values())
    return {h: w[h] / total for h in HYPOTHESES}


first = [("read", "harness_context", 4), ("read", "harness_context", 3),
         ("executed", "source_broken", 2.5), ("read", "skill_missing", 0.4)]
second = [("read", "harness_context", 4), ("executed", "harness_context", 3), ("read", "harness_context", 3),
          ("executed", "source_broken", 1.5), ("read", "skill_missing", 0.3)]

for label, ev in [("prior", []), ("first analyst", first), ("both analysts", first + second)]:
    p = posterior(PRIOR_MISSING, ev)
    top = max(p, key=p.get)
    print(f"{label:<14} top={top:<16} p={p[top]:.3f}  skill_missing={p['skill_missing']:.3f}")
```

```text
prior          top=skill_missing    p=0.500  skill_missing=0.500
first analyst  top=harness_context  p=0.602  skill_missing=0.111
both analysts  top=harness_context  p=0.983  skill_missing=0.002
```

The first analyst found that the round-1 `SOURCE.md` listed no setup cells for the section, while the current section definition lists nine. That is evidence that staging caused the gap and the skill did not. The analyst also ran the original's setup at the pin and found it produced no results at all, which is evidence the source was broken too. A posterior of 0.602 is below the threshold, so the item went to a second analyst. That analyst found that the round-2 author, given the full setup, did not report the gap again. Pooled, `harness_context` reached 0.983. The gap was closed as not reproducible, and no skill was edited for it.

![Horizontal bars for the seven hypotheses at three stages: prior, after the first analyst and after both analysts. skill_missing falls from 0.500 to 0.111 to 0.002. harness_context rises from 0.090 to 0.602 to 0.983 and crosses the dashed edit threshold at 0.75 only after the second analyst.](../images/ch97_triage_posterior.png)

Figure: the output of `posterior()` for the three evidence lists in the code above, across all seven hypotheses. Only the pooled evidence moves one hypothesis past the 0.75 threshold.

That is the point of the arithmetic. Without it, "the skill doesn't explain this" would have produced an edit that added text about one notebook's private setup to a skill used by everyone.

## Repair and verification

Items decided for an edit go to one repair agent per skill, so no two agents edit the same files. The repair agent runs each fact again before writing it, writes the gotcha in `wrong → right (verified: ...)` form, adds or cites an example that prints the fact, and runs that skill's checks.

Then two adversarial verifiers each try to refute the edit, through different lenses:

- **Behaviour.** Run every new or changed claim at the pin. Refute it if the pin disagrees, if it is true only at HEAD and not marked, or if it is worded more broadly than anything that was run.
- **Contract.** Check the repository's rules: the gotcha form, the 500-line limit, examples that print computed values and run in under 200 seconds, and every "verified:" citation pointing at an example that prints the fact.

A refuted edit goes back for a fix and is verified again, up to two times. A final critic then reads every record and every edit, looking for statuses the evidence does not support, claims that over-generalise, and open items that a sibling fix has since answered.

> **Tip:** Most refutations had one cause: a claim worded more broadly than the runs behind it. The skill said a decision tree's seed "only breaks ties", from comparing three training-row predictions. On new rows, seeds 1 and 2 gave different trees. The rule added to every repair prompt is to name the models, engines and data a claim was run on, and to never write "all", "every" or "only" without having run every case.

## Results

Three triage batches covered every gap the reproductions reported. The skills were repaired after round 1, and then 113 sections with a gap, a failed comparison or an audit hit were rebuilt from scratch against the repaired skills.

| | Round 1 | Round 2 (re-authored sections) |
|---|---|---|
| Sections | 152 | 113 |
| Gaps reported | 220 | 68 |
| Sections with no gap | n/a | 73 |
| Audit hits | 6 sections | 0 |
| Author cost | $75.31 | $66.03 |

Across both rounds, 415 gaps were recorded and triaged. Of those, 23 said a skill was wrong, 163 that something was missing, and 229 that something was unclear.

| Outcome | Count |
|---|---|
| Fixed in a skill | 285 |
| Not reproducible (staging, a broken original, or already documented) | 104 |
| Library issue (a workaround is documented; the fix belongs in the library) | 13 |
| Open (evidence below the threshold) | 13 |

At the best round for each notebook, 146 of the 174 notebooks match their original's headline numbers. Twenty-seven have nothing to compare: 22 sections whose source cells raise errors or print no numbers at the pin, and 5 packages with no library notebook. One matches 3 of 4 values; its fourth expression looks for a line the original never prints.

The repository keeps every record. `gaps.json` holds the 415 gaps with their hypothesis, posterior and resolution. Each triage batch's full output, including every piece of evidence, is in `.claude/checkpoints/`. The repository's documentation site publishes the notebooks with their comparison tables.

## What the process got wrong, and the fixes

The process found faults in itself as well as in the skills. Each one changed the harness.

| Failure | Symptom | Fix |
|---|---|---|
| Missing setup context | Authors reported names like `FORMULA_NESTED` as undefined; they were defined in an earlier section | `SOURCE.md` now includes every earlier cell that defines a name the section uses |
| Non-deterministic splitter | That dependency walk iterated a Python set, so its result varied with `PYTHONHASHSEED` | The walk is ordered and the check is stable |
| False comparison failures | A version number in a warning path (`python3.12`) counted as a printed result | Warning lines and outputs that start with an error are ignored |
| Reading behind the skills | Four authors read the original notebooks from disk or GitHub | Permission deny rules in every author project |
| Over-general repairs | Verifiers kept refuting claims worded beyond their evidence | The scope rule in every repair prompt, and a second fix loop |
| Machine-dependent facts | An example's failure count changed between machines | Examples that depend on numerics run under both BLAS kernels |

## Summary

- The skills are checked at one commit, `4c363bf`. A fact true only there is marked "at 4c363bf" with a note on HEAD.
- Four checks: format, API surface with defaults, coverage, and executed examples. Only the examples test behaviour, and only on the machine that runs them.
- The library's notebooks were rebuilt from the skills alone, 152 sections and 22 packages, in a sandbox. Each run was compared with the original's numbers and audited for reads behind the skills.
- Each gap was triaged between seven hypotheses with a computed posterior. Edits were made only at a posterior of at least 0.75 with executed evidence, and every edit was verified adversarially.
- Rebuilt against the repaired skills, the same sections reported 68 gaps instead of 220. Of 415 gaps recorded, 285 were fixed, 104 were not reproducible, 13 are library issues and 13 remain open.

## Exercises

1. Run the posterior function above with only the second analyst's evidence. Which hypothesis leads, and does it clear 0.75?
2. Change the read-evidence cap from 4 to 10 and recompute the first analyst's posterior. Would the item have skipped the second opinion? What does that say about why the caps exist?
3. Pick a gotcha from any skill and find the example it cites. Does the example print the fact, or only something near it?
4. Find a function in `py_rsample` or `py_parsnip` that accepts `**kwargs`. Write a call with a misspelt keyword, and check whether it raises.
5. Design one more check for the table of failure modes: a symptom the current process would miss, and how you would detect it.

## Related: evals that ship with the library

The verification described here lives in the standalone repository. The library carries a smaller, runnable set: 20 in-process cases for `py_skills_ai` and 13 offline tool-use questions for `py_mcp`, both run with real output in [Chapter 93](162-evals-and-gen-ai-integration.md) and [Chapter 87](159-driving-the-server-in-process.md). Neither measures whether a skill improves a model's answers.
