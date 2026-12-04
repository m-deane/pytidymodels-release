# Tidy-interop review, 2026-11: working files

These are the working files from the 2026-11-08 review of `py_signals`, `py_backtest`, `py_optimize` and `py_sensitivity`, covering their tidy-principle fit and how they work together on the Gdist fair-value and signal use case, and from the fixes that followed it (#481–#505). The originals live under `.claude/`, which git ignores, so these copies keep them. They match the originals on 2026-11-09.

| Path | What it is |
|---|---|
| `reviews/2026-11-08-tidy-interop-signals-backtest-optimize-sensitivity.md` | The review: findings table, interop map, recommended next steps 1–14 |
| `specs/<slug>/spec.md`, `plan.md`, `ac/` | One spec per fix, with its acceptance scripts. Each script exited 1 on `main` before its fix landed. |
| `specs/run_ac.sh` | Runs a spec's acceptance scripts against a checkout and reports each real exit code: `specs/run_ac.sh <slug> <repo-root>`. It expects to sit next to the spec folders. |
| `lessons.md` | The prior and lessons ledger (`date \| prior \| claim \| verdict \| tag`) |
| `calibration-retrospective.md` | Which agent-brief conditions held in the step 11 and 12 sprint, and which ones failed |
| `workflow-20261109/` | The interview and generated prompt for the workflow that closes the remaining findings |

Paths inside these files point at `.claude/specs/...` and `.claude/reviews/...`, where the files were written. Read them as relative to this folder.
