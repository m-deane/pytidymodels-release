Claude Code Skills
==================

The `pytidymodels-skills-standalone <https://github.com/m-deane/pytidymodels-skills-standalone>`_
repository is a set of Claude Code skills for py-tidymodels. A skill is a Markdown file that
Claude Code reads when your request matches it. It carries the real call signatures, the shape
of each result and the library's traps, so an agent writes py-tidymodels code from the library as
it is, not from what it remembers of R's tidymodels.

The textbook covers the skills in three chapters:

- Chapter 90, *The py-tidymodels skills repository*: what is in the repository and which checks
  gate a change.
- Chapter 96, *Using the py-tidymodels skills*: install, phrasing requests, reading gotchas,
  and five traps with the library's own output.
- Chapter 97, *How the skills are built and verified*: the pinned commit, the four checks, the
  skills-only rebuild of the library's notebooks, and the Bayesian triage of every gap it found.

Install
-------

Inside Claude Code:

.. code-block:: text

   /plugin marketplace add m-deane/pytidymodels-skills-standalone
   /plugin install pytidymodels-users@pytidymodels-skills
   /plugin install pytidymodels-developers@pytidymodels-skills

``pytidymodels-users`` (24 skills) covers fitting, resampling, tuning, forecasting, backtesting,
interpretation and reporting. ``pytidymodels-developers`` (4 skills) covers adding a model, an
engine, a recipe step or a metric to the library.

The skills were checked against one library commit, stored in the repository's ``PINNED_SHA``
file. Install that commit so that what the skills say matches what runs:

.. code-block:: bash

   pip install "py-tidymodels[timeseries,bayes,gam,mlflow,interpret,sensitivity,causal] @ git+https://github.com/m-deane/py-tidymodels2@4c363bfcbdc42830fb03f9659662d6c2eb9626b3"

A claim that holds only at that commit is marked "at 4c363bf" in the skill, with a note on HEAD.

Using the skills
----------------

You do not call a skill by name. Ask for an outcome and name your data, for example "a 7-day
forecast of ``y`` from ``x`` and ``z`` on this daily frame, with time series CV". Claude Code
matches the request against each skill's description and loads ``resampling`` and
``time-series-forecasting``. Their workflow steps tell the agent which calls to make, to keep the
test set sealed, and to run the script and show its output.

Each skill's Gotchas section lists traps in one line each:

.. code-block:: text

   wrong usage → correct usage (verified: how the claim was checked)

Use the left-hand sides as a review checklist for code an agent writes. For example, a
multi-step forecast needs a gap between training and the scored days. ``audit_resamples`` checks
for one:

.. code-block:: python

   import numpy as np
   import pandas as pd
   from py_rsample import time_series_cv, audit_resamples

   rng = np.random.default_rng(42)
   n = 120
   df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n, freq="D"),
                      "x": rng.normal(size=n), "z": rng.normal(size=n)})
   df["y"] = 10 + 2 * df["x"] + 0.5 * df["z"] + rng.normal(size=n)

   for lag in (0, 7):
       cv = time_series_cv(df, date_column="date", initial="60 days", assess="7 days",
                           skip="7 days", lag=lag, slice_limit=4)
       audit = audit_resamples(cv, date_column="date", target_horizon=7)
       print(f"lag={lag}: {len(cv)} splits, audit findings: {len(audit.findings)}")

.. code-block:: text

   lag=0: 4 splits, audit findings: 4
   lag=7: 4 splits, audit findings: 0

How they are verified
---------------------

Four checks run on every change: the skill format, the API surface (unknown names, keyword
arguments and written defaults), coverage of every package, model type, recipe step and workflow
method, and every example executed against the pinned library. On top of those, the library's
notebooks were rebuilt from the skills alone, 152 sections and 22 packages, in a sandbox that
cannot read the library source. Every gap an author hit was triaged between seven hypotheses, and
a skill was edited only when the evidence, including at least one executed check, put a
posterior of 0.75 or more on a skill fault. Rebuilt against the repaired skills, the same
sections reported 68 gaps instead of 220.

Library issues found
--------------------

Thirteen of the recorded gaps are library issues, and each has a documented workaround in the
skills. Two that change results without an error:

- ``y ~ . - z`` keeps ``z`` when the frame also has a datetime column. Name the predictors
  (``y ~ x``) or drop the column from the frame before fitting.
- ``panel_reg(random_effects="intercept")`` with ``fit_global`` can raise
  ``LinAlgError('Singular matrix')`` when groups are hard to tell apart. Whether it does depends
  on the OpenBLAS kernel. Put the group in the formula (``y ~ x + store`` with ``linear_reg``),
  or pass ``panel_reg(intercept=False)``.

The repository's ``.claude/reviews/skills-notebooks/gaps.json`` lists every gap with its
diagnosis and resolution.
