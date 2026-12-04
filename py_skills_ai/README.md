# py_skills_ai

This package is part of py-tidymodels. It is not `m-deane/pytidymodels-skills-standalone`.

It ships five skills, two workflows and three hooks, plus the eval cases that run in process on synthetic frames.

Run the cases with:

```bash
python -m py_skills_ai.evals
```

The runner exits 0 when every case passes. It does not open a network connection and it does not read a credential.
