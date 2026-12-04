# Completion probe log — ultrareview closeout wave

## Bayes stack
- numpy 1.26.4
- pymc 5.25.1
- pytensor 2.31.7
- arviz 0.23.4

## Tests
- `tests/test_bayes/ -m "not slow"` → 19 passed
- `test_pymc_dynamic_reg.py` → 9 passed
- `test_pymc_update.py` → 8 passed
- `test_pymc_hierarchical_update.py` → 6 passed
- `test_pymc_poisson_logistic_update.py` → 8 passed
- e2e `40_dynamic_reg_preem.json` → PASS (EXIT 0)

## CI
- `[bayes]` extras capped for numpy 1.x
- `test-bayes` installs python3-dev, runs on PRs, hard-fails
