| item | status | tests | probe/evidence | files changed |
|---|---|---|---|---|
| rec_curve + rec_aoc (gap 11, auditor plot_rec/score_rec) | IMPLEMENTED | tests/test_yardstick/test_curves.py::TestREC (6) | CONFIRMED: no rec/rroc/half/auprc/lift/gain/trend/ecdf names in dir(py_yardstick). AOC computed exactly for the step curve (= mean error) | py_yardstick/curves.py |
| rroc_curve + rroc_aoc (gap 11) | IMPLEMENTED | TestRROC (3; hand example area 3; area == n^2 var(e)/2) | CONFIRMED missing | py_yardstick/curves.py |
| halfnormal envelope (gap 11, auditor model_halfnormal/score_halfnormal) | IMPLEMENTED | TestHalfNormal (6; coverage 0.88-1.0 seeded; fit -> studentized == statsmodels resid_studentized_internal) | CONFIRMED missing | py_yardstick/curves.py |
| pr_curve + auprc (gap 11) | IMPLEMENTED | TestPR (4; == sklearn average_precision_score, incl. ties) | CONFIRMED missing | py_yardstick/curves.py |
| gain_curve / lift_curve (classification + regression) | IMPLEMENTED | TestGainLift (6; top-decile lift >= 1) | CONFIRMED missing | py_yardstick/curves.py |
| trend_score (gap 15) | IMPLEMENTED | TestTrendScore (3) | CONFIRMED: grep found no def trend_score | py_yardstick/curves.py |
| ecdf_residuals (gap 15, plot_tsecdf) | IMPLEMENTED | TestECDF (2) | CONFIRMED: grep found no ecdf | py_yardstick/curves.py |
| plot_rec/plot_rroc/plot_halfnormal/plot_pr/plot_gain/plot_lift/plot_ecdf_residuals | IMPLEMENTED | tests/test_visualize/test_curves_plots.py (7) | none existed | py_visualize/curves.py |
