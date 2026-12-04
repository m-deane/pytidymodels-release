"""AC4: py_workflowsets templates take date_column; date_col still works and warns."""
from _fixture import quiet, warns_deprecated
from py_workflowsets.templates import hybrid_ts_workflowset

a = quiet(hybrid_ts_workflowset, "y ~ x", date_column="date")
b, warned = warns_deprecated(hybrid_ts_workflowset, "y ~ x", date_col="date")
assert warned
assert sorted(a.workflows) == sorted(b.workflows)
print("AC4 pass")
