import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from _fixture import prepped, workflow_fit, fail
from py_sensitivity import required_history_buffer as rhb
from py_workflows.history_bake import recipe_needs_history

# (label, builder, expected history-dependent) -- written here, independent of any registry.
cases = [
    ("lag", lambda r: r.step_lag(["x"], lags=[2]), True),
    ("lead", lambda r: r.step_lead(["x"], leads=[2]), True),
    ("rolling", lambda r: r.step_rolling(["x"], window=[3], stats=["mean"]), True),
    ("ewm", lambda r: r.step_ewm(["x"], span=4), True),
    ("expanding", lambda r: r.step_expanding(["x"]), True),
    ("stationary", lambda r: r.step_stationary(["x"], test="adf"), True),
    ("cumcount_sign", lambda r: r.step_cumcount_sign(["x"]), True),
    ("hampel", lambda r: r.step_hampel(["x"], window=7), True),
    ("impute_locf", lambda r: r.step_impute_locf(["x"], max_gap=2), True),
    ("impute_roll", lambda r: r.step_impute_roll(["x"], window=5), True),
    ("normalize", lambda r: r.step_normalize(["x"]), False),
    ("impute_mean", lambda r: r.step_impute_mean(["x"]), False),
]
bad = []
for name, build, want in cases:
    class R:  # recipe_needs_history reads .prepared_steps
        pass
    r = R(); r.prepared_steps = prepped(build)
    a = recipe_needs_history(r)
    b = rhb(r.prepared_steps) > 0
    fit, df = workflow_fit(build)
    from py_sensitivity.preprocess import PreprocessBridge
    bridge = PreprocessBridge(fit)
    c = bridge.required_history() > 0
    binding = bridge.resolve_variables(user_names=["x"], exclude_deterministic=False, exclude_features=None, data=df)
    d = any(v.requires_history for v in binding) if want else False
    if not (a == b == c == want and (d or not want)):
        bad.append((name, dict(history_bake=a, required_history_buffer=b, bridge_required=c, binding_flag=d, want=want)))
if bad:
    fail(bad)
print("ok")
