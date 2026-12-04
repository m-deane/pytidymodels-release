import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from _fixture import prepped, fail
from py_sensitivity import required_history_buffer as rhb

cases = {
    "lead [2,5]": (lambda r: r.step_lead(["x"], leads=[2, 5]), 5),
    "stationary plain": (lambda r: r.step_stationary(["x"], test="adf", max_diff=1), None),  # == fitted diff order, checked below
    "stationary seasonal 7": (lambda r: r.step_stationary(["x"], seasonal_diff=True, seasonal_period=7), None),
    "cumcount_sign": (lambda r: r.step_cumcount_sign(["x"]), 1),
    "hampel 9 trailing": (lambda r: r.step_hampel(["x"], window=9), 8),
    "locf max_gap 3": (lambda r: r.step_impute_locf(["x"], max_gap=3), 3),
    "locf unlimited": (lambda r: r.step_impute_locf(["x"]), 1),
    "impute_roll 5 centered": (lambda r: r.step_impute_roll(["x"], window=5), 2),
    "lag [1,3]": (lambda r: r.step_lag(["x"], lags=[1, 3]), 3),
    "rolling [4]": (lambda r: r.step_rolling(["x"], window=[4], stats=["mean"]), 4),
}
bad = []
for name, (build, want) in cases.items():
    steps = prepped(build)
    got = rhb(steps)
    if want is None:
        st = steps[0]
        d = max(st._diff_orders.values()) if st._diff_orders else 0
        seas = st.seasonal_period if any(st._seasonal_diff_applied.values()) else 0
        want = d + seas
        if name.startswith("stationary seasonal") and want < 7:
            bad.append((name, "fixture did not apply seasonal differencing", want)); continue
    if got != want:
        bad.append((name, "got", got, "want", want))
if bad:
    fail(bad)
print("ok")
