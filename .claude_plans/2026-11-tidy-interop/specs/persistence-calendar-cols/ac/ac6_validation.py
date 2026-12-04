"""AC6 (falsifying): bad known_columns raise ValueError; a callable may not return them."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from _fixture import *
from py_backtest import VintageCV

data = make_data(groups=("a", "b"))
def raises(fn, frag):
    try:
        fn()
    except ValueError as e:
        check(frag in str(e), f"message lacks {frag!r}: {e}")
        return
    except Exception as e:
        raise SystemExit(f"FAIL: wrong exception {type(e).__name__}: {e}")
    raise SystemExit(f"FAIL: no ValueError for {frag}")

base = dict(data=data, as_of_col="as_of_date", date_column="date", initial=31, assess=5,
            outcome_col="y", group_by="grp")
raises(lambda: VintageCV(**base, known_columns=["nope"]), "nope")
raises(lambda: VintageCV(**base, known_columns=["y"]), "y")
raises(lambda: VintageCV(**base, known_columns=["date"]), "date")
raises(lambda: VintageCV(**base, known_columns=["grp"]), "grp")
raises(lambda: VintageCV(**base, known_columns=["as_of_date"]), "as_of_date")
raises(lambda: VintageCV(**base, known_columns=[3]), "str")
def fill(train, keys):
    out = keys.copy(); out["month"] = 1.0; return out
sp = make_split(data, fill, group_by="grp", known_columns=["month"])
raises(lambda: sp.testing(), "month")
print("AC6 OK")
