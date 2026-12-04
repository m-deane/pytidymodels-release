"""AC5 (falsifying): a known column keeps the published (point-in-time) value for keys
already published by the vintage date, and takes the FINAL revision for unpublished keys.
'plan' differs by release (100+i vs 200+i): oracle computed from the raw frame."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from _fixture import *

data = make_data()
t = make_split(data, "persistence", known_columns=["plan"]).testing().set_index("date")
for d, row in t.iterrows():
    sub = data[data["date"] == d]
    pub = sub[sub["as_of_date"] <= VINTAGE]
    want = pub.loc[pub["as_of_date"].idxmax(), "plan"] if len(pub) else sub.loc[sub["as_of_date"].idxmax(), "plan"]
    check(row["plan"] == want, f"{d.date()}: plan {row['plan']} != {want}")
print("AC5 OK")
