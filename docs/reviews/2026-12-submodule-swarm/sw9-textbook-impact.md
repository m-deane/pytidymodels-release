# SW9 textbook impact

## What changed

One new function, read from `py_core/numeric_clean.py`:

`clean_numeric_frame(data: pd.DataFrame) -> pd.DataFrame`

It is not in `py_core.__all__`. Import it from `py_core.numeric_clean`. It returns a copy. Stringified numbers and one-element lists become floats. A column of ordinary words is left as text.

Two private names still exist and now warn with `DeprecationWarning`:

`ShapEngine._clean_numeric_data(data: pd.DataFrame) -> pd.DataFrame`

`RelationshipAnalyzer._clean_numeric_data(self, data: pd.DataFrame) -> pd.DataFrame`

Both return whatever `clean_numeric_frame` returns. No public name was removed. `apply_theme`, the vintage checks, and the two partial-dependence helpers were not given new signatures.

This ran:

```python
import pandas as pd
from py_core.numeric_clean import clean_numeric_frame

frame = pd.DataFrame(
    {
        "boxed": ["[1.5210751E2]", "[0.5]", "3"],
        "arr": [[0.25], [1], [2]],
        "text": ["keep", "me", "please"],
    }
)
print(clean_numeric_frame(frame).to_dict(orient="list"))
```

The print was `{'boxed': [152.10751, 0.5, 3.0], 'arr': [0.25, 1.0, 2.0], 'text': ['keep', 'me', 'please']}`.

## Chapters, quickstarts and API pages

A search of `textbook/` markdown and `docs/**/*.rst` for `_clean_numeric_data`, `clean_numeric_frame`, and `ShapEngine._clean` found no hits. No chapter, quickstart, or API page describes these cleaners, so none of that text is wrong.

`apply_theme` still has the colors SW8 checked. Chapter 30's corporate call is unchanged by this work.

## New sections worth writing

None. A reader fitting a model does not call `clean_numeric_frame`. It cleans serialized cells before SHAP and relationship curves. A chapter section would have nothing to show beyond the six-line example above.

## Figures

None. The only picture worth drawing would be one cell before and after the cleaner, and no chapter is about that cell.
