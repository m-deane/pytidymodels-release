"""Portable three-DataFrame result bundle (outputs, coefficients, stats).

Distinct from ``py_mlflow.load_bundle``, which round-trips a fitted model/run.
This helper persists the observation / coefficient / metric frames that
``extract_outputs()`` returns as plain CSV files plus a ``bundle_meta.json``
sidecar.

CSV alone cannot tell an empty string from a missing value, and it flattens
every cell of a mixed ``object`` column (such as the ``stats`` ``value``
column, which holds floats, ints, bools and strings) to text. From format
version 2 the sidecar records a per-frame ``schema``: one entry per column, by
position (so duplicate labels survive), with the column label and its type,
the dtype and, for ``object`` / ``string`` columns, which cells were missing
and the Python kind of the cells (``str``/``float``/``int``/``bool``,
``datetime.date``, ``datetime.datetime``, ``pd.Timestamp``). ``category``
columns record their categories, order and missing rows. ``load_result_bundle``
uses it to restore the frames: ``""`` stays ``""`` (also as a category),
``NaN``/``None`` stay missing, and mixed cells come back with their own types.
The CSV files themselves are unchanged, so other tools can still read them.

Known limits: the frame index is not saved (frames come back with a
``RangeIndex``); ``pd.Timestamp`` cells in an ``object`` column come back with
a fixed UTC offset instead of a zone name (they compare equal); other
non-scalar objects come back as their ``str()``; frames with ``MultiIndex``
columns are written without a schema and read the format-version-1 way.

Bundles written before format version 2 (no ``schema`` in the sidecar) are read
exactly as before.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

_OUTPUTS = "outputs.csv"
_COEFS = "coefficients.csv"
_STATS = "stats.csv"
_PROCESSED = "processed_data.csv"
_META = "bundle_meta.json"
_FORMAT_VERSION = 2

# Per-cell kind codes for object/string columns (and for column labels).
_KIND_STR = "s"
_KIND_FLOAT = "f"
_KIND_INT = "i"
_KIND_BOOL = "b"
_KIND_NAN = "n"
_KIND_NONE = "N"
_KIND_NAT = "t"
_KIND_TIMESTAMP = "T"  # pd.Timestamp / np.datetime64 cell
_KIND_DATETIME = "D"  # datetime.datetime cell
_KIND_DATE = "d"  # datetime.date cell
_NULL_KINDS = (_KIND_NAN, _KIND_NONE, _KIND_NAT)

# pandas' default ``read_csv`` NA strings, applied to the non-text columns only.
_DEFAULT_NA_VALUES = [
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "None",
    "n/a",
    "nan",
    "null",
]


def _is_text_column(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype)
    )


def _cell_kind(value: Any) -> str:
    if value is None:
        return _KIND_NONE
    if value is pd.NaT:
        return _KIND_NAT
    if isinstance(value, (bool, np.bool_)):
        return _KIND_BOOL
    if isinstance(value, (int, np.integer)):
        return _KIND_INT
    if isinstance(value, (float, np.floating)):
        return _KIND_NAN if math.isnan(value) else _KIND_FLOAT
    if value is pd.NA:
        return _KIND_NONE
    if isinstance(value, np.datetime64):
        return _KIND_NAT if np.isnat(value) else _KIND_TIMESTAMP
    if isinstance(value, pd.Timestamp):
        return _KIND_TIMESTAMP
    if isinstance(value, _dt.datetime):
        return _KIND_DATETIME
    if isinstance(value, _dt.date):
        return _KIND_DATE
    # str, and anything else (written by to_csv via str(); restored as str).
    return _KIND_STR


def _restore_cell(text: str, kind: str) -> Any:
    if kind == _KIND_STR:
        return text
    if kind == _KIND_NAN:
        return np.nan
    if kind == _KIND_NONE:
        return None
    if kind == _KIND_NAT:
        return pd.NaT
    if kind == _KIND_BOOL:
        return text == "True"
    if kind == _KIND_INT:
        return int(text)
    if kind == _KIND_FLOAT:
        return float(text)
    if kind == _KIND_TIMESTAMP:
        return pd.Timestamp(text)
    if kind == _KIND_DATETIME:
        return _dt.datetime.fromisoformat(text)
    if kind == _KIND_DATE:
        return _dt.date.fromisoformat(text)
    return text


def _cell_kinds_entry(values: List[Any]) -> Dict[str, Any]:
    """Describe the Python kind of each cell of an object/string column.

    Uniform columns (one kind for every non-missing cell, one kind for every
    missing cell) are stored compactly as ``cell`` + ``null_rows`` (+
    ``null_kind``); anything else stores one kind letter per row in ``kinds``.
    """
    kinds = [_cell_kind(v) for v in values]
    present = {k for k in kinds if k not in _NULL_KINDS}
    nulls = {k for k in kinds if k in _NULL_KINDS}
    if len(present) <= 1 and len(nulls) <= 1:
        entry: Dict[str, Any] = {"cell": present.pop() if present else _KIND_STR}
        null_rows = [i for i, k in enumerate(kinds) if k in _NULL_KINDS]
        if null_rows:
            entry["null_rows"] = null_rows
            entry["null_kind"] = nulls.pop()
        return entry
    return {"kinds": "".join(kinds)}


def _csv_texts(values: pd.Series) -> List[str]:
    """The exact CSV field text ``to_csv`` writes for each value."""
    buf = io.StringIO(pd.DataFrame({"v": values}).to_csv(index=False))
    rows = list(csv.reader(buf))
    return [r[0] if r else "" for r in rows[1:]]


def _category_schema(series: pd.Series) -> Dict[str, Any]:
    cats = series.cat.categories
    cat_values = pd.Series(cats, dtype=cats.dtype)
    texts = _csv_texts(pd.Series(pd.Categorical(cats, categories=cats)))
    entry: Dict[str, Any] = {
        "dtype": "category",
        "text": True,
        "ordered": bool(series.cat.ordered),
        "categories": {"texts": texts, "schema": _column_schema(cat_values)},
    }
    codes = series.cat.codes.to_numpy()
    null_rows = [int(i) for i in np.flatnonzero(codes < 0)]
    if null_rows:
        entry["null_rows"] = null_rows
    if len(set(texts)) != len(texts):
        # Two categories print the same in CSV: keep the codes instead.
        entry["codes"] = [int(c) for c in codes]
    return entry


def _column_schema(series: pd.Series) -> Dict[str, Any]:
    if isinstance(series.dtype, pd.CategoricalDtype):
        return _category_schema(series)
    entry: Dict[str, Any] = {"dtype": str(series.dtype)}
    if _is_text_column(series):
        entry["text"] = True
        entry.update(_cell_kinds_entry(series.tolist()))
    return entry


def _frame_schema(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Per-column schema, by position (so duplicate labels are kept)."""
    if isinstance(df.columns, pd.MultiIndex):
        return None  # several header rows: read the plain old way
    columns = []
    for i, label in enumerate(df.columns):
        entry = _column_schema(df.iloc[:, i])
        entry["name"] = str(label)
        entry["label_kind"] = _cell_kind(label)
        columns.append(entry)
    return {"n_rows": int(len(df)), "columns": columns}


def _parse_typed_text(raw: pd.Series, dtype_str: str) -> pd.Series:
    """Parse CSV texts (no missing values) back to a non-object dtype."""
    dtype = pd.api.types.pandas_dtype(dtype_str)
    if pd.api.types.is_bool_dtype(dtype):
        return (raw == "True").astype(dtype)
    if isinstance(dtype, pd.DatetimeTZDtype):
        return pd.to_datetime(raw, utc=True).dt.tz_convert(dtype.tz).astype(dtype)
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return pd.to_datetime(raw).astype(dtype)
    return raw.astype(dtype)


def _restore_text_column(raw: pd.Series, entry: Dict[str, Any]) -> pd.Series:
    values: List[Any] = raw.tolist()
    if "kinds" in entry:
        kinds = entry["kinds"]
        if len(kinds) != len(values):
            raise ValueError(
                f"Result bundle schema has {len(kinds)} cell kinds for a column "
                f"with {len(values)} rows"
            )
        out = [_restore_cell(v, k) for v, k in zip(values, kinds)]
    else:
        cell = entry.get("cell", _KIND_STR)
        out = [_restore_cell(v, cell) for v in values] if cell != _KIND_STR else list(values)
        null_value = _restore_cell("", entry.get("null_kind", _KIND_NAN))
        for i in entry.get("null_rows", []):
            out[i] = null_value
    restored = pd.Series(out, index=raw.index, name=raw.name, dtype=object)
    dtype = entry.get("dtype", "object")
    if dtype != "object":
        try:
            restored = restored.astype(dtype)
        except (TypeError, ValueError):
            pass
    return restored


def _restore_category_column(raw: pd.Series, entry: Dict[str, Any]) -> pd.Series:
    cat_info = entry["categories"]
    texts: List[str] = cat_info["texts"]
    cat_raw = pd.Series(texts, dtype=object)
    cat_schema = cat_info["schema"]
    if cat_schema.get("text"):
        cat_values = _restore_text_column(cat_raw, cat_schema)
    else:
        cat_values = _parse_typed_text(cat_raw, cat_schema["dtype"])
    if "codes" in entry:
        codes = np.asarray(entry["codes"], dtype=np.int64)
    else:
        lookup = {t: i for i, t in enumerate(texts)}
        null_rows = set(entry.get("null_rows", []))
        codes = np.array(
            [-1 if i in null_rows else lookup[t] for i, t in enumerate(raw.tolist())],
            dtype=np.int64,
        )
    cat = pd.Categorical.from_codes(
        codes, categories=pd.Index(cat_values), ordered=entry.get("ordered", False)
    )
    return pd.Series(cat, index=raw.index, name=raw.name)


def _read_with_schema(csv_path: Path, schema: Dict[str, Any]) -> pd.DataFrame:
    entries: List[Dict[str, Any]] = schema.get("columns", [])
    labels = [_restore_cell(e["name"], e.get("label_kind", _KIND_STR)) for e in entries]
    if not entries:
        return pd.DataFrame(index=pd.RangeIndex(schema.get("n_rows", 0)))
    # Read by position so duplicate labels survive and never get mangled.
    keys = [f"c{i}" for i in range(len(entries))]
    text_keys = [k for k, e in zip(keys, entries) if e.get("text")]
    # Text columns are read verbatim (no NA inference) so "" stays "";
    # every other column keeps pandas' default NA handling.
    df = pd.read_csv(
        csv_path,
        header=0,
        names=keys,
        dtype={k: str for k in text_keys},
        keep_default_na=False,
        na_values={k: _DEFAULT_NA_VALUES for k in keys if k not in text_keys},
    )
    for key, entry in zip(keys, entries):
        dtype = entry.get("dtype")
        if isinstance(dtype, str) and dtype == "category":
            df[key] = _restore_category_column(df[key], entry)
        elif entry.get("text"):
            df[key] = _restore_text_column(df[key], entry)
        elif dtype and str(df[key].dtype) != dtype:
            try:
                target = pd.api.types.pandas_dtype(dtype)
                if isinstance(target, pd.DatetimeTZDtype):
                    df[key] = pd.to_datetime(df[key], utc=True, errors="coerce").dt.tz_convert(
                        target.tz
                    )
                elif pd.api.types.is_datetime64_any_dtype(target):
                    df[key] = pd.to_datetime(df[key], errors="coerce").astype(target)
                else:
                    df[key] = df[key].astype(target)
            except (TypeError, ValueError):
                pass
    df.columns = pd.Index(labels)
    return df


def save_result_bundle(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    stats: pd.DataFrame,
    path: Union[str, Path],
    processed_data: Optional[pd.DataFrame] = None,
) -> Path:
    """Write a three-DataFrame result bundle to ``path`` (a directory).

    Each frame is written as a CSV file (without its index). Datetime columns
    are written as ISO strings. ``bundle_meta.json`` lists the datetime columns
    and a per-column schema so that :func:`load_result_bundle` restores the
    dtypes, keeps empty strings distinct from missing values, and restores the
    Python type of each cell in mixed ``object`` columns.
    """
    dest = Path(path)
    dest.mkdir(parents=True, exist_ok=True)
    frames = {"outputs": outputs, "coefficients": coefficients, "stats": stats}
    if processed_data is not None:
        frames["processed_data"] = processed_data
    files = {
        "outputs": _OUTPUTS,
        "coefficients": _COEFS,
        "stats": _STATS,
        "processed_data": _PROCESSED,
    }
    for key, df in frames.items():
        df.to_csv(dest / files[key], index=False)
    meta: Dict[str, Any] = {
        "format_version": _FORMAT_VERSION,
        # Kept for readers of format version 1, which only know this key.
        "datetime_columns": {
            key: [
                str(c)
                for c, dtype in zip(df.columns, df.dtypes)
                if pd.api.types.is_datetime64_any_dtype(dtype)
            ]
            for key, df in frames.items()
        },
        "schema": {},
    }
    for key, df in frames.items():
        frame_schema = _frame_schema(df)
        if frame_schema is not None:
            meta["schema"][key] = frame_schema
    (dest / _META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dest


def load_result_bundle(
    path: Union[str, Path],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
    """Load a bundle written by :func:`save_result_bundle`.

    Returns ``(outputs, coefficients, stats, processed_data)``. ``processed_data``
    is ``None`` when the optional fourth frame was not saved. The frames come
    back with a fresh ``RangeIndex`` (the index is not saved).
    """
    src = Path(path)
    if not src.is_dir():
        raise FileNotFoundError(f"Result bundle directory not found: {src}")
    meta: dict[str, Any] = {}
    if (src / _META).exists():
        meta = json.loads((src / _META).read_text(encoding="utf-8"))
    dt_cols = meta.get("datetime_columns", {})
    schemas = meta.get("schema", {})

    def _read(name: str, key: str) -> pd.DataFrame:
        if key in schemas:
            return _read_with_schema(src / name, schemas[key])
        # Bundles written before format version 2 carry no schema.
        df = pd.read_csv(src / name)
        for col in dt_cols.get(key, []):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        if not dt_cols.get(key):
            for col in df.columns:
                if col.lower() in {"date", "ds", "index"} or col.endswith("_date"):
                    parsed = pd.to_datetime(df[col], errors="coerce")
                    if parsed.notna().any():
                        df[col] = parsed
        return df

    outputs = _read(_OUTPUTS, "outputs")
    coefficients = _read(_COEFS, "coefficients")
    stats = _read(_STATS, "stats")
    processed = None
    if (src / _PROCESSED).exists():
        processed = _read(_PROCESSED, "processed_data")
    return outputs, coefficients, stats, processed
