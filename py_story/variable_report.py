"""One-page EDA pack for a single variable.

The page follows the distribution and feature-versus-target panels of
``plot_variable_deepdive`` and is written with the same HTML-then-PDF path
as ``py_story.export``. It describes the observed series. It does not fit
a model, so there is no assessment-row refit.
"""

from __future__ import annotations

import html
import warnings
from typing import Any, Dict, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, adfuller

_SECTION_IDS = (
    "distribution",
    "stationarity",
    "acf",
    "target-relationship",
    "selection-votes",
)


def variable_report(
    data: pd.DataFrame,
    var: str,
    target: Optional[str] = None,
    date_col: Optional[str] = None,
    group_col: Optional[str] = None,
    selection_results: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]] = None,
    output: str = "html",
) -> Union[str, bytes]:
    """Return a one-page HTML report, or PDF bytes when ``output="pdf"``.

    PDF export uses WeasyPrint, the same dependency as ``generate_pdf_report``.
    When WeasyPrint (or its Pango libraries) is missing, ``output="pdf"`` falls back
    to the HTML document with a ``UserWarning``, the way ``generate_pdf_report``
    falls back to an ``.html`` file. The return type says which format arrived:
    ``bytes`` is a PDF, ``str`` is HTML.
    """
    frame = _prepare(data, var, target, date_col, group_col)
    document = _render(frame, var, target, date_col, group_col, selection_results)
    if output == "html":
        return document
    if output == "pdf":
        try:
            from weasyprint import HTML as weasy_html

            return weasy_html(string=document).write_pdf()
        except (ImportError, OSError) as exc:
            warnings.warn(
                f"PDF variable reports need WeasyPrint and its Pango libraries ({exc}). "
                'Install the report extra (pip install -e ".[report]") and Pango. '
                "Returning the HTML report (a str) instead of PDF bytes.",
                UserWarning,
                stacklevel=2,
            )
            return document
    raise ValueError("output must be 'html' or 'pdf', got %r" % output)


def variable_reports(
    data: pd.DataFrame,
    vars: Sequence[str],
    target: Optional[str] = None,
    date_col: Optional[str] = None,
    group_col: Optional[str] = None,
    selection_results: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]] = None,
    output: str = "html",
) -> Dict[str, Union[str, bytes]]:
    """One report per name in ``vars``, keyed by that name."""
    if not vars:
        raise ValueError("vars must name at least one column")
    return {
        name: variable_report(
            data,
            name,
            target=target,
            date_col=date_col,
            group_col=group_col,
            selection_results=selection_results,
            output=output,
        )
        for name in vars
    }


def _prepare(
    data: pd.DataFrame,
    var: str,
    target: Optional[str],
    date_col: Optional[str],
    group_col: Optional[str],
) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a DataFrame")
    missing = [
        name for name in (var, target, date_col, group_col) if name and name not in data.columns
    ]
    if missing:
        raise ValueError("columns missing from data: %s" % ", ".join(missing))
    frame = data.copy()
    if date_col:
        frame = frame.sort_values(date_col, kind="mergesort")
    return frame


def _render(
    data: pd.DataFrame,
    var: str,
    target: Optional[str],
    date_col: Optional[str],
    group_col: Optional[str],
    selection_results: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]],
) -> str:
    title = html.escape(var)
    sections = "\n".join(
        (
            _section("distribution", "Distribution", _distribution(data, var, group_col)),
            _section("stationarity", "Stationarity", _stationarity(data, var, group_col)),
            _section("acf", "Autocorrelation", _autocorrelation(data, var, group_col)),
            _section(
                "target-relationship",
                "Relationship to target",
                _relationship(data, var, target),
            ),
            _section(
                "selection-votes",
                "Selection votes",
                _votes(selection_results, var),
            ),
        )
    )
    meta = []
    if date_col:
        meta.append("ordered by %s" % html.escape(date_col))
    if group_col:
        meta.append("grouped by %s" % html.escape(group_col))
    subtitle = " · ".join(meta)
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        "<title>Variable report: %s</title><style>%s</style></head><body>"
        "<h1>Variable report: %s</h1>"
        '<p class="meta">%s</p>%s</body></html>' % (title, _CSS, title, subtitle, sections)
    )


def _section(section_id: str, heading: str, body: str) -> str:
    return '<section id="%s"><h2>%s</h2>%s</section>' % (section_id, html.escape(heading), body)


def _distribution(data: pd.DataFrame, var: str, group_col: Optional[str]) -> str:
    series = data[var]
    n = int(series.notna().sum())
    lines = ["<p>%s non-missing values.</p>" % n]
    if pd.api.types.is_numeric_dtype(series):
        values = series.dropna().to_numpy(dtype=float)
        if len(values) == 0:
            return "<p>No numeric values to summarise.</p>"
        lines.append(
            "<ul><li>mean %.4g</li><li>sd %.4g</li><li>min %.4g</li><li>max %.4g</li></ul>"
            % (
                float(np.mean(values)),
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                float(np.min(values)),
                float(np.max(values)),
            )
        )
        counts, _edges = np.histogram(values, bins=min(12, max(1, len(values))))
        lines.append(_svg_bars([float(c) for c in counts], zero_mid=False))
    else:
        counts = series.astype(str).value_counts(dropna=True).head(8)
        items = "".join(
            "<li>%s: %s</li>" % (html.escape(str(name)), int(count))
            for name, count in counts.items()
        )
        lines.append("<ul>%s</ul>" % items)
    if group_col:
        lines.append("<p>Group sizes: %s.</p>" % html.escape(_group_sizes(data, group_col)))
    return "".join(lines)


def _stationarity(data: pd.DataFrame, var: str, group_col: Optional[str]) -> str:
    if not pd.api.types.is_numeric_dtype(data[var]):
        return "<p>Augmented Dickey-Fuller is only defined for a numeric series.</p>"
    if group_col:
        rows = []
        for name, part in list(data.groupby(group_col, sort=False))[:8]:
            rows.append("<li>%s: %s</li>" % (html.escape(str(name)), _adf_text(part[var])))
        return "<ul>%s</ul>" % "".join(rows)
    return "<p>%s</p>" % _adf_text(data[var])


def _adf_text(series: pd.Series) -> str:
    values = series.dropna().to_numpy(dtype=float)
    if len(values) < 16:
        return "too few observations for an ADF test (%s)" % len(values)
    if float(np.nanstd(values)) == 0.0:
        return "series is constant, so the ADF test is not defined"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            stat, pvalue, _usedlag, nobs, _crit, _icbest = adfuller(values, autolag="AIC")
    except Exception as exc:
        return "ADF test could not be computed (%s)" % html.escape(str(exc))
    return "ADF statistic %.3f, p-value %.4f, %s observations" % (stat, pvalue, int(nobs))


def _autocorrelation(data: pd.DataFrame, var: str, group_col: Optional[str]) -> str:
    series = data[var]
    if group_col:
        sizes = data.groupby(group_col, sort=False).size()
        if len(sizes) == 0:
            return "<p>No groups to compute an ACF.</p>"
        largest = sizes.idxmax()
        series = data.loc[data[group_col] == largest, var]
        prefix = "ACF within the largest group (%s). " % html.escape(str(largest))
    else:
        prefix = ""
    if not pd.api.types.is_numeric_dtype(series):
        return "<p>%sACF needs a numeric series.</p>" % prefix
    values = series.dropna().to_numpy(dtype=float)
    if len(values) < 8:
        return "<p>%sToo few observations for an ACF.</p>" % prefix
    lags = min(16, len(values) // 2)
    try:
        values_acf = acf(values, nlags=lags, fft=True)
    except Exception as exc:
        return "<p>%sACF could not be computed (%s).</p>" % (prefix, html.escape(str(exc)))
    # Lag 0 is always 1. Show the remaining lags.
    tail = [float(v) for v in values_acf[1:]]
    return "<p>%sLags 1–%s.</p>%s" % (prefix, len(tail), _svg_bars(tail, zero_mid=True))


def _relationship(data: pd.DataFrame, var: str, target: Optional[str]) -> str:
    if not target:
        return "<p>No target was supplied.</p>"
    if target == var:
        return "<p>The target is this variable, so there is no separate relationship to plot.</p>"
    left = data[var]
    right = data[target]
    if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
        mask = left.notna() & right.notna()
        x = left[mask].to_numpy(dtype=float)
        y = right[mask].to_numpy(dtype=float)
        if len(x) < 3:
            return "<p>Too few paired observations.</p>"
        corr = float(np.corrcoef(x, y)[0, 1])
        order = np.argsort(x)
        bins = min(8, len(x))
        edges = np.array_split(order, bins)
        means = [float(np.mean(y[idx])) for idx in edges if len(idx)]
        return (
            "<p>Pearson correlation %.4f on %s paired rows. "
            "Bars are the mean target in equal-count bins of this variable, "
            "not a fitted partial-dependence curve.</p>%s"
            % (corr, len(x), _svg_bars(means, zero_mid=False))
        )
    table = (
        data.groupby(var, dropna=True)[target]
        .agg(["count", "mean"] if pd.api.types.is_numeric_dtype(right) else ["count"])
        .head(8)
        .reset_index()
    )
    return _table(table)


def _votes(
    selection_results: Optional[Union[pd.DataFrame, Sequence[Mapping[str, Any]]]],
    var: str,
) -> str:
    if selection_results is None:
        return "<p>No selection results were supplied.</p>"
    frame = (
        selection_results
        if isinstance(selection_results, pd.DataFrame)
        else pd.DataFrame(list(selection_results))
    )
    if frame.empty:
        return "<p>Selection results were empty.</p>"
    name_col = next(
        (column for column in ("variable", "feature", "term", "column") if column in frame.columns),
        None,
    )
    if name_col is None:
        return "<p>Selection results have no variable, feature, term, or column field.</p>"
    matched = frame[frame[name_col].astype(str) == str(var)]
    if matched.empty:
        return "<p>No selection row names %s.</p>" % html.escape(var)
    return "<p>%s selection row(s) name this variable.</p>%s" % (
        len(matched),
        _table(matched.head(12)),
    )


def _table(frame: pd.DataFrame) -> str:
    header = "".join("<th>%s</th>" % html.escape(str(column)) for column in frame.columns)
    body = []
    for _idx, row in frame.iterrows():
        cells = "".join("<td>%s</td>" % html.escape(_cell(value)) for value in row.tolist())
        body.append("<tr>%s</tr>" % cells)
    return "<table><thead><tr>%s</tr></thead><tbody>%s</tbody></table>" % (header, "".join(body))


def _cell(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, float):
        return "%.4g" % value
    return str(value)


def _group_sizes(data: pd.DataFrame, group_col: str) -> str:
    sizes = data.groupby(group_col, sort=False).size()
    parts = ["%s=%s" % (name, int(count)) for name, count in list(sizes.items())[:8]]
    return ", ".join(parts)


def _svg_bars(values: Sequence[float], zero_mid: bool) -> str:
    if not values:
        return ""
    width = 360
    height = 120
    numbers = [
        0.0 if v is None or (isinstance(v, float) and np.isnan(v)) else float(v) for v in values
    ]
    peak = max(max(abs(v) for v in numbers), 1e-9)
    n = len(numbers)
    gap = 3
    bar_w = max(2.0, (width - gap * (n + 1)) / n)
    parts = [
        '<svg class="bars" viewBox="0 0 %s %s" width="%s" height="%s" role="img">'
        % (width, height, width, height)
    ]
    baseline = height / 2 if zero_mid else height - 4
    if zero_mid:
        parts.append(
            '<line x1="0" y1="%s" x2="%s" y2="%s" stroke="#BDC3C7"/>' % (baseline, width, baseline)
        )
    for index, value in enumerate(numbers):
        x = gap + index * (bar_w + gap)
        bar_h = (abs(value) / peak) * (height / 2 - 8 if zero_mid else height - 12)
        if zero_mid:
            y = baseline - bar_h if value >= 0 else baseline
        else:
            y = baseline - bar_h
        parts.append(
            '<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="#3498DB"/>'
            % (x, y, bar_w, max(bar_h, 0.0))
        )
    parts.append("</svg>")
    return "".join(parts)


_CSS = (
    "body{font-family:Segoe UI,Tahoma,sans-serif;color:#2C3E50;max-width:880px;"
    "margin:0 auto;padding:24px;background:#F8F9FA}"
    "h1{border-bottom:3px solid #3498DB;padding-bottom:8px}"
    "section{background:#fff;padding:16px 20px;margin:16px 0;border-radius:8px}"
    "table{border-collapse:collapse} td,th{border:1px solid #ddd;padding:4px 8px;text-align:left}"
    ".meta{color:#7F8C8D}"
)
