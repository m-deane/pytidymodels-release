"""Regenerate the SW8 overlap counts. Read-only, no network.

Run from a checkout with the library's dependencies installed. Prints one
JSON object on stdout. The consolidation report quotes that object.
"""

from __future__ import annotations

import ast
import difflib
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

from py_backtest.vintage_utils import validate_vintage_data
from py_interpret.fact_sheet import shap_fact_sheet
from py_interpret.partial_effects import _brute_partial_dependence
from py_interpret.shap_engine import ShapEngine
from py_parsnip.utils.gradient_boosting_utils import sanitize_feature_names
from py_sensitivity.engines.pdp import _pdp_curve_for_column
from py_signals.utils.validation import _validate_vintage_integrity
from py_skills_ai.hooks.pit_leak import blank_after_as_of, check
from py_story.analysis.relationships import RelationshipAnalyzer
from py_story.visualizations.themes import apply_theme as story_apply_theme
from py_visualize.dash.components.plots import apply_theme as dash_apply_theme
from py_visualize.fact_sheet import chart_fact_sheet
from py_visualize.themes import apply_theme as theme_apply_theme

NINE = (
    "py_signals",
    "py_skills_ai",
    "py_mcp",
    "py_optimize",
    "py_sensitivity",
    "py_backtest",
    "py_story",
    "py_visualize",
    "py_interpret",
)

LOC_TARGETS = (
    "py_visualize",
    "py_visualize/dash",
    "py_visualize/dash/callbacks/model_comparison_cb.py",
    "py_signals/visualization",
    "py_story/visualizations",
    "py_story/dash",
    "py_backtest/visualizations/backtest_plots.py",
    "py_interpret/visualizations/shap_plots.py",
    "py_interpret",
    "py_sensitivity",
    "py_optimize",
    "py_backtest",
    "py_mcp",
    "py_signals",
    "py_skills_ai",
    "py_story",
)


def _py_line_count(path: Path) -> int:
    if path.is_file():
        return sum(1 for _ in path.open(encoding="utf-8", errors="replace"))
    total = 0
    for py in path.rglob("*.py"):
        total += sum(1 for _ in py.open(encoding="utf-8", errors="replace"))
    return total


def _is_type_checking(test: ast.AST) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return bool(isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


class _ImportVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.stack: list[str] = []
        self.type_checking = 0
        self.edges: list[dict] = []

    def visit_If(self, node: ast.If) -> None:
        checking = _is_type_checking(node.test)
        if checking:
            self.type_checking += 1
        self.generic_visit(node)
        if checking:
            self.type_checking -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._add(alias.name, node.lineno)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            return
        if node.module:
            self._add(node.module, node.lineno)

    def _add(self, module: str, lineno: int) -> None:
        top = module.split(".")[0]
        if top not in NINE:
            return
        if self.type_checking:
            bucket = "type_checking"
        elif self.stack:
            bucket = "lazy"
        else:
            bucket = "import_time"
        self.edges.append({"dst": top, "lineno": lineno, "bucket": bucket})


def _cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    found: list[list[str]] = []
    for start in sorted(graph):
        stack = [(start, [start])]
        while stack:
            node, path = stack.pop()
            for nxt in sorted(graph.get(node, ())):
                if nxt == start and len(path) > 1:
                    found.append(path + [nxt])
                elif nxt not in path:
                    stack.append((nxt, path + [nxt]))
    unique: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for cyc in found:
        body = cyc[:-1]
        rotations = [tuple(body[i:] + body[:i]) for i in range(len(body))]
        key = min(rotations)
        if key not in seen:
            seen.add(key)
            unique.append(list(key) + [key[0]])
    return unique


def _source(path: Path, name: str) -> str:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            segment = ast.get_source_segment(text, node)
            if segment is None:
                break
            return segment
    raise LookupError(f"{name} not found in {path}")


def _ratio(left: str, right: str) -> float:
    return round(difflib.SequenceMatcher(None, left, right).ratio(), 4)


def _import_graph() -> dict:
    details: list[dict] = []
    graph_any: dict[str, set[str]] = defaultdict(set)
    graph_import_time: dict[str, set[str]] = defaultdict(set)
    for pkg in NINE:
        for path in (ROOT / pkg).rglob("*.py"):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            visitor = _ImportVisitor()
            visitor.visit(tree)
            rel = path.relative_to(ROOT).as_posix()
            for edge in visitor.edges:
                if edge["dst"] == pkg:
                    continue
                details.append({"src": pkg, "file": rel, **edge})
                graph_any[pkg].add(edge["dst"])
                if edge["bucket"] == "import_time":
                    graph_import_time[pkg].add(edge["dst"])

    summary = []
    keys = sorted({(e["src"], e["dst"], e["bucket"]) for e in details})
    for src, dst, bucket in keys:
        rows = [e for e in details if e["src"] == src and e["dst"] == dst and e["bucket"] == bucket]
        summary.append(
            {
                "src": src,
                "dst": dst,
                "bucket": bucket,
                "statements": len(rows),
                "files": len({e["file"] for e in rows}),
            }
        )
    import_time_sites = [
        {"src": e["src"], "dst": e["dst"], "file": e["file"], "lineno": e["lineno"]}
        for e in details
        if e["bucket"] == "import_time"
    ]
    import_time_sites.sort(key=lambda e: (e["src"], e["dst"], e["file"], e["lineno"]))
    return {
        "summary": summary,
        "import_time_sites": import_time_sites,
        "cycles_any": _cycles(graph_any),
        "cycles_import_time": _cycles(graph_import_time),
        "graph_any": {k: sorted(v) for k, v in sorted(graph_any.items())},
        "graph_import_time": {k: sorted(v) for k, v in sorted(graph_import_time.items())},
    }


def _same_name_pairs() -> list[dict]:
    funcs: list[tuple[str, str, str, int, str]] = []
    for pkg in NINE:
        for path in (ROOT / pkg).rglob("*.py"):
            text = path.read_text(encoding="utf-8", errors="replace")
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if node.name.startswith("__"):
                    continue
                nlines = (node.end_lineno or node.lineno) - node.lineno + 1
                if nlines < 12:
                    continue
                segment = ast.get_source_segment(text, node) or ""
                funcs.append((pkg, path.relative_to(ROOT).as_posix(), node.name, nlines, segment))
    by_name: dict[str, list] = defaultdict(list)
    for item in funcs:
        by_name[item[2]].append(item)
    pairs = []
    for name, group in by_name.items():
        if len({g[0] for g in group}) < 2:
            continue
        best = None
        for i, left in enumerate(group):
            for right in group[i + 1 :]:
                if left[0] == right[0]:
                    continue
                ratio = _ratio(left[4], right[4])
                if best is None or ratio > best["ratio"]:
                    best = {
                        "name": name,
                        "ratio": ratio,
                        "a": f"{left[1]}:{left[2]}",
                        "a_lines": left[3],
                        "b": f"{right[1]}:{right[2]}",
                        "b_lines": right[3],
                    }
        if best and best["ratio"] >= 0.6:
            pairs.append(best)
    pairs.sort(key=lambda p: (-p["ratio"], p["name"]))
    return pairs


def _verdict(fn) -> str:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - the pin records whichever type the library raises
        return type(exc).__name__
    return "accept"


def _behavior() -> dict:
    clean_a = _source(ROOT / "py_interpret/shap_engine.py", "_clean_numeric_data")
    clean_b = _source(ROOT / "py_story/analysis/relationships.py", "_clean_numeric_data")
    theme_a = _source(ROOT / "py_visualize/themes.py", "apply_theme")
    theme_b = _source(ROOT / "py_visualize/dash/components/plots.py", "apply_theme")

    frame = pd.DataFrame(
        {
            "ok": [1.5, 2.0, None],
            "boxed": ["[1.5210751E2]", "[0.5]", "3"],
            "arr": [[0.25], [1], [2]],
            "text": ["keep", "me", "please"],
        }
    )

    class _Spec:
        model_type = "boost_tree"
        engine = "xgboost"

    class _Fit:
        spec = _Spec()

    analyzer = RelationshipAnalyzer(_Fit(), pd.DataFrame({"y": [1.0]}), "y")
    left = ShapEngine._clean_numeric_data(frame.copy())
    right = analyzer._clean_numeric_data(frame.copy())
    names = pd.DataFrame({"grp[T.mid age]": [1.0], "plain": [2.0]})
    renamed = analyzer._apply_engine_column_renaming(names.copy())

    cases = {
        "as_of_after_observation": pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-10"]),
                "as_of_date": pd.to_datetime(["2024-01-15"]),
            }
        ),
        "as_of_before_observation": pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-10"]),
                "as_of_date": pd.to_datetime(["2024-01-05"]),
            }
        ),
        "same_day_as_of_earlier": pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-10 15:00"]),
                "as_of_date": pd.to_datetime(["2024-01-10 09:00"]),
            }
        ),
    }
    vintage = {}
    for label, data in cases.items():
        vintage[label] = {
            "backtest": _verdict(
                lambda data=data: validate_vintage_data(data, "as_of_date", date_column="date")
            ),
            "signals": _verdict(
                lambda data=data: _validate_vintage_integrity(data, "date", "as_of_date")
            ),
        }

    src = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "y": [1.0, 2.0]})
    blanked = blank_after_as_of(src, "2024-01-01")
    kept = blanked.loc[blanked["y"].notna(), "y"]

    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 40), rng.normal(8, 0.2, 10)])
    matrix = pd.DataFrame({"x": x, "z": rng.normal(size=len(x))})
    target = 3 * matrix["x"] + matrix["z"]
    model = LinearRegression().fit(matrix, target)
    grid_i, y_i = _brute_partial_dependence(model, matrix, "x", 5)
    grid_s, y_s = _pdp_curve_for_column(model, matrix, "x", 5, True)

    fig = go.Figure(data=[go.Scatter(x=[1, 2, 3], y=[1, 4, 2])])
    corporate = theme_apply_theme(fig, "corporate")
    dashed = dash_apply_theme(
        go.Figure(data=[go.Scatter(x=[1, 2, 3], y=[1, 4, 2])]),
        "corporate",
    )
    try:
        dash_apply_theme(go.Figure(), "corporate", custom_colors={"paper": "#010203"})
        dash_custom = "accepted"
    except TypeError:
        dash_custom = "TypeError"

    shap_df = pd.DataFrame(
        {
            "observation_id": [0, 0, 1, 1],
            "variable": ["a", "b", "a", "b"],
            "shap_value": [1.0, -0.5, 1.0, -0.5],
            "feature_value": [1.0, 2.0, 2.0, 1.0],
            "base_value": [0.0, 0.0, 0.0, 0.0],
            "prediction": [0.5, 0.5, 0.5, 0.5],
        }
    )
    sheet = shap_fact_sheet(shap_df, top_n=2)
    outputs = pd.DataFrame(
        {
            "split": ["train", "train", "train", "test"],
            "residual": [1.0, -1.0, 0.0, 5.0],
            "actual": [1, 2, 3, 4],
            "fitted": [0, 3, 3, -1],
        }
    )
    chart = chart_fact_sheet("residuals", outputs, split="train")

    signals_imports_interpret = False
    for path in (ROOT / "py_signals").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "py_interpret" in text or "ShapEngine" in text:
            signals_imports_interpret = True
            break

    return {
        "cleaner": {
            "ratio": _ratio(clean_a, clean_b),
            "lines": [clean_a.count("\n") + 1, clean_b.count("\n") + 1],
            "values_equal": bool(left.equals(right)),
            "boxed0": float(left["boxed"].iloc[0]),
            "story_columns": list(renamed.columns),
            "sanitize_columns": sanitize_feature_names(list(names.columns)),
        },
        "apply_theme": {
            "ratio": _ratio(theme_a, theme_b),
            "lines": [theme_a.count("\n") + 1, theme_b.count("\n") + 1],
            "story_is_visualize": story_apply_theme is theme_apply_theme,
            "dash_is_visualize": dash_apply_theme is theme_apply_theme,
            "corporate_paper": corporate.layout.paper_bgcolor,
            "corporate_plot": corporate.layout.plot_bgcolor,
            "dash_corporate_paper": dashed.layout.paper_bgcolor,
            "dash_corporate_plot": dashed.layout.plot_bgcolor,
            "dash_light_paper": dash_apply_theme(go.Figure(), "light").layout.paper_bgcolor,
            "dash_dark_name_paper": dash_apply_theme(go.Figure(), "dark").layout.paper_bgcolor,
            "dash_custom_colors": dash_custom,
        },
        "vintage": vintage,
        "pit": {
            "future_allow": check(
                {"role": "predictor", "as_of": "2024-01-10", "revision_date": "2024-01-15"}
            )["allow"],
            "past_allow": check(
                {"role": "predictor", "as_of": "2024-01-15", "revision_date": "2024-01-10"}
            )["allow"],
            "random_dated_allow": check({"split": "random", "dated": True})["allow"],
            "blank_rows": len(blanked),
            "blank_na": int(blanked["y"].isna().sum()),
            "blank_kept_y": round(float(kept.iloc[0]), 6),
        },
        "pdp": {
            "interpret_grid": [round(float(v), 6) for v in grid_i],
            "sensitivity_grid": [round(float(v), 6) for v in grid_s],
            "interpret_centered": bool(np.allclose(np.mean(y_i), 0, atol=1e-6)),
            "sensitivity_centered": bool(np.allclose(np.mean(y_s), 0, atol=1e-8)),
            "grids_equal": bool(np.allclose(grid_i, grid_s)),
        },
        "fact_sheets": {
            "shap_keys": sorted(sheet),
            "shap_mean_abs_a": float(sheet["features"][0]["mean_abs_shap"]),
            "chart_keys": sorted(chart),
            "chart_n": int(chart["n"]),
            "chart_mean": float(chart["mean"]),
            "chart_acf_lag1": float(chart["acf_lag1"]),
            "chart_durbin_watson": float(chart["durbin_watson"]),
        },
        "signals_imports_interpret": signals_imports_interpret,
    }


def _mcp_handlers() -> dict:
    tools = ROOT / "py_mcp" / "tools"
    decorator_files = 0
    without = []
    mentions = 0
    passed = raised = other = 0
    for path in sorted(tools.glob("*.py")):
        if path.name == "__init__.py":
            continue
        text = path.read_text(encoding="utf-8")
        hits = text.count("@handle_tool_error") + text.count("handle_tool_error(")
        mentions += hits
        if hits:
            decorator_files += 1
        else:
            without.append(path.name)
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            typ = node.type
            name = typ.id if isinstance(typ, ast.Name) else getattr(typ, "attr", None)
            if name != "Exception":
                continue
            body = node.body
            if len(body) == 1 and isinstance(body[0], ast.Pass):
                passed += 1
            elif any(
                isinstance(n, ast.Raise) for n in ast.walk(ast.Module(body=body, type_ignores=[]))
            ):
                raised += 1
            else:
                other += 1
    return {
        "tool_files": len([p for p in tools.glob("*.py") if p.name != "__init__.py"]),
        "files_with_decorator": decorator_files,
        "files_without_decorator": without,
        "decorator_mentions": mentions,
        "except_exception": passed + raised + other,
        "except_pass": passed,
        "except_raise": raised,
        "except_other": other,
    }


def build_report() -> dict:
    loc = {rel: _py_line_count(ROOT / rel) for rel in LOC_TARGETS}
    graph = _import_graph()
    pairs = _same_name_pairs()
    return {
        "loc_python": loc,
        "edges": graph["summary"],
        "import_time_sites": graph["import_time_sites"],
        "cycles_any": graph["cycles_any"],
        "cycles_import_time": graph["cycles_import_time"],
        "graph_any": graph["graph_any"],
        "graph_import_time": graph["graph_import_time"],
        "same_name_pairs_ratio_at_least_0_6": pairs,
        "same_name_pairs_ratio_at_least_0_8": [p for p in pairs if p["ratio"] >= 0.8],
        "behavior": _behavior(),
        "mcp": _mcp_handlers(),
    }


def main() -> None:
    warnings.filterwarnings("ignore")
    json.dump(build_report(), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
