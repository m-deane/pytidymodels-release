"""#222 gdist helpers and as-of contracts. stdlib + numpy; no pandas / Plotly.

``save_plotly`` used to gate traces with boolean ``or`` on coordinates. Numpy
arrays raise ``ValueError`` on ``bool(array)``, so residual and forecast plots
died after the first successful execute. ``execute_notebooks.ASOF_ORDER`` is
the only as-of run list — a glob would race the vintage cache, and a missing
name would silently skip a chapter. Invoke with ``--noconftest`` when the
root conftest cannot import pandas.
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
GDIST = REPO / "notebooks" / "gdist"
GDISTLIB = GDIST / "gdistlib.py"
EXECUTE = GDIST / "execute_notebooks.py"
ASOF = GDIST / "asof"


def _nb_text(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for cell in nb["cells"]:
        source = cell.get("source", "")
        chunks.append("".join(source) if isinstance(source, list) else source)
    return "\n".join(chunks)


def _asof_order() -> list[str]:
    tree = ast.parse(EXECUTE.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "ASOF_ORDER":
                return ast.literal_eval(node.value)
    raise AssertionError("ASOF_ORDER not found in execute_notebooks.py")


def _load_gdistlib() -> dict:
    """Exec gdistlib with a pandas stub so PARENTS / record_belief / save_plotly load."""
    sys.modules.setdefault("pandas", types.ModuleType("pandas"))
    ns: dict = {"__name__": "gdistlib", "__file__": str(GDISTLIB)}
    exec(compile(GDISTLIB.read_text(encoding="utf-8"), str(GDISTLIB), "exec"), ns)
    return ns


class TestSavePlotlyNumpyTraces(unittest.TestCase):
    def test_numpy_coordinates_are_not_boolean_ored(self) -> None:
        """The pre-#222 ``if x or y`` form raises on a length-3 float array."""
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([4.0, 5.0, 6.0])
        with self.assertRaises(ValueError):
            bool(x or y)
        self.assertFalse(x is None or y is None)

    def test_save_plotly_plots_numpy_traces_and_skips_none(self) -> None:
        mpl = types.ModuleType("matplotlib")
        mpl.use = lambda *a, **k: None
        plt = types.ModuleType("matplotlib.pyplot")
        plt.plots = []

        def _figure(*a, **k):
            return None

        def _plot(xs, ys, label=""):
            plt.plots.append((list(xs), list(ys), label))

        class _MplFig:
            suptitle = tight_layout = savefig = lambda self, *a, **k: None

        plt.figure = _figure
        plt.plot = _plot
        plt.subplots = lambda *a, **k: (_MplFig(), [[object()]])
        plt.sca = lambda *a, **k: None
        plt.close = lambda *a, **k: None
        saved_mpl = sys.modules.get("matplotlib")
        saved_plt = sys.modules.get("matplotlib.pyplot")
        sys.modules["matplotlib"] = mpl
        sys.modules["matplotlib.pyplot"] = plt

        class Trace:
            def __init__(self, x, y, name="series"):
                self.x = x
                self.y = y
                self.name = name

        class Fig:
            def __init__(self, data):
                self.data = data

            def write_html(self, path, include_plotlyjs=None):
                Path(path).write_text("<html/>", encoding="utf-8")

        try:
            ns = _load_gdistlib()
            with tempfile.TemporaryDirectory() as tmp:
                figures = Path(tmp) / "figures"
                ns["FIGURES"] = figures
                fig = Fig(
                    [
                        Trace(np.array([1.0, 2.0]), np.array([3.0, 4.0]), "kept"),
                        Trace(None, np.array([9.0]), "dropped-x"),
                        Trace(np.array([1.0]), None, "dropped-y"),
                        Trace(np.array([]), np.array([]), "empty"),
                    ]
                )
                paths = ns["save_plotly"](fig, "numpy-trace")
                self.assertTrue(Path(paths["html"]).is_file())
                self.assertEqual(Path(paths["html"]).name, "numpy-trace.html")
        finally:
            if saved_mpl is None:
                sys.modules.pop("matplotlib", None)
            else:
                sys.modules["matplotlib"] = saved_mpl
            if saved_plt is None:
                sys.modules.pop("matplotlib.pyplot", None)
            else:
                sys.modules["matplotlib.pyplot"] = saved_plt
        self.assertEqual(len(plt.plots), 1)
        self.assertEqual(plt.plots[0][2], "kept")
        self.assertEqual(plt.plots[0][1], [3.0, 4.0])


class TestBeliefAndParents(unittest.TestCase):
    def test_parent_recovery_splits_true_and_false_positives(self) -> None:
        ns = _load_gdistlib()
        recovered = ns["parent_recovery"](["diesel_crack", "speculation_ratio", "wti"])
        self.assertEqual(recovered["true_positive_parents"], ["diesel_crack"])
        self.assertEqual(
            recovered["false_positive_non_parents"],
            ["wti", "speculation_ratio"],
        )
        self.assertNotIn("target", ns["PARENTS"])

    def test_record_belief_rejects_unknown_track_and_merges_shards(self) -> None:
        ns = _load_gdistlib()
        with self.assertRaises(ValueError) as err:
            ns["record_belief"]("holdout", "01.ipynb", {})
        self.assertIn("final", str(err.exception))
        self.assertIn("asof", str(err.exception))

        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            ns["STATE"] = state
            dest = ns["record_belief"](
                "asof",
                "01-eda-as-of-date.ipynb",
                {"claims_supported": ["leak-closed"]},
            )
            shard = state / "shards" / "asof" / "01-eda-as-of-date.ipynb.json"
            self.assertTrue(shard.is_file())
            self.assertEqual(dest, state / "belief_asof.json")
            merged = json.loads(dest.read_text(encoding="utf-8"))
            self.assertEqual(
                merged["01-eda-as-of-date.ipynb"]["claims_supported"],
                ["leak-closed"],
            )
            self.assertEqual(
                merged["01-eda-as-of-date.ipynb"]["notebook"],
                "01-eda-as-of-date.ipynb",
            )


class TestExecuteAsofOrder(unittest.TestCase):
    def test_vintage_structure_runs_before_eda_and_covers_every_asof_notebook(self) -> None:
        order = _asof_order()
        self.assertEqual(order[0], "28-2-vintage-data-structure.ipynb")
        self.assertLess(
            order.index("28-2-vintage-data-structure.ipynb"), order.index("01-eda-as-of-date.ipynb")
        )
        on_disk = sorted(path.name for path in ASOF.glob("*.ipynb"))
        self.assertEqual(sorted(order), on_disk)

    def test_missing_asof_notebook_is_fail_closed(self) -> None:
        source = EXECUTE.read_text(encoding="utf-8")
        self.assertIn('raise SystemExit(f"missing as-of notebooks: {missing}")', source)
        self.assertIn("return 1 if failures else 0", source)


class TestAsofLookaheadAndPlotContracts(unittest.TestCase):
    def test_eda_and_structure_assert_no_future_as_of(self) -> None:
        eda = _nb_text(ASOF / "01-eda-as-of-date.ipynb")
        structure = _nb_text(ASOF / "28-2-vintage-data-structure.ipynb")
        self.assertIn('snap["as_of_date"].max() <= pd.Timestamp(stamp)', eda)
        self.assertIn('set(snap["group"]) == {"GOE_NW", "GOE_MED"}', eda)
        self.assertIn('snap["as_of_date"].max() <= pd.Timestamp("2022-06-01")', structure)
        self.assertIn("vintage_date", structure)
        self.assertIn('group_col="group"', structure)

    def test_residual_and_forecast_plots_pass_the_workflow_id(self) -> None:
        residual = _nb_text(ASOF / "28-6g-plot-residual-diagnostics.ipynb")
        forecast = _nb_text(ASOF / "28-6h-plot-forecast-vs-actual.ipynb")
        self.assertIn("workflow_id = results.workflow_ids[0]", residual)
        self.assertIn("plot_residual_diagnostics(results, workflow_id, show=False)", residual)
        self.assertIn("workflow_id = results.workflow_ids[0]", forecast)
        self.assertIn("plot_forecast_vs_actual(results, workflow_id, show=False)", forecast)

    def test_comparison_matrix_fits_null_model_against_linear(self) -> None:
        matrix = _nb_text(ASOF / "28-6i-plot-model-comparison-matrix.ipynb")
        self.assertIn("from py_parsnip import linear_reg, null_model", matrix)
        self.assertIn('"null": null_model()', matrix)

    def test_grouped_backtest_records_pooled_collapse(self) -> None:
        grouped = _nb_text(ASOF / "28-9-grouped-panel-backtest.ipynb")
        # The pooled VintageCV (no group_by) on panel data is refused by the library; the
        # notebook must catch that refusal and record it, then use the group-aware path.
        pooled_block = grouped.split("try:")[1].split("except ValueError")[0]
        aware_block = grouped.split("aware = VintageCV(")[1].split("aware_counts")[0]
        self.assertIn("VintageCV(", pooled_block)
        self.assertNotIn("group_by=", pooled_block)
        self.assertIn("except ValueError as exc", grouped)
        self.assertIn('group_col="group"', aware_block)
        self.assertIn("fit_backtests_grouped(", grouped)
        self.assertIn("pooled VintageCV on panel data was refused", grouped)
        self.assertIn("pooled VintageCV on panel data was not refused", grouped)
        self.assertIn("group_by VintageCV did not keep both groups", grouped)


if __name__ == "__main__":
    unittest.main()


class TestEnsureVintageDropsOutcomeAlias(unittest.TestCase):
    def test_cached_vintage_without_alias_column(self) -> None:
        """A cache written before load_gdist dropped the alias must not leak it.

        ``target_gasoil_spread_m2m3`` is a copy of ``target``; leaving it makes
        ``target ~ .`` train on the outcome (found by e2e-03).
        """
        import tempfile

        import pandas as pd  # real pandas, imported before the gdistlib exec

        ns = _load_gdistlib()
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "vintage.parquet"
            pd.DataFrame(
                {"date": [1, 2], "target": [1.0, 2.0], ns["TARGET_RAW"]: [1.0, 2.0]}
            ).to_parquet(cache)
            ns["VINTAGE_PATH"] = cache
            out = ns["ensure_vintage"]()
        self.assertNotIn(ns["TARGET_RAW"], out.columns)
        self.assertIn("target", out.columns)


class TestSavePlotlyTraceTypes(unittest.TestCase):
    def _run(self, traces, fig=None):
        import importlib.util
        import warnings

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import plotly.graph_objects as go

        spec = importlib.util.spec_from_file_location("gdistlib_real", GDISTLIB)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        calls: list[str] = []
        originals = {n: getattr(plt, n) for n in ("bar", "barh", "plot", "imshow")}
        try:
            for name, orig in originals.items():
                setattr(
                    plt,
                    name,
                    (lambda n, o: lambda *a, **k: (calls.append(n), o(*a, **k))[1])(name, orig),
                )
            fig = fig if fig is not None else go.Figure(traces)
            fig.write_image = lambda *a, **k: (_ for _ in ()).throw(ValueError("no kaleido"))
            with tempfile.TemporaryDirectory() as tmp:
                mod.FIGURES = Path(tmp)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    paths = mod.save_plotly(fig, "x")
                self.assertGreater(Path(paths["png"]).stat().st_size, 0)
        finally:
            for name, orig in originals.items():
                setattr(plt, name, orig)
        return calls, caught

    def test_bar_uses_bar_not_plot(self) -> None:
        import plotly.graph_objects as go

        calls, _ = self._run([go.Bar(x=["a", "b"], y=[1, 2])])
        self.assertEqual(calls, ["bar"])

    def test_heatmap_uses_imshow(self) -> None:
        import plotly.graph_objects as go

        calls, _ = self._run([go.Heatmap(z=[[1, 2], [3, 4]])])
        self.assertEqual(calls, ["imshow"])

    def test_bar_and_heatmap_together(self) -> None:
        import plotly.graph_objects as go

        calls, _ = self._run([go.Bar(x=["a", "b"], y=[1, 2]), go.Heatmap(z=[[1, 2], [3, 4]])])
        self.assertEqual(sorted(calls), ["bar", "imshow"])

    def test_mixed_axis_subplots_save_png(self) -> None:
        import pandas as pd
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(rows=1, cols=2)
        dates = pd.to_datetime(["2024-01-05", "2024-02-05", "2024-03-05"])
        fig.add_trace(go.Scatter(x=dates, y=[1.0, 0.5, 2.5], name="equity"), row=1, col=1)
        fig.add_trace(go.Bar(x=["random"], y=[0.3]), row=1, col=2)
        fig.add_trace(go.Bar(x=["signal"], y=[1.2]), row=1, col=2)
        fig.add_vline(x=pd.Timestamp("2024-02-01"), row=1, col=1)
        calls, _ = self._run(list(fig.data), fig=fig)
        self.assertEqual(sorted(calls), ["bar", "bar", "plot"])

    def test_horizontal_bar_uses_barh(self) -> None:
        import plotly.graph_objects as go

        calls, _ = self._run([go.Bar(x=[0.5, 0.2], y=["m1", "m2"], orientation="h")])
        self.assertEqual(calls, ["barh"])

    def test_none_gaps_in_bar_and_heatmap(self) -> None:
        import plotly.graph_objects as go

        calls, _ = self._run(
            [
                go.Bar(x=["a", "b", "c"], y=[1, None, 3]),
                go.Heatmap(z=[[1, None], [None, 4]]),
            ]
        )
        self.assertEqual(sorted(calls), ["bar", "imshow"])

    def test_scatter_keeps_real_x_and_unknown_type_warns(self) -> None:
        import plotly.graph_objects as go

        calls, caught = self._run(
            [go.Scatter(x=[10, 20], y=[1, 2]), go.Pie(values=[1, 2], labels=["a", "b"])]
        )
        self.assertEqual(calls, ["plot"])
        self.assertTrue(any("pie" in str(w.message) for w in caught))


class TestLoadOrFitBacktestGrouped(unittest.TestCase):
    def test_uses_grouped_backtest_not_per_group_loop(self) -> None:
        text = GDISTLIB.read_text(encoding="utf-8")
        body = text.split("def load_or_fit_backtest")[1].split("\ndef ")[0]
        self.assertIn("fit_backtests_grouped", body)
        self.assertNotIn('.groupby("group"', body)
        self.assertIn('group_col="group"', body)
