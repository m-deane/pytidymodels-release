# `_md` notebook corpus

These notebooks are a commodities / refinery forecasting-desk workbench against
the installed py-tidymodels library. Numbering is **this directory's own
sequence** — it does **not** map to `textbook/textbook/chapters/` (01–37).
The 10–21 gap is intentional; do not fill it.

## Optional extras

Install extras before running the notebooks that import them. Seaborn is **not**
a repo extra (the six panel / grouped-workflowset notebooks no longer import it).

| Library / import | Extra | Notebooks |
|---|---|---|
| `prophet` / `neuralprophet` | `[timeseries]` | `01`, `03-grouped`, `03-tune`, `35` |
| `shap` | `[interpret]` | `02_grouped-fs`, `05-all` |
| `dash` | `[dashboard]` | `07-complete`, `07_demo` |
| `torch` | `[rl]` | `09` |
| `ruptures` | `[regime]` | `02` |
| `mlflow` | `[mlflow]` | `28`, `39` (self-skip if absent) |
| `seaborn` | *not an extra* | removed (R-N07) |
| `py-trelliscope2` | third-party, not a repo extra | `07-trelliscope_*`. The import raises `ImportError` with the install and CI facts when the package is missing. `app.run()` runs only if `TRELLISCOPE_SERVE=1` (R-L04). |

Smoke execution (no prophet/torch):

```bash
pip install -e ".[dev,notebooks]"
pytest tests/test_notebooks/test_smoke_execute.py tests/test_architecture/test_notebook_corpus.py -q
```

The `[notebooks]` extra is the **runner** (`nbclient` / `nbformat`). It does not
pull prophet or torch.

## Trelliscope CI skip

`.github/workflows/notebooks.yml` runs
`tests/test_notebooks/test_smoke_execute.py`. That file's `SMOKE` list is
`08-recipe-combinations-example.ipynb` and `32-recipe-steps-selection.ipynb`.
`07-trelliscope_visualization_gallery.ipynb` is not in the list. An unguarded
Dash `app.run()` (ports 8070 and 8051) blocks nbconvert, which is why the
gallery stays out of that job. The notebook now calls `app.run()` only when
`TRELLISCOPE_SERVE=1`. py-trelliscope2 is still not installed in CI, and the
import cell raises `ImportError` that names this skip when the package is
missing. The viewer is a notebook plus a Dash/HTML export. It is not part of
the React dashboard.

## Synthetic data

`__data/generate_gdist_fvm_synthetic.py` writes `gdist_fvm_synthetic.csv` with a
`group` column (`GOE_NW` / `GOE_MED`) so notebooks `05-forecasting-example-fs-*`
and `06-vintage-backtest-goe-example` can call `fit_nested(group_col='group')`.

## MCP companion

`43-mcp-tools-eda.ipynb` is the `_md` companion to
`examples/42_mcp_tools_eda_feature_selection.ipynb`. It calls py_mcp tools
programmatically (not via the MCP protocol).
