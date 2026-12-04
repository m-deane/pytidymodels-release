# Textbook impact from the py_story review

## What changed

`check_enhanced_narrative(original, enhanced, required_headers=None, strict=False)` keeps that signature. It now reads a leading dot (`.99`), an exponent (`1.25e3`, `1.25e-3`), and underscore groups (`1_250`) as the value they spell. `82%` is still the number 82, so a rewrite of `0.82` as `82%` is still refused. A spelled number such as "ninety" is still not a number.

`ModelStory.sensitivity_caveats(methods=None, n_bins=20)` returns a list of dicts. Each dict is what `py_sensitivity.sensitivity_caveats` returns, plus a `method` key. The default methods are `"pfi"`, `"pdp"`, and `"ale"`. Importance and relationship analysis still call `sensitivity(..., caveats=False)`, so a long fit does not run the correlation scan. You ask for the notes with this method.

`ModelStory.export_json(output_path="model_story.json", top_n=10, include_summary=True, include_feature_stories=True)` writes a JSON file and returns the path. `story_to_dict(story, *, top_n=10, include_summary=True, include_feature_stories=True)` builds the same record. `generate_json_report(story, output_path, *, top_n=10, include_summary=True, include_feature_stories=True)` writes it. Both functions are in `py_story.export`. The record has `target`, `model_type`, `n_rows`, `importance`, and `sensitivity_caveats`. The summary and feature stories are included unless you turn them off. There are no figures in the file.

The HTML report escapes narrative text, feature names, recommendations, the title, and the target `<meta>` attribute. A feature name is no longer repeated in an HTML comment. The importance CSS class stays one of `critical`, `moderate`, or `minor`. When `sensitivity_caveats()` returns a list, the recommendations block prints the messages under "Sensitivity notes".

## Chapters, quickstarts and API pages that are now wrong or incomplete

`textbook/textbook/chapters/75-story-reports-narrative-safety.md` says: "It pulls every number out of both texts with a regex, normalises each one (`repr(abs(float(...)))`), and flags any number in the rewrite that isn't in the source." That description never shows `.99`, `1.25e3`, or `1_250`. The section "What the guard misses" is still right that "ninety percent" is not a number to the regex. Add the three spellings beside the comma example, and keep the refusal of `82%`.

The same chapter says `story.export_report(path)` calls `generate_html_report`, and it lists HTML, PDF, and PowerPoint as the exporters. `export_json` and `story_to_dict` are absent from that list. `hasattr(story, "export_pptx")` is still `False`. `generate_pptx_report` still raises `ImportError` when `python-pptx` is missing. A PDF request without WeasyPrint still writes HTML and returns that path.

`textbook/textbook/sphinx/user_guide/storytelling.md` says the exporters are HTML, PDF, and PowerPoint. Same gap: no JSON record.

`textbook/textbook/sphinx/api/story.md` shows `story.export_report('model_report.html')` and does not mention `export_json` or `sensitivity_caveats`.

`textbook/textbook/quickstart/MODEL_STORYTELLING_GUIDE.md` does not describe the guard or the exporters, so those paragraphs are not wrong. It also never mentions the JSON record.

`textbook/textbook/chapters/27-model-storytelling-and-reporting.md` does not mention `check_enhanced_narrative`. Nothing in that chapter has to move because of this change.

## New sections worth writing

**A JSON record of the story.** After the HTML page in chapter 75, show `story_to_dict` on a 40-row line `y = 2x + 1`. The record names the target, the model, the row count, one importance row for `x`, and the sensitivity notes. On this frame the first note is `small_sample`, because 40 rows is under the 100-row line in `sensitivity_caveats`. The message is "Only 40 rows; rankings and curves can change with a different sample." The file has no figures, so a caller can return it without scraping the narrative. `py_mcp/tools/advanced.py` still builds its own markdown. That call site was left alone.

This is the run:

```python
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
from py_parsnip import linear_reg
from py_story import ModelStory
from py_story.export import story_to_dict
from py_story.export.html_report import _format_narrative_to_html
from py_story.llm import check_enhanced_narrative
from py_workflows import workflow

print(
    "changed",
    check_enhanced_narrative("RMSE 1.25.", "RMSE 1.25e3.").ok,
    check_enhanced_narrative("RMSE 1.25.", "RMSE 1.25e3.").new_numbers,
)
print("same", check_enhanced_narrative("RMSE 1250.", "RMSE 1.25e3.").ok)
print(
    "dot",
    check_enhanced_narrative("R-squared 0.82.", "R-squared .99.").ok,
    check_enhanced_narrative("R-squared 0.82.", "R-squared .99.").new_numbers,
)
print(_format_narrative_to_html("RMSE < 0.5.\n\n<script>alert(1)</script>"))

frame = pd.DataFrame(
    {"x": [float(i) for i in range(40)], "y": [2.0 * i + 1.0 for i in range(40)]}
)
fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)
story = ModelStory(fit, frame, "y")
payload = story_to_dict(story, include_summary=False, include_feature_stories=False)
print(payload["target"], payload["n_rows"], payload["model_type"])
print(payload["importance"])
print([(n["method"], n["code"], n["message"]) for n in payload["sensitivity_caveats"]])
```

The run printed `changed False ['1.25e3']`, `same True`, and `dot False ['.99']`. The HTML was `<p>RMSE &lt; 0.5.</p>` and `<p>&lt;script&gt;alert(1)&lt;/script&gt;</p>`. The record was `target y`, `n_rows 40`, `model_type linear_reg`, importance `x` with coefficient `2.0`, share `1.0`, category `critical`. The notes were `small_sample` for `pfi`, `pdp`, and `ale`, plus `sparse_ale_bins` ("40 rows over 20 bins is ~2.0 rows per bin").

## Figures that would help

A four-row table in chapter 75 is enough. Columns: source, rewrite, result. Rows: `RMSE 1.25` rewritten as `1.25e3` (refused), `RMSE 1250` rewritten as `1.25e3` (kept), `R-squared 0.82` rewritten as `.99` (refused), `R-squared 0.82` rewritten as `82%` (still refused).

## Where the plots overlap py_visualize

The plot functions stayed in `py_story`. `py_story/visualizations/themes.py` already re-exports `py_visualize.themes`. The other pairs take different arguments, so a wrapper would break callers.

| py_story function | File | py_visualize counterpart | Difference |
|---|---|---|---|
| `plot_residuals_vs_fitted`, `plot_qq`, `plot_residual_histogram`, `plot_scale_location`, `plot_residual_diagnostics_panel` | `py_story/visualizations/residual_plots.py` (838 lines) | `plot_residuals` in `py_visualize/residuals.py` | Story takes an outputs frame (`fitted`, `residuals`) and can draw a loess curve and mark outliers. Visualize takes a fit and `plot_type`. |
| `plot_model_metrics_comparison` | `py_story/visualizations/model_comparison.py` | `plot_model_comparison` in `py_visualize/comparison.py` | Story takes a dict of model id to stats frame. Visualize takes a list of stats frames plus names. |
| `plot_importance` | `py_story/visualizations/importance_plots.py` | none | No importance bar chart under `py_visualize`. |
| `apply_theme` and the theme table | `py_story/visualizations/themes.py` (30 lines) | `py_visualize.themes` | Already a re-export. |
| `create_dash_app` | `py_story/dash/` (531 lines) | `py_visualize/dash/` (27,260 lines, of 33,789 in that package) | The story app walks one `ModelStory`. The visualize app is the model health dashboard. `py_visualize/dash/callbacks/model_comparison_cb.py` imports `ModelStory` when that module loads. `import py_story` does not import `py_visualize`. |
