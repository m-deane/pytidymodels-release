# Chapter 156: Reports and narrative safety

A report leaves the room and people act on it. The desk head forwards the deck, someone lifts one slide into a board pack, and a sentence the model never earned ends up as a reason to move inventory.

So everything in the file has to be something the model can back. This chapter turns the boosted pump-price story from Chapters 152 and 153 to 155 into HTML and PowerPoint, then reads what came out with a sceptic's eye.

If you have to act on a report, here's the short version. The exporters work and need nothing exotic, but a "PDF" without `weasyprint` is an HTML file, and the returned path says so.

Every line labelled causal, "likely causal" or "actionable lever" came from a dictionary you typed or from a feature's name, never from the data, unless your recipe ran a causal discovery step. And the guard that checks LLM rewrites catches new numbers and dropped headers; by default it lets "is associated with" become "drives" without a murmur, and `strict=True` is the switch that stops that.

If you build the reports, the rest of the chapter runs each exporter in a temporary folder, traces `domain_knowledge` from a dict entry to an "ACTIONABLE LEVERS" paragraph, reads `check_enhanced_narrative()` line by line, and ends with a short pre-send check you can run on any narrative.

## Learning Objectives

- Export a story to HTML, PDF (and its HTML fallback) and PPTX in a temporary directory and inspect the result
- Label features causal or predictor-only with `distinguish_causal_predictive()` and explain where the library's causal evidence comes from
- Show how `domain_knowledge` and recipe lag columns turn into "LIKELY CAUSAL" and "ACTIONABLE LEVERS"
- Check an LLM rewrite with `check_enhanced_narrative()`, with and without `strict=True`, and name what it still doesn't catch
- Describe `NarrativeEnhancer` and the Dash app from source, with what each needs installed
- Write a pre-send check for a model narrative

## The scenario

The data are **synthetic**: every column comes from a seeded random number generator, so each number in this chapter reruns exactly. Nothing here is a real pump price.

Retail gasoline (cents/gal) is modelled weekly over 260 weeks from Brent, the RBOB crack, US gasoline stocks, refinery utilisation and demand. Below 222 million bbl of stocks a convex tight-stock premium kicks in, and demand has no effect in the generator. The first 208 weeks are `train` and the last 52 are `test`.

```python
import numpy as np, pandas as pd
from py_parsnip import linear_reg, rand_forest, boost_tree
from py_rsample import vfold_cv
from py_workflows import workflow
from py_workflowsets import WorkflowSet

rng = np.random.default_rng(1307)
n = 260                                                              # 5 years of weekly data
week = pd.date_range("2020-01-06", periods=n, freq="W-MON")
season = np.sin(2 * np.pi * (np.arange(n) - 10) / 52.0)              # peaks in the driving season
brent = 72.0 + 8.0 * np.sin(np.arange(n) / 23.0) + rng.normal(0, 3.0, n)   # Brent, $/bbl
crack = 22.0 + 9.0 * season + rng.normal(0, 3.0, n)                  # RBOB crack, $/bbl
stocks = 232.0 - 12.0 * season + rng.normal(0, 6.0, n)               # US gasoline stocks, million bbl
util = np.clip(90.0 + 3.0 * season + rng.normal(0, 2.0, n), 78, 97)  # refinery utilisation, %
demand = 8.9 + 0.5 * season + rng.normal(0, 0.15, n)                 # gasoline demand, million b/d
retail = (95.0 + 2.38 * brent + 1.9 * crack - 0.35 * (stocks - 232.0)
          + 1.4 * np.clip(222.0 - stocks, 0, None) ** 1.5               # tight-stock premium
          - 1.2 * (util - 90.0) + rng.normal(0, 4.0, n))                # retail gasoline, cents/gal
gasoline = pd.DataFrame({"week": week, "retail": retail, "brent": brent, "crack": crack,
                         "stocks": stocks, "util": util, "demand": demand})
units = {"brent": "$/bbl", "crack": "$/bbl", "stocks": "million bbl", "util": "%",
         "demand": "million b/d", "retail": "cents/gal"}

train, test = gasoline.iloc[:208].copy(), gasoline.iloc[208:].copy()  # last 52 weeks held out
formula = "retail ~ brent + crack + stocks + util + demand"
specs = {"linear": linear_reg(),
         "forest": rand_forest(trees=300, min_n=5).set_mode("regression"),
         "boost": boost_tree(trees=300, tree_depth=3, learn_rate=0.05).set_mode("regression")}
fits = {name: workflow().add_formula(formula).add_model(spec).fit(train) for name, spec in specs.items()}
folds = vfold_cv(train, v=5, seed=1307)
wf_set = WorkflowSet.from_cross(formulas=[formula], models=specs)
print(gasoline.shape, len(train), len(test), len(folds))
print(gasoline[["retail", "brent", "stocks"]].describe().round(1).loc[["mean", "min", "max"]])
```

```text
(260, 7) 208 52 5
      retail  brent  stocks
mean   311.9   72.4   232.3
min    248.0   60.2   206.9
max    414.0   85.4   255.7
```

## From story to file

Every exporter takes a `ModelStory` and a path. Before you build one, decide 2 things, because the file inherits both.

First, the split the headline numbers come from. `evaluate(test, inplace=False)` returns a copy of the fit with the held-out rows added (`inplace=True`, today's default, mutates the fit and returns it), and the executive summary's default `split="test"` then quotes them. Second, the rows importance is scored on: `data=train` here, so the importance table is in-sample.

py_story also prints `UserWarning`s on stderr (SHAP isn't installed, so it falls back to permutation importance, and `py_sensitivity` switches `perturb="raw"` to `"baked"` on a formula fit). They don't change the numbers, so this chapter silences them once.

```python
import os, re, tempfile, warnings
from py_story import ModelStory
from py_story.export import generate_html_report, generate_pdf_report, generate_pptx_report

warnings.filterwarnings("ignore", category=UserWarning)
boost = fits["boost"].evaluate(test, inplace=False)   # a copy of fits["boost"] with a test split
story = ModelStory(boost, train, "retail", feature_units=units)
imp = story.analyze_importance()
print(imp[["feature", "importance", "rank", "importance_category"]].round(3))
```

```text
  feature  importance  rank importance_category
0   crack       0.629     1            critical
1   brent       0.600     2            moderate
2  stocks       0.312     3            moderate
3    util       0.015     4               minor
4  demand       0.004     5               minor
```

That's the cached table every exporter reads. The HTML report is the fullest file: it calls `generate_executive_summary()`, the causal classification, 5 feature stories and 3 plotly figures, and writes them into one page. The chart data sit in the page, but by default the plotly library itself loads from `cdn.plot.ly`, so a reader with no internet access sees the text and blank chart panels. `offline=True` inlines plotly.js instead, which makes the file about 3.5 MB bigger and lets it travel as a single file.

```python
with tempfile.TemporaryDirectory() as tmp:
    html_path = generate_html_report(story, os.path.join(tmp, "retail_story.html"))
    page = open(html_path, encoding="utf-8").read()
    print(os.path.basename(html_path), f"{os.path.getsize(html_path) / 1024:.0f} KB")
    for h2 in re.findall(r"<h2[^>]*>(.*?)</h2>", page):
        print(" -", h2)
    print("test R² in headline:", "R² = 0.90" in page, "| generated stamp:", "Generated" in page)
    print("loads plotly from the CDN:", "cdn.plot.ly" in page)
    offline_path = generate_html_report(story, os.path.join(tmp, "retail_story_offline.html"), offline=True)
    offline_page = open(offline_path, encoding="utf-8").read()
    print(os.path.basename(offline_path), f"{os.path.getsize(offline_path) / 1024 / 1024:.1f} MB",
          "| loads plotly from the CDN:", "cdn.plot.ly/plotly" in offline_page)
```

```text
retail_story.html 64 KB
 - Table of Contents
 - Executive Summary
 - Feature Importance & Causal Evidence
 - Causal vs Predictive Analysis
 - How Each Feature Affects the Target
 - Feature-Target Relationships
 - Interactive Dashboard
 - Recommendations & Caveats
test R² in headline: True | generated stamp: True
loads plotly from the CDN: True
retail_story_offline.html 4.7 MB | loads plotly from the CDN: False
```

`story.export_report(path)` is the same function under a method name: it calls `generate_html_report(self, output_path=..., title=..., include_code=...)` and nothing else. Its default path is `"model_story_report.html"` in the working directory, so always pass one.

The page carries a timestamp, so 2 exports of the same story differ by a few bytes of text. When you compare 2 versions, diff the narrative text.

> **Note:** `include_code=True` adds a "Code Appendix" with a short template (`story = ModelStory(fit, data, 'retail')` and so on). It's the same generic snippet for every story; it doesn't record the split, the data or the `feature_units` you used.

## The PDF that comes back as HTML

`generate_pdf_report()` builds the HTML report in a temporary file and converts it with `weasyprint`. Without `weasyprint` (or its Pango libraries) it warns, swaps the extension of your path for `.html` and writes the HTML report there. The warning names the file it wrote, and the return value tells you which happened, so check it.

```python
with tempfile.TemporaryDirectory() as tmp:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pdf_path = generate_pdf_report(story, os.path.join(tmp, "retail_story.pdf"))
    print([str(w.message).replace(tmp, "<tmp>") for w in caught if "WeasyPrint" in str(w.message)])
    print("returned:", os.path.basename(pdf_path), "| folder:", sorted(os.listdir(tmp)))

    upper = generate_pdf_report(story, os.path.join(tmp, "desk_report.PDF"))
    print("returned:", os.path.basename(upper), "| starts with:", open(upper).read(16).strip())
```

```text
["WeasyPrint is not available (No module named 'weasyprint'). Install with: pip install weasyprint (and Pango). Wrote an HTML report to '<tmp>/retail_story.html' instead of '<tmp>/retail_story.pdf'; the returned path is the file that was written."]
returned: retail_story.html | folder: ['retail_story.html']
returned: desk_report.html | starts with: <!DOCTYPE html>
```

You asked for `retail_story.pdf` and got `retail_story.html`. That's a fair fallback if your pipeline reads the return value. A script that attaches `"retail_story.pdf"` to an email by name finds no such file.

The swap replaces the extension whatever its case, so `desk_report.PDF` comes back as `desk_report.html` as well, and a path with no extension gets `.html` added. HTML never lands in a file named like a PDF.

`variable_report(output="pdf")` from Chapter 155 follows the same policy now: without the package it warns and returns the HTML string instead of PDF bytes, and the type tells you which one arrived. If you need a real PDF, install the report extra (`pip install -e ".[report]"`) and check `pdf_path.endswith(".pdf")` before you send.

## A deck from the story

`generate_pptx_report()` needs `python-pptx` and raises `ImportError` without it. Its `theme` argument (default `"emerald_dark"`) is passed to the slide helpers. The structure is a title slide, the executive summary (split over as many slides as it needs), an importance chart, the causal classification, one slide per top-3 feature story, and recommendations.

```python
from pptx import Presentation

with tempfile.TemporaryDirectory() as tmp:
    deck_path = generate_pptx_report(story, os.path.join(tmp, "retail_story.pptx"))
    print(os.path.basename(deck_path), f"{os.path.getsize(deck_path) / 1024:.0f} KB")
    deck = Presentation(deck_path)
    for i, slide in enumerate(deck.slides, 1):
        print(i, slide.shapes.title.text)
    summary_slides = [sl for sl in deck.slides if sl.shapes.title.text.startswith("Executive Summary")]
    sizes = [len(sl.placeholders[1].text_frame.text) for sl in summary_slides]
    boxes = [sh for sl in summary_slides for sh in sl.shapes if sh.has_text_frame]
    print("summary slides:", len(summary_slides), "| characters per slide:", sizes,
          "| empty text frames:", sum(not b.text_frame.text for b in boxes),
          "| overlay text boxes:", sum(sh.shape_type == 17 for sl in summary_slides for sh in sl.shapes))
```

```text
retail_story.pptx 47 KB
1 Retail Model Story
2 Executive Summary (1 of 5)
3 Executive Summary (2 of 5)
4 Executive Summary (3 of 5)
5 Executive Summary (4 of 5)
6 Executive Summary (5 of 5)
7 Feature Importance
8 Causal vs Predictive Analysis
9 Feature Deep Dive: Crack
10 Feature Deep Dive: Brent
11 Feature Deep Dive: Stocks
12 Recommendations
summary slides: 5 | characters per slide: [937, 689, 1064, 1000, 233] | empty text frames: 0 | overlay text boxes: 0
```

The executive-summary slides are `generate_executive_summary(max_features=5)` with the default test split, so the deck quotes the held-out R² and names all 5 predictors. That's the right default.

The summary used to go into one 14-point text box as a single paragraph, with the layout's own body placeholder left empty, and a few thousand characters ran off the bottom of the slide. It's now cut at section and sentence boundaries into slides of about 1,200 characters or fewer (here 5 slides, from 233 to 1,064 characters) and written into the layout's body placeholder, titled "Executive Summary (1 of N)". That leaves no empty placeholder and no overlay box. Read each slide anyway: 1,200 characters at 14 points is a full slide, and a title that says "(2 of 4)" doesn't make a long summary short.

> **Note:** `ModelStory` has `export_report()` for HTML. PDF and PowerPoint are functions in `py_story.export`, `generate_pdf_report()` and `generate_pptx_report()`. The story has no methods for them (`hasattr(story, "export_pptx")` is `False`).

## Causal or predictor-only

Now the part that decides whether a report is safe to send. Every feature in a story gets a causal label, and the label changes the words the narratives use.

`distinguish_causal_predictive()` builds a `CausalAnalyzer` and asks it about each feature in the importance table. The analyzer checks 3 sources in order: your `domain_knowledge` dict, then a causal graph pulled from `pcmci` or `varlingam` recipe steps, then the lag columns that the fit's own `step_lag` recipe steps built.

```python
classes = story.distinguish_causal_predictive()
print(classes[["feature", "causal_evidence", "causal_source", "causal_strength"]])
print(classes.loc[0, "description"])
print(classes.loc[0, "recommendation"])
```

```text
  feature causal_evidence causal_source  causal_strength
0   crack            none          none              0.0
1   brent            none          none              0.0
2  stocks            none          none              0.0
3    util            none          none              0.0
4  demand            none          none              0.0
Correlation only, causality not established
Communicate as PREDICTIVE ONLY. Use correlation language: 'predicts', 'correlates with', 'is associated with'. Warn that changing it may not change outcomes.
```

This workflow has a formula and no recipe, so there's no graph, no domain entry and no recipe lag column. Every feature is a predictor only, and the recommendation column says so in the words you'd want: "predicts", "is associated with", and a warning that changing the input may not change the outcome.

That's the correct answer for this model. A boosted tree fit on 208 weeks of observational data can tell you what Brent predicts. It can't tell you what happens to the pump price if someone moves Brent, because no one moved it on purpose in those 208 weeks.

Chapter 142 hit the same limit with sensitivity curves, which describe how the fitted model responds, and Chapter 119 with an optimum found on a fitted model.

The levels the analyzer can return are `strong` (a graph edge from a causal discovery step), `moderate` (a domain entry, or a column a recipe `step_lag` built) and `none`. The docstrings list only those three; `weak` appears in the type annotation and nothing returns it.

## How a desk view becomes a lever

Here's the path a sentence of opinion takes into a board pack. The desk believes inventory cover sets the prompt premium. Put that belief into `domain_knowledge` and rebuild the story on the same fit.

```python
desk = ModelStory(boost, train, "retail", feature_units=units,
                  domain_knowledge={"stocks": "Inventory cover sets the prompt premium (desk view)"})
desk.analyze_importance()
desk_classes = desk.distinguish_causal_predictive()
print(desk_classes[["feature", "causal_evidence", "causal_source", "causal_strength"]])
desk_summary = desk.generate_executive_summary(max_features=5)
for line in desk_summary.splitlines():
    if line.startswith("[LIKELY CAUSAL]"):
        print(line)
start = desk_summary.index("ACTIONABLE LEVERS:")
print(desk_summary[start:desk_summary.index("MODEL STRENGTHS")].strip())
print(desk.get_analysis_summary()["causal_features"])
```

```text
  feature causal_evidence causal_source  causal_strength
0   crack            none          none              0.0
1   brent            none          none              0.0
2  stocks        moderate        domain              0.7
3    util            none          none              0.0
4  demand            none          none              0.0
[LIKELY CAUSAL] stocks: stocks is a moderately important feature and ranks as the 3rd most important predictor, accounting for 20% of model influence — ranks near the median importance level, well below the dominant feature. Higher stocks is associated with lower retail, by about 42.46 over its effect curve. DOMAIN suggests likely causality — monitor and test before acting.
ACTIONABLE LEVERS:
Variables flagged as likely causal: stocks (domain knowledge). The flag comes from the evidence source in brackets, not from this model's fit, and changing these variables has not been tested. Treat them as candidates for an experiment, not as proven levers.
['stocks']
```

Nothing about the data changed: same fit, same importance, same 208 weeks.

One dictionary entry moved stocks to `moderate` with strength 0.7, put "[LIKELY CAUSAL]" in front of its driver line, and added an ACTIONABLE LEVERS section. That section keeps its header, because the dashboard's summary parser splits on it, but its body now says the variable is "flagged as likely causal", names the source in brackets (here "domain knowledge"), and adds that changing it "has not been tested" and that it is a "candidate for an experiment, not a proven lever". The `domain_knowledge` text is never checked against anything; the analyzer returns `moderate` as soon as the name is a key.

![Two horizontal bar charts of the same boosted model's permutation importance for crack, Brent, stocks, utilisation and demand. The bars are identical; in the right chart, built with one domain_knowledge line, stocks is coloured as causal_evidence moderate instead of none.](../images/ch75_causal_label_same_bars.png)

And the generator says the desk is half right. Stocks do enter retail directly, with the convex premium below 222 million bbl. But in this market stocks fall in the driving season when the crack rises and demand peaks. "Draw stocks and retail rises" holds in the generator only if nothing else moves with them.

A real desk can't draw national gasoline stocks to order anyway.

The exporters carry the label further. Both files below come from the desk story:

```python
with tempfile.TemporaryDirectory() as tmp:
    page = open(generate_html_report(desk, os.path.join(tmp, "desk.html")), encoding="utf-8").read()
    block = re.search(r'<div class="key-finding">(.*?)</div>', page, re.S).group(1)
    print(" ".join(re.sub(r"<[^>]+>", " ", block).split()))
    deck = Presentation(generate_pptx_report(desk, os.path.join(tmp, "desk.pptx")))
    last = [s.text_frame.text for s in deck.slides[-1].shapes if s.has_text_frame]
    print(last[0], "|", last[-1].splitlines()[0])
```

```text
Recommendation: Candidate Actions (Test Before Acting) Consider stocks as a candidate lever; test an intervention on a small scale before acting
Recommendations | stocks: Communicate as LIKELY CAUSAL with caveats. Use tentative language: 'likely affects', 'appears to influence'. Recommend testing before acting.
```

The HTML report files stocks under "Candidate Actions (Test Before Acting)" and calls it "a candidate lever", which matches an evidence level of `moderate` from one line you typed. The deck's recommendations slide prints the "LIKELY CAUSAL with caveats" recommendation and a testing caveat.

> **Warning:** Treat `domain_knowledge` as a label you're attaching, and say so in the report: "Desk view, untested: stocks set the prompt premium." If you want the library to find causal edges, Chapter 67 and the `pcmci`/`varlingam` recipe steps are where `strong` evidence comes from.

## Lag columns count as evidence

The third source is how a column was built. `classify_relationship(feature, fit, target_col, domain_knowledge=None)` runs one feature through the same analyzer, and the last check before `none` asks whether a `step_lag` step of the fit's own recipe produced a column with that name (`brent_lag_1` for `step_lag(["brent"], lags=[1])`). A name typed into a formula doesn't count, and neither does a name that merely looks like a lag.

```python
from py_recipes import recipe
from py_story.analysis import classify_relationship

lag_rec = recipe(train, formula).step_lag(["brent"], lags=[1]).step_naomit()
lag_fit = workflow().add_recipe(lag_rec).add_model(linear_reg()).fit(train)
for name in ["brent", "brent_lag_1", "brent_t-1", "flag_opec", "not_a_column"]:
    print(f"{name:13s} formula fit: {classify_relationship(name, fits['linear'], 'retail'):9s}"
          f" recipe fit: {classify_relationship(name, lag_fit, 'retail')}")
```

```text
brent         formula fit: none      recipe fit: none
brent_lag_1   formula fit: none      recipe fit: moderate
brent_t-1     formula fit: none      recipe fit: none
flag_opec     formula fit: none      recipe fit: none
not_a_column  formula fit: none      recipe fit: none
```

`brent_lag_1` is `moderate`, with the description "Built by a recipe lag step: temporal precedence suggests potential causality", only on the fit whose recipe built it. On the formula fit it's `none`, and so are the look-alikes. The old name pattern is gone: it called `brent_lag_1` moderate on a fit that has no such column, because the function never checked that the name was a column at all.

![Horizontal bars for five candidate column names, in two colours for the formula fit and the recipe fit. Only brent_lag_1 on the recipe fit reaches moderate causal evidence; every other bar is none.](../images/ch75_lag_evidence_by_name.png)

Temporal precedence is a necessary condition for a cause, nowhere near a sufficient one. Last week's Brent predicts this week's pump price because both follow the same crude cycle.

In a story built on a `step_lag` recipe, every column the lag step builds gets `moderate`, a "[LIKELY CAUSAL]" tag in KEY DRIVERS and a place in ACTIONABLE LEVERS (which lists up to 3), with the source shown as "recipe lag step". You can't manipulate last week.

## The narrative guard

py_story can hand its text to an LLM for a friendlier rewrite. Before a rewrite is accepted, `check_enhanced_narrative(original, enhanced, required_headers=None)` compares the 2 texts and returns a `NarrativeGuardResult` with `ok`, `new_numbers`, `missing_headers` and `reasons`, plus `new_causal_verbs` and `dropped_caveats` for `strict=True`.

The check is lexical and deterministic. It pulls every number out of both texts with a regex, normalises each one (`repr(abs(float(...)))`), and flags any number in the rewrite that isn't in the source. A second pattern reads a leading minus sign (ASCII or U+2212) that isn't glued to a word or digit, and flags a negative literal whose magnitude the source only ever writes without one. Then it checks that every header from `SUMMARY_SECTION_HEADERS` that appears in the source also appears in the rewrite.

An empty rewrite fails outright.

```python
from py_story.llm import check_enhanced_narrative, NarrativeGuardResult, SUMMARY_SECTION_HEADERS

src = "KEY DRIVERS:\nStocks is associated with lower retail. The model achieves R² = 0.90 on the test split."
rewrites = {
    "percent": "KEY DRIVERS:\nStocks is associated with lower retail. The model explains 90% of variance.",
    "no header": "Stocks is associated with lower retail. The model achieves R² = 0.90 on the test split.",
    "causal verb": "KEY DRIVERS:\nStocks drives retail lower. The model achieves R² = 0.90 on the test split.",
    "sign flip": "KEY DRIVERS:\nStocks is associated with higher retail. The model achieves R² = -0.90.",
    "in words": "KEY DRIVERS:\nCutting stocks raises retail. The model explains ninety percent of it.",
}
for label, text in rewrites.items():
    r = check_enhanced_narrative(src, text)
    strict = check_enhanced_narrative(src, text, strict=True)
    print(f"{label:12s} ok={r.ok!s:5s} strict_ok={strict.ok!s:5s} new={r.new_numbers} "
          f"missing={r.missing_headers} verbs={strict.new_causal_verbs}")
print(isinstance(r, NarrativeGuardResult), len(SUMMARY_SECTION_HEADERS))
```

```text
percent      ok=False strict_ok=False new=['90'] missing=[] verbs=[]
no header    ok=False strict_ok=False new=[] missing=['KEY DRIVERS:'] verbs=[]
causal verb  ok=True  strict_ok=False new=[] missing=[] verbs=['drive']
sign flip    ok=False strict_ok=False new=['-0.90'] missing=[] verbs=[]
in words     ok=True  strict_ok=True  new=[] missing=[] verbs=[]
True 6
```

The first 2 rejections, and the sign flip, are the guard doing its job. It's deliberately conservative: 0.90 written as 90% is a faithful rewrite, and the guard still refuses it, because it can't tell a re-expression from an invented figure. You lose some polish and keep every figure traceable.

## What the guard misses

The "sign flip" row is rejected because of the minus sign the second pattern reads: `-0.90` is a negative literal and the source only says `0.90`. By default the other 2 rows pass. In "causal verb", "is associated with" became "drives". In "in words", "ninety percent" isn't a number to the regex. The "in words" rewrite also dropped "on the test split", the one phrase that told the reader which rows the R² came from. Removing a number or a qualifier is never flagged; only additions are.

`strict=True` closes the first of those holes and only the first. It adds 2 lexical checks: no causal verb that the source doesn't use (`drive`, `cause`, `lead to`, `result in`, `determine`, `control`, `trigger`, `force`, `responsible for`), and every causal caveat the source states ("causality not established", "has not been tested", "not from this model") must still be there. In the table above `strict_ok` is `False` for the "causal verb" row and still `True` for "in words": "raises" isn't on the list, and a deleted qualifier isn't a caveat phrase.

Here's the failure on the real summary. Take the boosted story's text, turn every "is associated with" into "drives", and strip the library's own "Causality not established" sentences:

```python
summary = story.generate_executive_summary(max_features=3)
edited = summary.replace("is associated with", "drives")
edited = re.sub(r" Causality not established[^.]*\.", "", edited)
verdict = check_enhanced_narrative(summary, edited)
print(verdict.ok, verdict.reasons)
strict = check_enhanced_narrative(summary, edited, strict=True)
print(strict.ok, strict.reasons)
print(summary.count("Causality not established"), "caveats in the source,",
      edited.count("Causality not established"), "in the rewrite")
print(re.findall(r"Higher \w+ drives .*?\.(?=\s|$)", edited))
```

```text
True []
False ['introduces causal wording not in the source: drive', 'drops causal caveat(s) from the source: causality not established']
3 caveats in the source, 0 in the rewrite
['Higher crack drives higher retail, by about 45.36 over its effect curve.', 'Higher brent drives higher retail, by about 50.24 over its effect curve.', 'Higher stocks drives lower retail, by about 42.46 over its effect curve.']
```

By default `ok=True`. Every caveat gone, every association turned into a cause, and the guard has no complaint. The prompt `NarrativeEnhancer` sends does tell the model "Do not add claims, examples or facts that are not in the original", but nothing checks that it obeyed. With `strict=True` the same rewrite is rejected twice over, for the new verb and for the 3 lost caveats.

Strict mode has false positives by design. A verb list can't tell "drives" in a causal claim from "drives" in a sentence about a learning rate, so a rewrite that adds that word to a source which lacks it is rejected whatever it means. That is why it's opt-in (`NarrativeEnhancer(strict_guard=True)` turns it on for the enhancer).

So read the guard's `ok` as "no new figures and the headers survived", and `strict_ok` as that plus "no new causal verb and no lost caveat". Neither says anything about a flipped direction or a lost split label; that needs a human, or the pre-send check at the end of this chapter.

## LLM rewrites and dashboards

`NarrativeEnhancer(backend=None, api_key=None, model=None, temperature=0.3, max_tokens=1000, timeout=60.0, strict_guard=False)` wraps the LLM call. `backend` is `'openai'`, `'anthropic'` or `None`. With `None` it's a no-op, which is what this chapter can run:

```python
from py_story.llm import NarrativeEnhancer, DEFAULT_ANTHROPIC_MODEL

plain = NarrativeEnhancer(backend=None)
print(plain.enhance_summary(summary) is summary, plain.last_guard_result, plain.model)
print(DEFAULT_ANTHROPIC_MODEL)
print(plain.enhance_recommendations(["stocks"], "the weekly retail gasoline model"))
```

```text
True None None
claude-opus-5-5
Based on the weekly retail gasoline model, the following features are flagged as likely causal and are candidates for testing:

1. **stocks**: Consider a small, controlled test of changing this variable

**Important Caveats:**
- The causal flag comes from domain knowledge or recipe causal-discovery steps, not from a controlled experiment
- Test interventions on a small scale before full deployment
- Monitor for unintended consequences
```

From source, here's the live path. With `backend="anthropic"` and the `anthropic` package installed, `enhance_summary(original_summary, audience='executive', tone='professional')` builds a prompt that wraps the summary in tags, lists the rewrite rules (no new numbers, keep these headers in order), and calls `messages.create` with the default model above.

Without the package it warns "Anthropic package not installed" and sets `backend` to `None`, so every call returns your original text. The `'openai'` backend defaults to `'gpt-4'`.

`enhance_summary`, `enhance_feature_story` and `enhance_recommendations` all pass the rewrite through the guard and fall back to the original text on failure, keeping the verdict on `last_guard_result`. For recommendations the source is the deterministic text shown above, so an LLM that adds a number to it is replaced by that text. Its prompt introduces the features as "Features flagged as likely causal (evidence not yet tested)" and tells the model to present them as candidates to test.

The no-LLM fallback above uses the same framing. The desk's one-line opinion becomes "flagged as likely causal and are candidates for testing", with a suggestion of "a small, controlled test" of stocks rather than an instruction to intervene.

The Dash app is the other optional piece. `py_story.dash` exports `create_dash_app(story, title=..., theme=...)`, `create_comparison_dash_app(story_set, ...)` and `run_dashboard(app, host='127.0.0.1', port=8050, debug=False, open_browser=True)`. Without Dash the import works and the call fails:

```python
from py_story.dash import create_dash_app

try:
    create_dash_app(story)
except ImportError as err:
    print("ImportError:", err)
```

```text
ImportError: Dash required for interactive dashboards. Install with:
pip install dash dash-bootstrap-components
```

With `dash` and `dash-bootstrap-components` installed, the layout is an executive-summary card, a "Top N Features" slider, a causal-indicator switch, an importance chart and 3 tabs (Relationships, Causal Analysis, Feature Stories).

Reading the source turned up 2 faults, both now fixed. The slider started at `value=10` with `max=min(20, len(importance))`, which is 5 here, so it now starts at `min(10, len(importance))`. And the tab callback returns `dcc.Graph(...)` while the function imported only `Input`, `Output` and `html`, so the default Relationships tab would have raised `NameError`; `dcc` is imported there now.

Neither fix has been run against a live Dash server, because `dash` isn't installed here. The regression test reads the source and checks the imports. All 4 Dash tests in `tests/test_story/test_phase3.py` still end in `pytest.skip`, so treat the app as lightly tested and prefer the HTML report (or Chapter 82's dashboards).

## Before you send it

The library gives you labels and a number guard. The rest of the check is yours. Here's a short one that reads a narrative the way a sceptical reader would, and prints what it finds rather than passing or failing it:

```python
def presend_check(text, split_expected="test"):
    checks = {
        "causal labels": re.findall(r"\[(?:LIKELY )?CAUSAL\] \w+", text),
        "lever language": [s for s in ("ACTIONABLE LEVERS", "action lever", "manipulated") if s in text],
        "causal verbs": sorted(set(re.findall(r"\b(?:drives|causes|controls|leads to)\b",
                                              text.split("KEY DRIVERS:")[-1]))),
        "perfect fit": re.findall(r"R² = 1\.00", text),
        "caveats kept": text.count("Causality not established"),
    }
    for name, found in checks.items():
        print(f"{name:15s} {found}")

print("-- boost story, as generated")
presend_check(summary)
print("-- desk story")
presend_check(desk_summary)
print("-- edited rewrite that passed the guard")
presend_check(edited)
```

```text
-- boost story, as generated
causal labels   []
lever language  []
causal verbs    []
perfect fit     []
caveats kept    3
-- desk story
causal labels   ['[LIKELY CAUSAL] stocks']
lever language  ['ACTIONABLE LEVERS']
causal verbs    []
perfect fit     []
caveats kept    4
-- edited rewrite that passed the guard
causal labels   []
lever language  []
causal verbs    ['drives']
perfect fit     []
caveats kept    0
```

The verb scan starts at "KEY DRIVERS:", because the mechanism paragraph says the learning rate "controls how much each tree contributes", which is not a claim about gasoline. The generated boost summary is clean on all 4 flags and keeps its caveats. The desk story carries one causal label and lever language from a single dict entry. The edited rewrite has causal verbs and zero caveats, and it's the one the guard approved.

Before a story leaves your machine, check these:

1. **The split.** Every headline metric names its rows. Chapter 152 shows the train-split summary reporting R² = 1.00 for this model; the test split says 0.90.
2. **The label sources.** Print `distinguish_causal_predictive()` and read the `causal_source` column. `domain` means you typed it; `temporal` means a recipe lag step built the column.
3. **The levers section.** If "ACTIONABLE LEVERS" appears, someone has to defend each name in it with an experiment or a causal design.
4. **The file type.** `pdf_path.endswith(".pdf")`, or say plainly that it's HTML, and that its charts need the plotly CDN unless you exported with `offline=True`.
5. **The rewrite.** Run the guard with `strict=True`, and diff any LLM output against the source for qualifiers, since the guard doesn't read meaning.
6. **The known slips.** Chapter 152 lists the summary's own (a direction for a feature with no effect, a percentage of the training mean).

> **Coming from R?** R has no single package that turns a fitted model into a stakeholder deck. `DALEX` and `modelStudio` give interactive explanation reports, and `rmarkdown`/`quarto` render whatever narrative you write. None of them assigns causal labels; that step is py_story's own, which is why this chapter spends its time on where the labels come from.

> **py-tidymodels Extra:** `SUMMARY_SECTION_HEADERS` is shared by `generate_executive_summary()`, the guard and, per the guard module's own comment, the React dashboard's summary parser, which splits the summary on those headers. If you post-process a summary yourself, keep the 6 headers verbatim.

## Exercises

1. Export the linear model's story (`fits["linear"].evaluate(test, inplace=False)`) to PPTX and read the first summary slide back. Which R² does it quote, and how many characters land in its body placeholder?
2. Build a story with `domain_knowledge={"demand": "Demand sets the price (desk view)"}`. Demand has no effect in the generator. What does the KEY DRIVERS line for demand say now, and does it reach the HTML report's "Candidate Actions" block?
3. Add `step_lag(["brent"], lags=[1])` to a recipe workflow, build a story on it and run `distinguish_causal_predictive()`. Which source does `brent_lag_1` get, and which ACTIONABLE LEVERS line appears?
4. Write 3 rewrites of `src` from the guard section that change its meaning and keep `ok=True`, using a different trick for each. Then extend `presend_check` so each one is flagged.
5. `strict=True` rejects `edited`. Find a causal verb that isn't on its list, build a rewrite of `src` around it, and show that `strict=True` passes it. What does that say about a deny-list, and which part of `presend_check` would you extend?
6. Call `generate_pdf_report(story, path)` with a path ending in `.pdf.bak`. Predict the file name before you run it, then check.
