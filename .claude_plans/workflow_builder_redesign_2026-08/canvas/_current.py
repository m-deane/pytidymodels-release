from _build import page, icon
I = icon
def field(label, value, mono=False, num=False, select=True, w=None):
    cls = "input" + (" mono" if mono else "") + (" num" if num else "")
    chev = I("chev-d","i xs") if select else ""
    st = f' style="width:{w};"' if w else ''
    return f'<div class="field"{st}><span class="label">{label}</span><span class="{cls}">{value}{chev}</span></div>'
def pill(status, tone, ic, label, summary, active=False):
    return f'<div class="pill{" active" if active else ""}"><span style="display:flex; align-items:center; gap:.375rem;">{I(status,"i xs",f"color: var(--{tone});")}{I(ic)}{label}</span><span class="sum num">{summary}</span></div>'
def sec(title, ic, badge, inner, badge_cls="info"):
    b = f'<span class="badge {badge_cls} num" style="margin-left:auto;">{badge}</span>' if badge else ''
    return f'<div class="section"><div class="head">{I(ic,"i md","color: var(--muted);")}<span class="title">{title}</span>{b}</div><div class="body">{inner}</div></div>'
def card(title, inner, ic=None, extra_head=""):
    ih = I(ic,"i","color: var(--muted);") if ic else ""
    return f'<div style="border-radius:.5rem; border:1px solid var(--border); background: var(--surface); box-shadow: 0 4px 6px -1px rgba(0,0,0,.3), 0 2px 4px -2px rgba(0,0,0,.2);"><div style="display:flex; align-items:center; gap:.5rem; padding:.75rem 1rem; border-bottom:1px solid var(--border); font-weight:600; font-size:.875rem;">{ih}{title}{extra_head}</div><div style="padding:1rem; display:flex; flex-direction:column; gap:1rem;">{inner}</div></div>'
def step(n, name, meta):
    return f'<div class="step"><span class="ico">{I("grip","i xs")}</span><span class="n num">{n}</span><span style="display:flex; flex-direction:column; flex:1; min-width:0;"><span class="name">{name}</span><span class="meta">{meta}</span></span><span class="switch"><span class="track on"><span class="thumb"></span></span></span><span class="ico">{I("sliders","i xs")}</span><span class="ico">{I("plus","i xs","transform: rotate(45deg);")}</span></div>'
def librow(name, desc):
    return f'<div class="librow"><span class="ico" style="background: var(--surface-2);">{I("layers","i xs")}</span><span style="display:flex; flex-direction:column; min-width:0; flex:1;"><span class="nm">{name}</span><span class="ds">{desc}</span></span><span class="tbtn accent">{I("plus","i xs")}Add</span></div>'
def libcat(n, label, on=False):
    return f'<div class="libcat{" on" if on else ""}"><span>{label}</span><span class="num">{n}</span></div>'
def method(name, desc, on=False):
    return f'<div style="border:1px solid {"var(--primary)" if on else "var(--border)"}; border-radius:.5rem; padding:.5rem .75rem; background: var(--surface); display:flex; flex-direction:column; gap:.125rem;"><span style="font-size:.75rem; font-weight:600;">{name}</span><span style="font-size:.65rem; color: var(--muted);">{desc}</span></div>'
def param(name, value, tune=False):
    return f'<div style="display:grid; grid-template-columns: 8rem minmax(0,1fr) auto; gap:.5rem; align-items:center;"><span class="label mono">{name}</span><span class="input num" style="padding:.25rem .5rem; font-size:.75rem;">{value}</span><span class="switch" style="font-size:.65rem; color: var(--muted);"><span class="track{" on" if tune else ""}"><span class="thumb"></span></span>tune</span></div>'

library = f'''
<div style="border:1px solid var(--border); border-radius:.5rem; background: var(--surface); padding:.75rem; display:flex; flex-direction:column; gap:.5rem;">
  <div style="display:flex; align-items:center; gap:.5rem;"><span style="font-size:.875rem; font-weight:600;">Step Library</span><span class="badge default num">164</span><span class="tbtn" style="margin-left:auto;">{I("code","i xs")}Docs</span></div>
  <span class="input">{I("search","i xs","color: var(--muted);")}<span style="flex:1; color: var(--muted);">Search preprocessing steps…</span></span>
  <div style="border:1px solid var(--border); border-radius:.5rem; padding:.5rem .75rem; display:flex; align-items:center; gap:.5rem; background: var(--bg);"><span class="tbtn accent">{I("sparkles","i xs")}Recommend steps</span><span style="font-size:.65rem; color: var(--muted);">Data-driven suggestions: essential / recommended / optional</span></div>
  <div style="display:flex; align-items:center; gap:.375rem;"><span style="font-size:.65rem; text-transform:uppercase; letter-spacing:.06em; color: var(--muted);">Recent</span><span class="chip">{I("plus","i xs","color: var(--accent-text);")}Lag</span><span class="chip">{I("plus","i xs","color: var(--accent-text);")}Normalize</span></div>
  <div style="display:grid; grid-template-columns: 8rem minmax(0,1fr); gap:.5rem; align-items:start;">
    <div style="display:flex; flex-direction:column; gap:2px;">{libcat(5,"Imputation")}{libcat(9,"Scaling",True)}{libcat(7,"Transforms")}{libcat(6,"Encoding")}{libcat(14,"Time Series")}{libcat(8,"Date features")}{libcat(12,"Selection")}{libcat(5,"Outliers")}{libcat(6,"Dimensionality")}{libcat(4,"Filters")}{libcat(3,"Other")}</div>
    <div style="display:flex; flex-direction:column; gap:.375rem; height: 22rem; overflow:hidden; border:1px solid var(--border); border-radius:.375rem; padding:.375rem;">
      <div style="padding:.25rem .5rem; background: var(--surface-2); border-radius:.375rem; font-size:.75rem; font-weight:600; display:flex; gap:.5rem;">Imputation <span class="badge default num">5</span></div>
      {librow("Impute mean","Fill NA with the training mean")}{librow("Impute median","Fill NA with the training median")}{librow("Impute LOCF","Carry the last observation forward")}
      <div style="padding:.25rem .5rem; background: var(--surface-2); border-radius:.375rem; font-size:.75rem; font-weight:600; display:flex; gap:.5rem;">Scaling <span class="badge default num">9</span></div>
      {librow("Normalize","Center and scale to mean 0, sd 1")}{librow("Center","Subtract the training mean")}{librow("Scale","Divide by the training sd")}{librow("Range","Rescale to [0, 1]")}
      <div style="padding:.25rem .5rem; background: var(--surface-2); border-radius:.375rem; font-size:.75rem; font-weight:600; display:flex; gap:.5rem;">Transforms <span class="badge default num">7</span></div>
      {librow("Log","Adds &lt;col&gt;_log")}{librow("Box-Cox","Power transform")}
    </div>
  </div>
  <span style="font-size:.65rem; color: var(--muted); text-align:center;">▲ inner scroller (max-h 60vh) ▲</span>
</div>'''

workpanel = f'''
<div style="min-width:0; display:flex; flex-direction:column; gap:.75rem;">
  <div role="tablist" style="display:flex; align-items:center; gap:.25rem; border-bottom:1px solid var(--border-strong);">
    <span class="tbtn" style="border-bottom:2px solid transparent; border-radius:0;">{I("sliders","i xs")}Configure</span>
    <span class="tbtn" style="border-bottom:2px solid var(--primary); border-radius:0; color: var(--on-surface);">{I("layers","i xs")}Pipeline <span class="num" style="opacity:.7;">3</span></span>
    <span class="tbtn" style="border-bottom:2px solid transparent; border-radius:0;">{I("sliders","i xs")}Inspector</span>
    <span class="tbtn" style="border-bottom:2px solid transparent; border-radius:0;">{I("code","i xs")}Code</span>
  </div>
  <div style="display:flex; align-items:center; gap:.5rem;"><span class="tbtn">Enable all</span><span class="tbtn">Disable all</span><span class="tbtn" style="margin-left:auto;">Clear selection</span></div>
  {step(1,"Normalize","all numeric predictors")}{step(2,"Lag","sales · lags 1, 7")}{step(3,"Fourier","week · K = 3")}
  <div class="wire" style="padding:.75rem;">Add steps from the Library on the left</div>
</div>'''

shortlist = f'''
<div style="border:1px solid var(--border); border-radius:.5rem; background: var(--surface); padding:.75rem 1rem; display:flex; flex-direction:column; gap:.625rem;">
  <div style="display:flex; align-items:center; gap:.5rem;">{I("layout","i","color: var(--muted);")}<span style="font-size:.875rem; font-weight:600;">Variable shortlist</span><span class="badge default num">2 versions</span><span class="tbtn accent" style="margin-left:auto;">Use in Formula Grid</span></div>
  <div style="display:grid; grid-template-columns: 14rem minmax(0,1fr); gap:.75rem;">
    <div style="display:flex; flex-direction:column; gap:.25rem;"><span class="label">Versions</span><div class="libcat on"><span>v2 · VIF-pruned</span><span class="num">4</span></div><div class="libcat"><span>v1 · initial screen</span><span class="num">7</span></div></div>
    <div style="display:flex; flex-direction:column; gap:.5rem;"><span class="label">Variables in v2</span><div class="row"><span class="chip">price</span><span class="chip">promo</span><span class="chip">temp</span><span class="chip">holiday</span></div>
      <div class="row">{field("Add variable","Search predictor columns…", w="16rem")}<span class="btn tool" style="align-self:flex-end;">Save as new version</span><span class="btn tool" style="align-self:flex-end;">Update this version</span></div></div>
  </div>
</div>'''

toolbar = f'''
<div style="display:flex; align-items:center; justify-content:space-between; gap:.75rem; flex-wrap:wrap; padding-bottom:.5rem; border-bottom:1px solid var(--border);">
  <div style="display:flex; align-items:center; gap:.25rem;"><span class="tab on">Basic Recipe <span class="num" style="opacity:.7; margin-left:.25rem;">3</span></span><span class="tbtn accent">{I("plus","i xs")}Add</span><span class="tbtn">{I("layout","i xs")}Duplicate</span></div>
  <div style="display:flex; align-items:center; gap:.25rem; flex-wrap:wrap;"><span class="tbtn accent">Formula grid</span><span class="tbtn accent">{I("layers","i xs")}Recipe grid</span><span class="tbtn accent">{I("wand","i xs")}Advanced formula</span><span style="width:1px; height:1rem; background: var(--border);"></span><span class="tbtn">{I("download","i xs")}Save as template</span><span class="tbtn">Load template {I("chev-d","i xs")}</span><span class="tbtn">{I("layers","i xs")}Insert step group</span><span class="tbtn">{I("code","i xs")}Preview</span></div>
</div>'''

recipe_inner = f'''
<p class="sentence">Predict <strong>sales</strong> from 4 predictors; normalise, lag 1/7, Fourier K=3.</p>
{shortlist}
<div style="display:flex; flex-direction:column; gap:.75rem;">{toolbar}
<div style="display:grid; grid-template-columns: minmax(0,1.1fr) minmax(0,1.9fr); gap:1rem; align-items:start;">{library}{workpanel}</div></div>
<div class="row"><span class="hatch">{I("chev-r","i xs")}Compare preprocessing strategies ▸</span></div>'''

model_inner = f'''
<p class="sentence">Linear Regression (sklearn)</p>
<div class="row"><span class="input" style="max-width:18rem;">{I("search","i xs","color: var(--muted);")}<span style="flex:1; color: var(--muted);">Search models…</span></span>{field("","All categories", w="12rem")}<span class="tbtn" style="margin-left:auto;">Enable all</span><span class="tbtn">Disable all</span><span class="btn primary">{I("plus","i xs")}Add model</span></div>
<div style="border:1px solid var(--primary); border-radius:.5rem; background: var(--surface); padding:.75rem 1rem; display:flex; flex-direction:column; gap:.75rem;">
  <div style="display:flex; align-items:center; gap:.5rem;"><span class="switch"><span class="track on"><span class="thumb"></span></span></span><span style="font-size:.875rem; font-weight:600;">Linear Regression</span><span class="badge default">linear_reg</span><span class="tbtn" style="margin-left:auto;">{I("chev-d","i xs")}</span><span class="ico">{I("plus","i xs","transform: rotate(45deg);")}</span></div>
  <div style="display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:1rem;">{field("Engine","sklearn")}{field("Mode","regression")}</div>
  <span class="label" style="font-weight:600; text-transform:uppercase; letter-spacing:.06em;">Parameters</span>
  {param("fit_intercept","true")}{param("penalty","none")}{param("mixture","0.5", True)}{param("positive","false")}
</div>
<span class="label" style="font-weight:600; text-transform:uppercase; letter-spacing:.06em;">Model palette</span>
<div style="display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:.5rem; max-height: 12rem; overflow:hidden;">
  {"".join(f'<div class="librow"><span style="display:flex; flex-direction:column; min-width:0; flex:1;"><span class="nm">{n}</span><span class="ds">{d}</span></span><span class="tbtn accent">{I("plus","i xs")}</span></div>' for n,d in [("Random Forest","rand_forest · sklearn"),("XGBoost","boost_tree · xgboost"),("ARIMA","arima_reg · statsmodels"),("Prophet","prophet_reg · prophet"),("Elastic Net","linear_reg · glmnet"),("MARS","mars · pyearth"),("Exp. Smoothing","exp_smoothing"),("LightGBM","boost_tree · lightgbm"),("Seasonal STL","stl_reg")])}
</div>
<span style="font-size:.65rem; color: var(--muted); text-align:center;">▲ inner scroller (max-h 80) ▲</span>'''

split_inner = f'''
<p class="sentence">80% train · expanding time-series CV, 5 slices</p>
<div style="display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:1rem;">
  <div style="display:flex; flex-direction:column; gap:.75rem;">
    <span class="label" style="font-weight:600;">How to split your data</span>
    {field("Train/test split type","Percentage")}{field("Train set percentage","80", num=True, select=False)}
    <span class="switch" style="font-size:.75rem;"><span class="track"><span class="thumb"></span></span>Use explicit date boundaries for the train/test split</span>
    <div style="display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:.75rem;">{field("Training set start date","2019-01-07", select=False)}{field("Training set end date","2023-12-25", select=False)}{field("Test set start date","2024-01-01", select=False)}{field("Test set end date","2025-03-31", select=False)}</div>
    <span class="switch" style="font-size:.75rem;"><span class="track"><span class="thumb"></span></span>Use row counts instead of calendar units</span>
    {field("Resampling method","Time-series CV")}{field("Select a cross-validation preset","Custom")}
  </div>
  <div style="display:flex; flex-direction:column; gap:.75rem;">
    <span class="label" style="font-weight:600;">Cross-validation windows</span>
    <div style="display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:.75rem;">{field("Initial training window","104", num=True, select=False)}{field("Initial training window unit","weeks")}{field("Assessment window","12", num=True, select=False)}{field("Assessment window unit","weeks")}{field("Skip","0", num=True, select=False)}{field("Skip unit","weeks")}{field("Gap between folds","0", num=True, select=False)}{field("Number of cross-validation slices","5", num=True, select=False)}{field("Window type","Expanding")}{field("Time window unit","weeks")}</div>
    <div style="border:1px solid var(--border); border-radius:.5rem; padding:.75rem 1rem; display:flex; flex-direction:column; gap:.375rem; background: var(--surface);"><span class="label">CV slice preview</span>
      {"".join(f'<div style="display:flex; gap:2px; height:.5rem;"><span style="width:{w}%; background: var(--surface-2); border-radius:2px;"></span><span style="width:8%; background: var(--primary); border-radius:2px;"></span></div>' for w in (40,48,56,64,72))}</div>
    <span style="font-size:.75rem; color: var(--muted);">Go to the Tuning section to configure tuning cross-validation folds and Nested or Global fit mode.</span>
  </div>
</div>'''

tuning_inner = f'''
<p class="sentence">No tunables — fit_resamples only</p>
<div style="display:grid; grid-template-columns: minmax(0,1fr) 16rem; gap:1rem; align-items:start;">
  <div style="display:flex; flex-direction:column; gap:.75rem; height: 26rem; overflow:hidden;">
    <span class="switch"><span class="track"><span class="thumb"></span></span>Enable hyperparameter tuning</span>
    <span class="label">Hyperparameter tuning method</span>
    <div style="display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:.5rem;">{method("Evaluate Only","No tuning, just cross-validation (fit_resamples)", True)}{method("Grid Search","Exhaustive search over parameter grid")}{method("Random Search","Sampled grid")}{method("Bayesian Optimization","GP-based intelligent search")}{method("ANOVA Racing","Eliminate poor configs early")}{method("Win/Loss Racing","Bradley-Terry elimination")}{method("Simulated Annealing","Temperature-based optimization")}{method("Genetic Algorithm","Evolutionary search")}</div>
    <div style="display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:1rem;">{field("Search effort level","Balanced")}{field("Primary metric for model selection","rmse")}{field("Tuning cross-validation folds","5", num=True, select=False)}{field("Maximum grid size","50", num=True, select=False)}</div>
    <div class="row"><span class="hatch">{I("chev-r","i xs")}Safeguard limits ▸</span><span class="hatch">{I("chev-r","i xs")}Fine-tune GA parameters ▸</span></div>
    <div style="display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:1rem;">{field("Maximum total model fits before warning","500", num=True, select=False)}{field("Enforce max grid size via random sampling","On")}{field("Population size","20", num=True, select=False)}{field("Maximum generations","10", num=True, select=False)}{field("Mutation rate","0.1", num=True, select=False)}{field("Crossover rate","0.8", num=True, select=False)}</div>
    <span style="font-size:.65rem; color: var(--muted); text-align:center;">▲ inner scroller (max-h 34rem) ▲</span>
  </div>
  <div style="border:1px solid var(--border); border-radius:.5rem; background: var(--surface); padding:.75rem 1rem; display:flex; flex-direction:column; gap:.5rem; position:sticky; top:0;"><span class="label" style="font-weight:600; text-transform:uppercase; letter-spacing:.06em;">Fit cost ledger</span><span class="num" style="font-size:1.25rem; font-weight:600;">6 fits</span><span class="num" style="font-size:.75rem; color: var(--muted);">1 recipe × 1 model × 5 folds + 1 final</span><span class="num" style="font-size:.75rem; color: var(--muted);">≈ 10 s</span><span style="font-size:.75rem; color: var(--muted);">Navigate to Model panel to mark parameters to tune.</span></div>
</div>'''


ws_inner = f'''
    <div style="padding-bottom:1rem; margin-bottom:.5rem; border-bottom:1px solid var(--border-strong); display:flex; flex-direction:column; gap:.5rem;">
      <span style="font-size:.875rem;"><strong>Will do:</strong> fit 1 recipe × 1 model with 5-slice time-series CV</span>
      <span class="num" style="font-size:.75rem; color: var(--muted);">1 workflow · 6 fits · ≈ 10 s</span>
      <span class="btn primary" style="align-self:flex-start; padding:.5rem 1rem; font-size:.875rem;">{I("play")}Start workflow</span>
    </div>
    {field("Workflow Name","sales_weekly_baseline", select=False)}
    <div style="display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:1rem;">{field("Combination Mode","Cross Product (all combinations)")}{field("Fit Mode","Standard")}</div>
    <div style="display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:1rem;">{field("Parallel Workers (n_jobs)","1 (Sequential)")}{field("Random Seed","42", num=True, select=False)}</div>
    <span style="font-size:.75rem; color: var(--muted);">Parallel workers for fit_nested/fit_global. Uses loky multiprocessing for 2-6x speedup on multi-core machines.</span>'''
adv_inner = f'''
    <div role="tablist" style="display:flex; gap:.25rem; border-bottom:1px solid var(--border-strong);"><span class="tbtn" style="border-bottom:2px solid var(--primary); border-radius:0; color: var(--on-surface);">Metrics <span class="badge default num">3</span></span><span class="tbtn" style="border-bottom:2px solid transparent; border-radius:0;">Fitting Options</span><span class="tbtn" style="border-bottom:2px solid transparent; border-radius:0;">Execution</span></div>
    <div class="row"><span class="chip">rmse</span><span class="chip">mae</span><span class="chip">r_squared</span><span class="chip add">{I("plus","i xs")}mape</span><span class="chip add">{I("plus","i xs")}smape</span><span class="chip add">{I("plus","i xs")}mase</span></div>'''
log_inner = f'''
    <div style="display:flex; align-items:center; gap:.5rem;"><span class="badge" style="border:1px solid var(--border-strong); color: var(--on-surface-muted);">Idle</span><span style="font-size:.75rem; color: var(--muted);">No run yet</span><span class="tbtn" style="margin-left:auto;">Show summary</span></div>
    <div role="log" style="padding:.75rem; border-radius:.5rem; background: var(--surface-2); height:7rem; font-size:.75rem; color: var(--muted);" class="mono">Execution logs will appear here.</div>'''
exec_inner = f'''
<div style="display:flex; flex-direction:column; gap:1.25rem;">
  {card("WorkflowSet Configuration", ws_inner, "sliders")}
  {card("Advanced Configuration", adv_inner, "layers")}
  {card("Execution", log_inner, "play")}
</div>'''
export_inner = f'<div class="row"><span class="btn tool">{I("download","i xs")}Export results (CSV)</span><span class="btn tool">{I("code","i xs")}Export Python code</span></div>'

body = f'''
  <!-- TWO-band sticky header -->
  <div style="display:flex; flex-direction:column; gap:.375rem; padding:.5rem 1rem; margin:-1rem -1rem 0; background: color-mix(in srgb, var(--bg) 95%, transparent); border-bottom:1px solid var(--border);">
    <div style="display:flex; align-items:center; gap:.5rem;">
      <span class="num" style="display:inline-flex; align-items:center; gap:.375rem; font-size:.75rem; font-weight:600; text-transform:uppercase; letter-spacing:.08em; color: var(--muted);">{I("circle-dot","i xs")}Required 2/3</span>
      <div style="display:flex; align-items:center; gap:.5rem; margin-left:auto; padding-left:.5rem; border-left:1px solid var(--border);"><span class="btn tool">{I("code","i xs")}Show Code</span><span class="btn accent-soft">{I("wand","i xs")}Setup with AI</span><span class="btn ghost">{I("refresh","i xs")}Clear All</span></div>
    </div>
    <div style="display:flex; align-items:stretch; gap:.25rem; overflow:hidden; padding-bottom:.25rem;">
      {pill("check-circle","accent-text","database","Data","sales_weekly.csv · 312 × 9")}{pill("circle-dot","on-surface-muted","chef","Recipe","1 recipe · 3 steps", True)}{pill("check-circle","accent-text","cpu","Model","1 model enabled")}{pill("check-circle","accent-text","layers","Split","80% train · TS CV, 5 slices")}{pill("circle","text-faint","sliders","Tuning","No tunables")}{pill("circle","text-faint","play","Execute","1 workflow · ~6 fits")}
    </div>
  </div>
  <div class="row"><span class="btn outline">{I("layout","i xs")}Show Templates</span></div>
  <div class="row"><span class="btn ghost">{I("download","i xs")}Save Workflow as Template</span></div>
  <div style="border-radius:.5rem; border:1px solid var(--border); background: var(--surface); box-shadow: 0 4px 6px -1px rgba(0,0,0,.3), 0 2px 4px -2px rgba(0,0,0,.2);">
    <div style="display:flex; align-items:center; gap:.75rem; padding:.75rem 1rem; flex-wrap:wrap;">{I("database","i","color: var(--muted);")}<span style="font-size:.875rem; font-weight:500;">sales_weekly.csv</span><span class="num" style="font-size:.75rem; color: var(--muted);">312 × 9</span><span class="badge warning">Y: sales</span><span class="badge info">Date: week</span><span class="badge success">Group: region</span><div style="display:flex; gap:.25rem; margin-left:auto;"><span class="btn ghost">{I("refresh","i xs")}Reload</span><span class="btn ghost">{I("pencil","i xs")}Edit column roles</span></div></div>
  </div>
  <p style="margin:0; font-size:.75rem; color: var(--muted);">Prefer a head start? Use <span style="color: var(--accent-text);">Workflow Templates</span> or <span style="color: var(--accent-text);">Setup with AI</span> above — or raise the Depth to Standard/Expert to edit every parameter inline.</p>
  {sec("Recipe Configuration","chef","1 recipes",recipe_inner)}
  {sec("Model Configuration","cpu","1 models",model_inner)}
  {sec("Train/Test Split &amp; Cross-Validation","layers","Time-Series CV · 5 folds",split_inner,"default")}
  {sec("Hyperparameter Tuning","sliders","No tunables",tuning_inner,"default")}
  {sec("WorkflowSet &amp; Execution","play","",exec_inner)}
  {card("Export", export_inner, "download")}
'''
open('Current.dc.html','w').write(page(body, 1440, 3900))
print("ok")
