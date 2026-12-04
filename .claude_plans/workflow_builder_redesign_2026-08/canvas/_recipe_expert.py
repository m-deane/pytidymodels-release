from _build import page, icon
I = icon
sel = lambda n, label, lib=False: f'<div class="libcat{" on" if lib else ""}"><span>{label}</span><span class="num">{n}</span></div>'

def librow(name, desc):
    return f'<div class="librow"><span class="ico" style="background: var(--surface-2);">{I("layers","i xs")}</span><span style="display:flex; flex-direction:column; min-width:0; flex:1;"><span class="nm">{name}</span><span class="ds">{desc}</span></span><span class="tbtn accent">{I("plus","i xs")}Add</span></div>'

def step(n, name, meta, selected=False, enabled=True):
    return f'''<div class="step{" sel" if selected else ""}">
            <span class="ico" style="cursor: grab;">{I("grip","i xs")}</span>
            <span class="n num">{n}</span>
            <span style="display:flex; flex-direction:column; flex:1; min-width:0;"><span class="name">{name}</span><span class="meta">{meta}</span></span>
            <span class="switch"><span class="track{" on" if enabled else ""}"><span class="thumb"></span></span></span>
            <span class="ico" aria-label="Open settings for {name}">{I("sliders","i xs")}</span>
            <span class="ico" aria-label="Remove {name}">{I("plus","i xs","transform: rotate(45deg);")}</span>
          </div>'''

body = f'''
  <div class="section" id="section-recipe" style="flex: 1; display: flex; flex-direction: column;">
    <div class="head">{I("chef","i md","color: var(--muted);")}<span class="title">Recipe Configuration</span><span class="seg" style="margin-left: 1rem;"><span>Guided</span><span>Standard</span><span class="on">Expert</span></span><span class="badge info num" style="margin-left: auto;">1 recipe</span></div>
    <div class="body" style="flex: 1; gap: .75rem;">
      <p class="sentence">Predict <strong>sales</strong> from 4 predictors; normalise the predictors, add lags 1 and 7 of sales, then 3 Fourier terms of week.</p>

      <!-- Variable shortlist: collapsed to its header + active version -->
      <div style="display:flex; align-items:center; gap:.75rem; padding:.5rem .75rem; border:1px solid var(--border); border-radius:.5rem; background: var(--surface);">
        {I("layout","i","color: var(--muted);")}<span style="font-size:.875rem; font-weight:500;">Variable shortlist</span><span class="badge default num">v2 · VIF-pruned · 4 variables</span><span style="font-size:.75rem; color: var(--muted);">price, promo, temp, holiday</span>
        <span class="tbtn accent" style="margin-left:auto;">Use in Formula Grid</span><span class="hatch">{I("chev-r","i xs")}Manage versions</span>
      </div>

      <!-- Studio toolbar -->
      <div style="display:flex; align-items:center; justify-content:space-between; gap:.75rem; flex-wrap:wrap; padding-bottom:.5rem; border-bottom:1px solid var(--border);">
        <div style="display:flex; align-items:center; gap:.25rem;" role="tablist" aria-label="Recipes">
          <span class="tab on">Basic Recipe <span class="num" style="opacity:.7; margin-left:.25rem;">3</span></span>
          <span class="tab">Lagged + Fourier</span>
          <span class="tbtn accent">{I("plus","i xs")}Add</span>
          <span class="tbtn">{I("layout","i xs")}Duplicate</span>
        </div>
        <div style="display:flex; align-items:center; gap:.25rem; flex-wrap:wrap;">
          <span class="tbtn accent">Formula grid</span>
          <span class="tbtn accent">{I("layers","i xs")}Recipe grid</span>
          <span class="tbtn accent">{I("wand","i xs")}Advanced formula</span>
          <span style="width:1px; height:1rem; background: var(--border);"></span>
          <span class="tbtn">{I("download","i xs")}Save as template</span>
          <span class="tbtn">Load template {I("chev-d","i xs")}</span>
          <span class="tbtn">{I("layers","i xs")}Insert step group {I("chev-d","i xs")}</span>
          <span class="tbtn">{I("code","i xs")}Preview</span>
          <span style="width:1px; height:1rem; background: var(--border);"></span>
          <span class="btn primary" aria-expanded="true">{I("plus","i xs")}Add step</span>
        </div>
      </div>

      <!-- Step Library palette (drawer under the toolbar; owns its own scroll) -->
      <div style="border:1px solid var(--border-strong); border-radius:.5rem; background: var(--surface); box-shadow: 0 10px 15px -3px rgba(0,0,0,.3), 0 4px 6px -4px rgba(0,0,0,.2); padding:.75rem; display:flex; flex-direction:column; gap:.625rem;">
        <div style="display:flex; align-items:center; gap:.5rem;">
          <span style="font-size:.875rem; font-weight:600;">Step Library</span><span class="badge default num">164 steps</span>
          <span class="input" style="flex:1; max-width:28rem; margin-left:.5rem;">{I("search","i xs","color: var(--muted);")}<span style="flex:1; color: var(--muted);">Search preprocessing steps…</span></span>
          <span class="tbtn accent" style="margin-left:auto;">{I("sparkles","i xs")}Recommend steps for this data</span>
          <span class="ico" aria-label="Close step library">{I("plus","i xs","transform: rotate(45deg);")}</span>
        </div>
        <div style="display:flex; align-items:center; gap:.375rem;"><span style="font-size:.65rem; text-transform:uppercase; letter-spacing:.06em; color: var(--muted);">Recent</span><span class="chip">{I("plus","i xs","color: var(--accent-text);")}Lag</span><span class="chip">{I("plus","i xs","color: var(--accent-text);")}Normalize</span><span class="chip">{I("plus","i xs","color: var(--accent-text);")}Fourier</span></div>
        <div style="display:grid; grid-template-columns: 9rem minmax(0,1fr); gap:.75rem; align-items:start;">
          <div style="display:flex; flex-direction:column; gap:2px;">
            {sel(5,"Imputation")}{sel(9,"Scaling",True)}{sel(7,"Transforms")}{sel(6,"Encoding")}{sel(14,"Time Series")}{sel(8,"Date features")}{sel(12,"Selection")}{sel(5,"Outliers")}{sel(6,"Dimensionality")}{sel(4,"Filters")}{sel(3,"Other")}
          </div>
          <div style="display:flex; flex-direction:column; gap:.5rem; max-height: 13.5rem; overflow:hidden;">
            <div style="display:flex; align-items:center; gap:.5rem; padding:.25rem .5rem; background: var(--surface-2); border-radius:.375rem; font-size:.75rem; font-weight:600;">Scaling <span class="badge default num">9</span></div>
            <div style="display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:.5rem;">
              {librow("Normalize","Center and scale numeric predictors to mean 0, sd 1")}
              {librow("Center","Subtract the training mean")}
              {librow("Scale","Divide by the training standard deviation")}
              {librow("Range","Rescale to a [0, 1] range")}
            </div>
            <div style="display:flex; align-items:center; gap:.5rem; padding:.25rem .5rem; background: var(--surface-2); border-radius:.375rem; font-size:.75rem; font-weight:600;">Transforms <span class="badge default num">7</span></div>
            <div style="display:grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap:.5rem;">
              {librow("Log","Adds &lt;col&gt;_log; keeps the original column")}
              {librow("Box-Cox","Power transform towards normality")}
            </div>
          </div>
        </div>
      </div>

      <!-- Formula strip with Configure disclosure -->
      <div style="display:flex; align-items:center; gap:.75rem; padding:.5rem .75rem; border:1px solid var(--border); border-radius:.5rem; background: var(--surface);">
        <span class="label">Formula</span><span class="mono" style="font-size:.875rem; color: var(--on-surface);">sales ~ price + promo + temp + holiday</span><span class="badge default num">4 predictors</span>
        <span class="hatch" style="margin-left:auto;">{I("chev-r","i xs")}Configure</span>
      </div>

      <!-- Work area: pipeline | inspector drawer -->
      <div data-testid="recipe-studio-rail" style="display:grid; grid-template-columns: minmax(0,1fr) 22rem; gap:1rem; align-items:start; flex:1;">
        <div style="display:flex; flex-direction:column; gap:.5rem;">
          <div style="display:flex; align-items:center; gap:.5rem;"><span style="font-size:.75rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em; color: var(--muted);">Pipeline</span><span class="badge default num">3 steps</span><span class="tbtn" style="margin-left:auto;">Enable all</span><span class="tbtn">Disable all</span></div>
          {step(1,"Normalize","all numeric predictors")}
          {step(2,"Lag","sales · lags 1, 7 · group by region", selected=True)}
          {step(3,"Fourier","week · K = 3 · period 52")}
          <div class="wire" style="padding:.75rem;">Drop a step here, or press <strong style="margin:0 .25rem;">+ Add step</strong> above</div>
        </div>
        <div style="border:1px solid var(--border); border-radius:.5rem; background: var(--surface); display:flex; flex-direction:column; gap:.75rem; padding:.75rem 1rem; position: sticky; top: 1rem;">
          <div style="display:flex; align-items:center; gap:.5rem;"><span style="font-size:.875rem; font-weight:600;">Lag</span><span class="badge default">step 2</span><span class="ico" style="margin-left:auto;" aria-label="Close inspector">{I("plus","i xs","transform: rotate(45deg);")}</span></div>
          <p style="margin:0; font-size:.75rem; color: var(--muted);">Adds lagged copies of the selected columns. Leak-safe: uses past values only.</p>
          <div class="field"><span class="label">Columns</span><span class="input"><span class="chip" style="padding:.125rem .375rem;">sales</span><span style="flex:1;"></span>{I("chev-d","i xs")}</span></div>
          <div class="field"><span class="label">Lags</span><span class="input mono num">1, 7</span></div>
          <div class="field"><span class="label">Group by (panel)</span><span class="input">region{I("chev-d","i xs")}</span></div>
          <div class="field"><span class="label">Prefix</span><span class="input mono">lag_</span></div>
          <div style="display:flex; align-items:center; gap:.5rem; padding-top:.25rem; border-top:1px solid var(--border);"><span class="tbtn">Duplicate step</span><span class="tbtn" style="color: var(--destructive); margin-left:auto;">Remove step</span></div>
        </div>
      </div>

      <!-- Expert advanced slot (BatchMatrix), collapsed -->
      <div class="row"><span class="hatch">{I("chev-r","i xs")}Compare preprocessing strategies ▸</span><span style="font-size:.75rem; color: var(--muted);">Batch Matrix — run every recipe against every model as one WorkflowSet</span></div>
    </div>
  </div>
'''
open('RecipeExpert.dc.html','w').write(page(body, 1440, 1150))
print("ok")
