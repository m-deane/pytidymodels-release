from _build import page, icon
I = icon

def note():
    return '''<div style="display:flex; gap:2rem; align-items:flex-start; padding:.75rem 1rem; border:1px solid var(--border); border-radius:.5rem; background: var(--surface);">
      <span style="font-size:1.25rem; font-weight:600; white-space:nowrap;">Direction: Canvas</span>
      <span style="font-size:.875rem; color: var(--on-surface-muted);"><strong style="color: var(--accent-text);">Why:</strong> the recipe PIPELINE is the hero on a big central stage; Model, Split, Tuning and Execute shrink to compact cards down the left, and every detail — a step, a model, a split setting — opens in ONE right-hand drawer. Best fit for recipe-heavy, iterative work.</span>
      <span style="font-size:.875rem; color: var(--on-surface-muted);"><strong style="color: var(--warning);">Trade-off:</strong> biases the page toward preprocessing; users doing mostly model comparison or CV design get second-class cards; the drawer hides context while editing; a spatial canvas is hardest to keep working at narrower widths and beside the 50% Code pane.</span>
      <span class="badge default" style="margin-left:auto; white-space:nowrap;">full mockup · vs Ledger (shipped) &amp; Studio</span>
    </div>'''

TOPBAR = f'''<div style="display:flex; align-items:center; gap:.75rem;">
  <span class="btn outline"><svg class="i xs" aria-hidden="true"><use href="#i-layout"></use></svg>Start from a template<svg class="i xs" aria-hidden="true"><use href="#i-chev-d"></use></svg></span>
  <span class="btn accent-soft"><svg class="i xs" aria-hidden="true"><use href="#i-wand"></use></svg>Setup with AI</span>
  <div style="flex:1;"></div>
  <div class="seg" role="radiogroup" aria-label="Builder depth"><span>Guided</span><span class="on">Standard</span><span>Expert</span></div>
  <span class="btn tool"><svg class="i xs" aria-hidden="true"><use href="#i-code"></use></svg>Code</span>
  <span class="btn tool" style="padding: .375rem .5rem;" aria-label="More workflow actions"><svg class="i" aria-hidden="true"><use href="#i-more"></use></svg></span>
</div>'''

LEFT = f'''<div style="display:flex; flex-direction:column; gap:.75rem; width:15rem; flex-shrink:0;">
  <div class="card">
    <span class="hd"><svg class="i xs" aria-hidden="true"><use href="#i-database"></use></svg>Data</span>
    <span style="font-size:.8125rem; font-weight:500;">sales_weekly.csv</span>
    <span class="num" style="font-size:.7rem; color:var(--muted);">312 × 9</span>
    <div class="row" style="gap:.25rem;"><span class="badge warning">Y: sales</span><span class="badge info">Date: week</span></div>
  </div>
  <div class="card">
    <span class="hd"><svg class="i xs" aria-hidden="true"><use href="#i-cpu"></use></svg>Model</span>
    <span class="chip"><svg class="i xs" style="color: var(--accent-text);" aria-hidden="true"><use href="#i-check-circle"></use></svg>Linear Regression</span>
    <span class="chip add" style="align-self:flex-start;"><svg class="i xs" aria-hidden="true"><use href="#i-plus"></use></svg>Add model</span>
  </div>
  <div class="card">
    <span class="hd"><svg class="i xs" aria-hidden="true"><use href="#i-layers"></use></svg>Split &amp; CV</span>
    <div class="row" style="gap:.5rem;"><div class="range" style="min-width:0; flex:1;"><div class="fill"></div><div class="knob"></div></div><span class="num" style="font-size:.75rem;">80%</span></div>
    <span class="badge default num" style="align-self:flex-start;">TS CV · 5 slices</span>
  </div>
  <div class="card">
    <span class="hd"><svg class="i xs" aria-hidden="true"><use href="#i-sliders"></use></svg>Tuning</span>
    <span class="switch" style="font-size:.75rem;"><span class="track"><span class="thumb"></span></span>Off — models run with defaults</span>
  </div>
  <div class="card">
    <span class="hd"><svg class="i xs" aria-hidden="true"><use href="#i-play"></use></svg>Execute</span>
    <div class="field"><span class="label">Fit mode</span><span class="input">Standard<svg class="i xs" aria-hidden="true"><use href="#i-chev-d"></use></svg></span></div>
    <span class="num" style="font-size:.75rem; color:var(--muted);">1 workflow · ~6 fits · ≈ 10 s</span>
  </div>
</div>'''

STAGE = f'''<div style="display:flex; flex-direction:column; gap:.75rem; flex:1; min-width:0;">
  <div style="display:flex; align-items:center; gap:.5rem;">
    <span style="font-size:1rem; font-weight:600;">Recipe pipeline</span>
    <span class="mono" style="font-size:.8125rem; color:var(--muted);">sales ~ price + promo + temp + holiday</span>
    <span class="tbtn accent" style="margin-left:auto;"><svg class="i xs" aria-hidden="true"><use href="#i-sparkles"></use></svg>Recommend steps</span>
  </div>
  <div class="canvasgrid" style="border:1.5px dashed var(--border-strong); border-radius:.75rem; flex:1; min-height:22rem; display:flex; align-items:center; justify-content:center; gap:.75rem; padding:2rem; flex-wrap:wrap;">
    <div class="node">
      <span class="nm">sales ~ .</span>
      <span class="ds">4 predictors</span>
    </div>
    {icon("chev-r", cls="i arrow")}
    <div class="node">
      <span class="nm">Normalize</span>
      <span class="ds">all numeric</span>
    </div>
    {icon("chev-r", cls="i arrow")}
    <div class="node sel">
      <span class="nm">Lag</span>
      <span class="ds">sales · 1, 7</span>
    </div>
    {icon("chev-r", cls="i arrow")}
    <div class="node" style="border-style:dashed; color:var(--accent-text); border-color:var(--accent-text);">
      <svg class="i" aria-hidden="true"><use href="#i-plus"></use></svg>
      <span class="nm" style="color:var(--accent-text);">Add step</span>
    </div>
  </div>
  <div class="row"><span class="hatch"><svg class="i xs" aria-hidden="true"><use href="#i-chev-r"></use></svg>Compare preprocessing strategies ▸</span><span style="font-size:.75rem; color: var(--muted);">Batch Matrix — run every recipe against every model as one WorkflowSet</span></div>
</div>'''

DRAWER = f'''<div style="display:flex; flex-direction:column; gap:.75rem; width:19rem; flex-shrink:0; border:1px solid var(--border); border-radius:.5rem; background:var(--surface); padding:.75rem 1rem; align-self:flex-start; position:sticky; top:1rem;">
  <div style="display:flex; align-items:center; gap:.5rem;">
    <span style="font-size:.7rem; color:var(--muted);">Recipe →</span><span style="font-size:.875rem; font-weight:600;">Lag</span><span class="badge default">step 2</span>
    <span class="ico" style="margin-left:auto;" aria-label="Close details"><svg class="i xs" style="transform: rotate(45deg);" aria-hidden="true"><use href="#i-plus"></use></svg></span>
  </div>
  <p style="margin:0; font-size:.75rem; color: var(--muted);">Adds lagged copies of the selected columns. Leak-safe: uses past values only.</p>
  <div class="field"><span class="label">Columns</span><span class="input"><span class="chip" style="padding:.125rem .375rem;">sales</span><span style="flex:1;"></span><svg class="i xs" aria-hidden="true"><use href="#i-chev-d"></use></svg></span></div>
  <div class="field"><span class="label">Lags</span><span class="input mono num">1, 7</span></div>
  <div class="field"><span class="label">Group by (panel)</span><span class="input">— <svg class="i xs" aria-hidden="true"><use href="#i-chev-d"></use></svg></span></div>
  <div class="field"><span class="label">Prefix</span><span class="input mono">lag_</span></div>
  <div style="display:flex; align-items:center; gap:.5rem; padding-top:.25rem; border-top:1px solid var(--border);"><span class="tbtn">Duplicate step</span><span class="tbtn" style="color: var(--destructive); margin-left:auto;">Remove step</span></div>
  <p style="margin:.25rem 0 0; font-size:.65rem; color:var(--muted);">Selecting a model, a split field or a tuning knob on the left opens its own details here — one drawer, whatever is selected.</p>
</div>'''

RUNBAR = f'''<div class="runbar">
  <div style="display: flex; flex-direction: column; gap: .125rem; min-width: 0;">
    <span style="font-size: .875rem; color: var(--on-surface);"><strong>Will do:</strong> fit 1 recipe × 1 model with 5-slice time-series CV</span>
    <span class="num" style="font-size: .75rem; color: var(--muted);">1 workflow · 6 fits · ≈ 10 s · standard fit mode</span>
  </div>
  <div style="margin-left: auto; display: flex; align-items: center; gap: .5rem;">
    <span class="btn ghost">View last results</span>
    <span class="btn primary" style="padding: .5rem 1rem; font-size: .875rem;"><svg class="i" aria-hidden="true"><use href="#i-play"></use></svg>Start workflow</span>
  </div>
</div>'''

body = note() + TOPBAR + f'<div style="display:flex; gap:1.25rem; flex:1; min-height:0;">{LEFT}{STAGE}{DRAWER}</div>' + RUNBAR
open('DirectionCanvas.dc.html','w').write(page(body, 1440, 1020))
print("ok")
