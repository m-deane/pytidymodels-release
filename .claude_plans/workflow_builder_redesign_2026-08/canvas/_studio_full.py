from _build import page, icon
I = icon

def note():
    return '''<div style="display:flex; gap:2rem; align-items:flex-start; padding:.75rem 1rem; border:1px solid var(--border); border-radius:.5rem; background: var(--surface);">
      <span style="font-size:1.25rem; font-weight:600; white-space:nowrap;">Direction: Studio</span>
      <span style="font-size:.875rem; color: var(--on-surface-muted);"><strong style="color: var(--accent-text);">Why:</strong> maximum focus per decision — a wizard-like left stepper puts exactly one section on screen at a time, with Next/Previous, so nothing competes for attention while you configure it.</span>
      <span style="font-size:.875rem; color: var(--on-surface-muted);"><strong style="color: var(--warning);">Trade-off:</strong> loses the at-a-glance overview and scroll-spy spine the Ledger keeps; cross-section context (the fit-cost ledger reacting to a CV change) needs its own persistent rail anyway; biggest structural departure from today, so the most test churn to ship.</span>
      <span class="badge default" style="margin-left:auto; white-space:nowrap;">full mockup · vs Ledger (shipped) &amp; Canvas</span>
    </div>'''

def vstep(icon_name, label, status_icon, status_color, summary, active=False, gated=False):
    cls = "vstep" + (" on" if active else "") + (" gated" if gated else "")
    return f'''<div class="{cls}">
      <svg class="i" style="color:{status_color}; margin-top:.0625rem;" aria-hidden="true"><use href="#i-{status_icon}"></use></svg>
      <span style="display:flex; flex-direction:column; min-width:0;">
        <span class="lbl"><svg class="i xs" style="color:var(--muted);" aria-hidden="true"><use href="#i-{icon_name}"></use></svg>{label}</span>
        <span class="sum num">{summary}</span>
      </span>
    </div>'''

RAIL = f'''<div style="display:flex; flex-direction:column; gap:.25rem; width:15rem; flex-shrink:0;">
  <span style="font-size:.7rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); padding:0 .75rem .375rem;">Build &amp; Execute</span>
  {vstep("database","Data","check-circle","var(--accent-text)","sales_weekly.csv · 312 × 9")}
  {vstep("chef","Recipe","circle-dot","var(--on-surface-muted)","1 recipe · 2 steps", active=True)}
  {vstep("cpu","Model","check-circle","var(--accent-text)","1 model enabled")}
  {vstep("layers","Split","check-circle","var(--accent-text)","80% train · TS CV, 5 slices")}
  {vstep("sliders","Tuning","circle","var(--text-faint)","No tunables")}
  {vstep("play","Execute","lock","var(--text-faint)","Needs Recipe + Model complete", gated=True)}
  <div style="flex:1;"></div>
  <div style="display:flex; flex-direction:column; gap:.5rem; padding:.75rem; border-top:1px solid var(--border);">
    <span class="label">Depth</span>
    <div class="seg" role="radiogroup" aria-label="Builder depth" style="width:100%;"><span class="on" style="flex:1; text-align:center;">Guided</span><span style="flex:1; text-align:center;">Standard</span><span style="flex:1; text-align:center;">Expert</span></div>
    <span class="tbtn tool" style="justify-content:center;"><svg class="i xs" aria-hidden="true"><use href="#i-code"></use></svg>Show code for this step</span>
  </div>
</div>'''

CENTER = f'''<div style="display:flex; flex-direction:column; gap:.75rem; flex:1; min-width:0;">
  <div style="display:flex; align-items:center; gap:.75rem;">
    <svg class="i md" style="color:var(--muted);" aria-hidden="true"><use href="#i-chef"></use></svg>
    <span style="font-size:1.125rem; font-weight:600;">Recipe</span>
    <span class="badge info num">1 recipe</span>
    <span style="font-size:.75rem; color:var(--muted); margin-left:auto;">Step 2 of 6</span>
  </div>
  <p class="sentence">Predict <strong>sales</strong> from 4 predictors; normalise the predictors, then add lags 1 and 7 of sales.</p>

  <div style="display:flex; align-items:center; gap:.75rem; padding:.5rem .75rem; border:1px solid var(--border); border-radius:.5rem; background: var(--surface);">
    <svg class="i" style="color: var(--muted);" aria-hidden="true"><use href="#i-layout"></use></svg><span style="font-size:.875rem; font-weight:500;">Variable shortlist</span><span class="badge default num">No shortlists yet</span>
    <span class="tbtn" style="margin-left:auto;">Show <svg class="i xs" aria-hidden="true"><use href="#i-chev-d"></use></svg></span>
  </div>

  <div style="display:flex; align-items:center; justify-content:space-between; gap:.75rem; flex-wrap:wrap; padding-bottom:.5rem; border-bottom:1px solid var(--border);">
    <div style="display:flex; align-items:center; gap:.25rem;" role="tablist" aria-label="Recipes">
      <span class="tab on">Basic Recipe <span class="num" style="opacity:.7; margin-left:.25rem;">2</span></span>
      <span class="tbtn accent"><svg class="i xs" aria-hidden="true"><use href="#i-plus"></use></svg>Add</span>
      <span class="tbtn"><svg class="i xs" aria-hidden="true"><use href="#i-layout"></use></svg>Duplicate</span>
    </div>
    <div style="display:flex; align-items:center; gap:.25rem; flex-wrap:wrap;">
      <span class="tbtn accent">Formula grid</span>
      <span class="tbtn accent"><svg class="i xs" aria-hidden="true"><use href="#i-layers"></use></svg>Recipe grid</span>
      <span class="tbtn accent"><svg class="i xs" aria-hidden="true"><use href="#i-wand"></use></svg>Advanced formula</span>
      <span style="width:1px; height:1rem; background: var(--border);"></span>
      <span class="tbtn"><svg class="i xs" aria-hidden="true"><use href="#i-download"></use></svg>Save as template</span>
      <span class="tbtn"><svg class="i xs" aria-hidden="true"><use href="#i-code"></use></svg>Preview</span>
      <span class="btn primary"><svg class="i xs" aria-hidden="true"><use href="#i-plus"></use></svg>Add step</span>
    </div>
  </div>

  <div style="display:flex; align-items:center; gap:.75rem; padding:.5rem .75rem; border:1px solid var(--border); border-radius:.5rem; background: var(--surface);">
    <span class="label">Formula</span><span class="mono" style="font-size:.875rem; color: var(--on-surface);">sales ~ price + promo + temp + holiday</span><span class="badge default num">4 predictors</span>
    <span class="hatch" style="margin-left:auto;"><svg class="i xs" aria-hidden="true"><use href="#i-chev-r"></use></svg>Configure</span>
  </div>

  <div style="display:grid; grid-template-columns: minmax(0,1fr) 18rem; gap:1rem; align-items:start; flex:1;">
    <div style="display:flex; flex-direction:column; gap:.5rem;">
      <div style="display:flex; align-items:center; gap:.5rem;"><span style="font-size:.75rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em; color: var(--muted);">Pipeline</span><span class="badge default num">2 steps</span></div>
      <div class="step">
        <span class="ico" style="cursor: grab;"><svg class="i xs" aria-hidden="true"><use href="#i-grip"></use></svg></span>
        <span class="n num">1</span>
        <span style="display:flex; flex-direction:column; flex:1; min-width:0;"><span class="name">Normalize</span><span class="meta">all numeric predictors</span></span>
        <span class="switch"><span class="track on"><span class="thumb"></span></span></span>
        <span class="ico" aria-label="Open settings for Normalize"><svg class="i xs" aria-hidden="true"><use href="#i-sliders"></use></svg></span>
      </div>
      <div class="step sel">
        <span class="ico" style="cursor: grab;"><svg class="i xs" aria-hidden="true"><use href="#i-grip"></use></svg></span>
        <span class="n num">2</span>
        <span style="display:flex; flex-direction:column; flex:1; min-width:0;"><span class="name">Lag</span><span class="meta">sales · lags 1, 7</span></span>
        <span class="switch"><span class="track on"><span class="thumb"></span></span></span>
        <span class="ico" aria-label="Open settings for Lag"><svg class="i xs" aria-hidden="true"><use href="#i-sliders"></use></svg></span>
      </div>
      <div class="wire" style="padding:.75rem;">Press <strong style="margin:0 .25rem;">+ Add step</strong> above to insert another</div>
      <div class="row"><span class="hatch"><svg class="i xs" aria-hidden="true"><use href="#i-chev-r"></use></svg>Compare preprocessing strategies ▸</span></div>
    </div>
    <div style="border:1px solid var(--border); border-radius:.5rem; background: var(--surface); display:flex; flex-direction:column; gap:.75rem; padding:.75rem 1rem; position: sticky; top: 1rem;">
      <div style="display:flex; align-items:center; gap:.5rem;"><span style="font-size:.875rem; font-weight:600;">Lag</span><span class="badge default">step 2</span></div>
      <p style="margin:0; font-size:.75rem; color: var(--muted);">Adds lagged copies of the selected columns. Leak-safe: uses past values only.</p>
      <div class="field"><span class="label">Columns</span><span class="input"><span class="chip" style="padding:.125rem .375rem;">sales</span><span style="flex:1;"></span><svg class="i xs" aria-hidden="true"><use href="#i-chev-d"></use></svg></span></div>
      <div class="field"><span class="label">Lags</span><span class="input mono num">1, 7</span></div>
      <div class="field"><span class="label">Group by (panel)</span><span class="input">— <svg class="i xs" aria-hidden="true"><use href="#i-chev-d"></use></svg></span></div>
    </div>
  </div>

  <div style="display:flex; gap:.75rem;">
    <span class="btn tool" style="flex:1; justify-content:flex-start;"><svg class="i xs" style="transform:rotate(180deg);" aria-hidden="true"><use href="#i-chev-r"></use></svg>Previous: Data</span>
    <span class="btn accent-soft" style="flex:1; justify-content:flex-end;">Next: Model<svg class="i xs" aria-hidden="true"><use href="#i-chev-r"></use></svg></span>
  </div>
</div>'''

CONTEXT_RAIL = f'''<div style="display:flex; flex-direction:column; gap:.75rem; width:16rem; flex-shrink:0;">
  <div class="card">
    <span class="hd"><svg class="i xs" aria-hidden="true"><use href="#i-layout"></use></svg>Fit-cost ledger</span>
    <span style="font-size:.8125rem; color:var(--on-surface);">1 recipe × 1 model × 5 folds</span>
    <span class="num" style="font-size:1.125rem; font-weight:700; color:var(--accent-text);">6 fits <span style="font-size:.75rem; font-weight:400; color:var(--muted);">≈ 10 s</span></span>
  </div>
  <span class="btn accent-soft" style="justify-content:flex-start;"><svg class="i xs" aria-hidden="true"><use href="#i-wand"></use></svg>Setup with AI</span>
  <span class="btn outline" style="justify-content:flex-start;"><svg class="i xs" aria-hidden="true"><use href="#i-layout"></use></svg>Start from a template</span>
  <span class="btn tool" style="justify-content:flex-start;"><svg class="i xs" aria-hidden="true"><use href="#i-more"></use></svg>Clear all · reset</span>
  <div style="flex:1;"></div>
  <div class="card" style="gap:.625rem;">
    <span style="font-size:.8125rem; color:var(--on-surface);"><strong>Will do:</strong> fit 1 recipe × 1 model, 5-slice time-series CV</span>
    <span class="btn primary" style="justify-content:center;"><svg class="i xs" aria-hidden="true"><use href="#i-play"></use></svg>Start workflow</span>
    <span style="font-size:.65rem; color:var(--muted); text-align:center;">Reachable from any step</span>
  </div>
</div>'''

body = note() + f'<div style="display:flex; gap:1.25rem; flex:1; min-height:0;">{RAIL}{CENTER}{CONTEXT_RAIL}</div>'
open('DirectionStudio.dc.html','w').write(page(body, 1440, 1080))
print("ok")
