from _build import page, icon
I = icon
def box(label, h="3rem", extra="", cls="wire"):
    return f'<div class="{cls}" style="min-height:{h}; {extra}">{label}</div>'

def note(title, motivation, tradeoff):
    return f'''<div style="display:flex; gap:2rem; align-items:flex-start; padding:.75rem 1rem; border:1px solid var(--border); border-radius:.5rem; background: var(--surface);">
      <span style="font-size:1.25rem; font-weight:600; white-space:nowrap;">{title}</span>
      <span style="font-size:.875rem; color: var(--on-surface-muted);"><strong style="color: var(--accent-text);">Why:</strong> {motivation}</span>
      <span style="font-size:.875rem; color: var(--on-surface-muted);"><strong style="color: var(--warning);">Trade-off:</strong> {tradeoff}</span>
      <span class="badge default" style="margin-left:auto; white-space:nowrap;">not chosen · low-fi sketch</span>
    </div>'''

studio = f'''
  {note("Direction: Studio", "Left stepper rail, ONE section on screen at a time (wizard-like) with Next / Previous — maximum focus per decision, no long scroll.", "Loses the at-a-glance overview and scroll-spy spine; cross-section context (e.g. fit-count ledger reacting to CV changes) needs a persistent rail anyway; biggest departure from today, most test churn.")}
  <div style="display:grid; grid-template-columns: 14rem minmax(0,1fr) 18rem; gap:1rem; flex:1; min-height:0;">
    <div style="display:flex; flex-direction:column; gap:.5rem;">
      {box("Data ✓","2.75rem","", "wire solid")}{box("Recipe ◐ (current)","2.75rem","", "wire accent")}{box("Model ✓","2.75rem","", "wire solid")}{box("Split ✓","2.75rem","", "wire solid")}{box("Tuning ○","2.75rem","", "wire solid")}{box("Execute (gated) → Run","2.75rem","", "wire solid")}
      <div style="flex:1;"></div>{box("Depth: Guided · Standard · Expert","2.5rem")}{box("Code pane toggle","2.5rem")}
    </div>
    <div style="display:flex; flex-direction:column; gap:.75rem;">
      {box("RECIPE — one section fills the stage","3rem","font-size:1rem; font-weight:600;", "wire solid")}
      {box("Sentence: Predict sales from 4 predictors; normalise, lag 1/7","2.5rem")}
      {box("Formula strip · Configure ▾","2.5rem")}
      <div style="display:grid; grid-template-columns: minmax(0,1fr) 16rem; gap:.75rem; flex:1;">{box("Pipeline canvas (steps) · + Add step opens palette","18rem")}{box("Inspector (selected step)","18rem")}</div>
      <div style="display:flex; gap:.75rem;">{box("← Previous: Data","2.75rem","flex:1;")}{box("Next: Model →","2.75rem","flex:1;", "wire accent")}</div>
    </div>
    <div style="display:flex; flex-direction:column; gap:.75rem;">
      {box("Fit-cost ledger: 1 × 1 × 5 = 6 fits · ≈10 s","5rem")}{box("Setup with AI","2.5rem")}{box("Start from a template","2.5rem")}
      <div style="flex:1;"></div>{box("▶ Start workflow","3rem","", "wire accent")}
    </div>
  </div>'''

canvas = f'''
  {note("Direction: Canvas", "The recipe PIPELINE is the hero — a big central canvas; model / split / tuning are compact cards around it and every detail opens in one right-hand drawer. Best for recipe-heavy iteration.", "Biases the page toward preprocessing; users whose work is model comparison or CV design get second-class cards; the drawer hides context while editing; a spatial layout is hardest to keep working at md widths and with the 50% Code pane.")}
  <div style="display:grid; grid-template-columns: 16rem minmax(0,1fr) 20rem; gap:1rem; flex:1; min-height:0;">
    <div style="display:flex; flex-direction:column; gap:.75rem;">
      {box("Data · sales_weekly.csv · Y: sales","4rem","", "wire solid")}
      {box("Model card · Linear Regression ✓ · + Add","5rem","", "wire solid")}
      {box("Split card · 80% · TS CV 5 slices","5rem","", "wire solid")}
      {box("Tuning card · off","4rem","", "wire solid")}
      {box("Execute card · standard · 6 fits","4rem","", "wire solid")}
    </div>
    <div style="display:flex; flex-direction:column; gap:.75rem;">
      {box("PIPELINE CANVAS (hero)","2.5rem","font-size:1rem; font-weight:600;", "wire solid")}
      <div style="display:flex; gap:.75rem; align-items:center; justify-content:center; flex:1; min-height:18rem; border:1.5px dashed var(--border-strong); border-radius:.5rem;">
        {box("sales ~ 4 predictors","4rem","width:9rem;")}<span style="color: var(--muted);">→</span>{box("Normalize","4rem","width:8rem;")}<span style="color: var(--muted);">→</span>{box("Lag 1, 7","4rem","width:8rem;", "wire accent")}<span style="color: var(--muted);">→</span>{box("Fourier K=3","4rem","width:8rem;")}<span style="color: var(--muted);">→</span>{box("+ Add step","4rem","width:8rem;")}
      </div>
      {box("Templates · Setup with AI · Code","2.5rem")}
    </div>
    <div style="display:flex; flex-direction:column; gap:.75rem;">
      {box("DRAWER — details of whatever is selected (step Lag)","3rem","", "wire accent")}{box("Columns · lags · group_by · prefix","10rem")}{box("Fit-cost ledger","4rem")}<div style="flex:1;"></div>{box("▶ Start workflow","3rem","", "wire accent")}
    </div>
  </div>'''

open('DirectionStudio.dc.html','w').write(page(studio, 1440, 900))
open('DirectionCanvas.dc.html','w').write(page(canvas, 1440, 900))
print("ok")
