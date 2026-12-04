import sys
helmet = open('_shared_helmet.txt').read()
defs = open('_shared_defs.txt').read()
DARK = ("--bg: #0f172a; --surface: #1e293b; --surface-2: #334155; --on-surface: #e2e8f0; --on-surface-muted: #cbd5e1; "
        "--muted: #94a3b8; --text-faint: #64748b; --border: #334155; --border-strong: #475569; --primary: #10b981; "
        "--on-primary: #0f172a; --accent-text: #34d399; --warning: #fbbf24; --info: #60a5fa; --success: #4ade80; "
        "--destructive: #f87171; --state-overlay: rgba(255,255,255,0.06);")
EXTRA_CSS = """
    .tab { padding: .25rem .5rem; font-size: .75rem; font-weight: 500; border-radius: .25rem; color: var(--on-surface-muted); }
    .tab.on { background: var(--primary); color: var(--on-primary); }
    .tbtn { display: inline-flex; align-items: center; gap: .375rem; border-radius: .25rem; padding: .25rem .5rem; font-size: .75rem; color: var(--on-surface-muted); white-space: nowrap; }
    .tbtn.accent { color: var(--accent-text); }
    .step { display: flex; align-items: center; gap: .75rem; padding: .625rem .75rem; border: 1px solid var(--border); border-radius: .5rem; background: var(--surface); }
    .step.sel { border-color: var(--primary); box-shadow: 0 0 0 1px var(--primary); }
    .step .n { width: 1.25rem; height: 1.25rem; border-radius: 9999px; background: var(--surface-2); color: var(--muted); font-size: .65rem; display: inline-flex; align-items: center; justify-content: center; }
    .step .name { font-size: .875rem; font-weight: 500; color: var(--on-surface); }
    .step .meta { font-size: .75rem; color: var(--muted); }
    .ico { width: 1.75rem; height: 1.75rem; border-radius: .375rem; display: inline-flex; align-items: center; justify-content: center; color: var(--muted); }
    .libcat { display: flex; align-items: center; justify-content: space-between; padding: .25rem .5rem; border-radius: .375rem; font-size: .75rem; color: var(--muted); }
    .libcat.on { background: color-mix(in srgb, var(--primary) 14%, transparent); color: var(--on-surface); font-weight: 500; }
    .librow { display: flex; align-items: center; gap: .5rem; padding: .375rem .5rem; border-radius: .375rem; border: 1px solid var(--border); background: var(--surface); }
    .librow .nm { font-size: .75rem; font-weight: 500; color: var(--on-surface); }
    .librow .ds { font-size: .65rem; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .wire { border: 1.5px dashed var(--border-strong); border-radius: .5rem; background: transparent; color: var(--muted); font-size: .75rem; display: flex; align-items: center; justify-content: center; text-align: center; padding: .5rem; }
    .wire.solid { border-style: solid; background: var(--surface); }
    .wire.accent { border-color: var(--accent-text); color: var(--accent-text); }

    .vstep { display:flex; align-items:flex-start; gap:.625rem; padding:.625rem .75rem; border-radius:.5rem; }
    .vstep.on { background: color-mix(in srgb, var(--primary) 14%, transparent); }
    .vstep .lbl { display:flex; align-items:center; gap:.375rem; font-size:.8125rem; font-weight:500; color:var(--on-surface); }
    .vstep .sum { font-size:.65rem; color:var(--muted); margin-top:.125rem; }
    .vstep.gated { opacity:.55; }
    .card { border:1px solid var(--border); border-radius:.5rem; background:var(--surface); padding:.75rem; display:flex; flex-direction:column; gap:.5rem; }
    .card .hd { display:flex; align-items:center; gap:.375rem; font-size:.75rem; font-weight:600; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
    .node { display:flex; flex-direction:column; align-items:center; gap:.25rem; padding:.75rem 1rem; border:1px solid var(--border-strong); border-radius:.625rem; background:var(--surface); min-width:8rem; text-align:center; }
    .node.sel { border-color:var(--primary); box-shadow:0 0 0 2px color-mix(in srgb, var(--primary) 35%, transparent); }
    .node .nm { font-size:.8125rem; font-weight:600; color:var(--on-surface); }
    .node .ds { font-size:.65rem; color:var(--muted); }
    .arrow { color:var(--muted); flex-shrink:0; }
    .canvasgrid { background-image: radial-gradient(circle, var(--border) 1px, transparent 1px); background-size: 22px 22px; }
    .runbar { margin-top:auto; position:sticky; bottom:0; z-index:6; padding:.75rem 1rem; background:var(--surface); border-top:1px solid var(--border); box-shadow:0 -6px 16px -8px rgba(0,0,0,.45); border-top-left-radius:8px; border-top-right-radius:8px; display:flex; align-items:center; gap:1rem; }
"""
def icon(name, cls="i", style=""):
    s = f' style="{style}"' if style else ''
    return f'<svg class="{cls}"{s} aria-hidden="true"><use href="#i-{name}"></use></svg>'

def page(body, w, h, script=None):
    hm = helmet.replace("</style>", EXTRA_CSS + "  </style>")
    sc = script or ""
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <script src="./support.js"></script>
</head>
<body>
<x-dc>
<helmet>{hm}</helmet>
<div style="position: relative; display: flex; flex-direction: column; gap: 1rem; width: {w}px; min-height: {h}px; padding: 1rem; {DARK} background: var(--bg); color: var(--on-surface); font-family: 'Inter', system-ui, sans-serif;">
  {defs}
{body}
</div>
</x-dc>
{sc}
</body>
</html>
"""
