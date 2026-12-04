"""
Generate the Chapter 44 MCP tool-map figure.

Module list and per-module tool counts are COMPUTED at run time:
  * module order comes from py_mcp/server.py ``_TOOL_MODULES`` (parsed with ast)
  * tool counts come from py_mcp/tools/*.py, counting functions decorated with
    ``mcp.tool`` (same method as tests/test_mcp/test_annotations_and_counts.py
    ``_decorator_count``).

Outputs:
  textbook/textbook/images/ch44_mcp_tool_map.png
  textbook-site/docs/assets/images/concepts/ch44-mcp-tool-map.png
"""
import ast
import os
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)
REPO = os.path.dirname(SITE)

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "textbook" / "ddods_styling_guide" / "graphics"))
import ayu_dark  # noqa: E402  DDODS ayu night-owl theme (shared with textbook/scripts)
ayu_dark.apply()

COLORS = dict(ayu_dark.COLORS)  # ayu night-owl palette
SAVEFIG_KWARGS = {'dpi': 100, 'bbox_inches': 'tight', 'pad_inches': 0.3, 'facecolor': ayu_dark.AYU_BG}

OUT_BOOK = os.path.join(REPO, 'textbook', 'textbook', 'images', 'ch44_mcp_tool_map.png')
OUT_SITE = os.path.join(SITE, 'docs', 'assets', 'images', 'concepts', 'ch44-mcp-tool-map.png')

# Grouping (presentation only). Any computed module missing here lands in "Other".
GROUPS = [
    ('Discover, data,\nmodel, recipes', 'teal', 'light_teal',
     ['metadata', 'data', 'modeling', 'recipes']),
    ('Tune, evaluate,\ncompose', 'blue', 'light_blue',
     ['tuning', 'evaluation', 'workflowsets', 'composition']),
    ('Analysis\n(explain, plot)', 'purple', 'light_purple',
     ['sensitivity', 'interpretation', 'visualization']),
    ('Plan, causal, govern,\nsearch, optimize', 'amber', 'light_amber',
     ['planning', 'causal', 'lineage', 'governance', 'search', 'optimize', 'advanced']),
]


def tool_modules():
    """Ordered module short names from server.py _TOOL_MODULES (via ast)."""
    tree = ast.parse(open(os.path.join(REPO, 'py_mcp', 'server.py'), encoding='utf-8').read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == '_TOOL_MODULES' for t in node.targets):
            return [ast.literal_eval(e).rsplit('.', 1)[-1] for e in node.value.elts]
    raise RuntimeError('_TOOL_MODULES not found in py_mcp/server.py')


def count_tools(module):
    path = os.path.join(REPO, 'py_mcp', 'tools', module + '.py')
    tree = ast.parse(open(path, encoding='utf-8').read())
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            n += sum('mcp.tool' in ast.unparse(d) for d in node.decorator_list)
    return n


def box(ax, x, y, w, h, fc, ec, lw=1.5, pad=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad={pad}',
                                facecolor=ayu_dark.fill(fc), edgecolor=ec, linewidth=lw))


def main():
    order = tool_modules()
    counts = {m: count_tools(m) for m in order}
    total_tools, total_mods = sum(counts.values()), len(order)

    groups = []
    placed = set()
    for title, c, lc, mods in GROUPS:
        mods = [m for m in mods if m in counts]
        placed.update(mods)
        groups.append([title, c, lc, mods])
    rest = [m for m in order if m not in placed]
    if rest:
        groups.append(['Other', 'gray', 'light_blue', rest])

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')

    ax.text(7, 7.55, f'py_mcp tool map: {total_mods} modules, {total_tools} tools',
            ha='center', va='center', fontsize=20, fontweight='bold', color=COLORS['dark'])
    ax.text(7, 7.05, 'Module order from server.py _TOOL_MODULES; counts from @mcp.tool decorators',
            ha='center', va='center', fontsize=12, color=COLORS['gray'])

    col_w, gap, x0 = 3.1, 0.3, 0.3
    top, tile_h, tile_gap = 6.6, 0.5, 0.08
    for i, (title, c, lc, mods) in enumerate(groups):
        x = x0 + i * (col_w + gap)
        gsum = sum(counts[m] for m in mods)
        # header
        box(ax, x, top - 1.1, col_w, 1.2, COLORS[c], COLORS[c])
        ax.text(x + col_w / 2, top - 0.3, title, ha='center', va='center',
                fontsize=12, fontweight='bold', color='white', linespacing=1.2)
        ax.text(x + col_w / 2, top - 0.85, f'{len(mods)} modules, {gsum} tools',
                ha='center', va='center', fontsize=11, color='white')
        y = top - 1.1 - 0.2
        for m in mods:
            y -= tile_h
            box(ax, x, y, col_w, tile_h, COLORS[lc] if lc in COLORS else lc, COLORS[c], lw=1.2, pad=0.01)
            ax.text(x + 0.15, y + tile_h / 2, m, ha='left', va='center',
                    fontsize=12, fontweight='bold', color=COLORS['dark'])
            ax.text(x + col_w - 0.15, y + tile_h / 2, f'{counts[m]}', ha='right', va='center',
                    fontsize=13, fontweight='bold', color=COLORS[c])
            y -= tile_gap

    ax.text(7, 0.5, 'Numbers are tools per module. Run `await mcp.list_tools()` for the live source of truth.',
            ha='center', va='center', fontsize=11, color=COLORS['dark'])

    os.makedirs(os.path.dirname(OUT_BOOK), exist_ok=True)
    os.makedirs(os.path.dirname(OUT_SITE), exist_ok=True)
    fig.savefig(OUT_BOOK, **SAVEFIG_KWARGS)
    plt.close(fig)
    shutil.copyfile(OUT_BOOK, OUT_SITE)
    print(f'{total_mods} modules / {total_tools} tools -> {OUT_BOOK}')


if __name__ == '__main__':
    main()
