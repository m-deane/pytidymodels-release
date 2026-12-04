"""CLI for the native DDODS figure API.

Style A (ayu dark since 2026-12-03) is the canonical textbook default. Pass ``--style B``
only for special-case gradient slides.

Examples::

    python -m textbook.ddods_styling_guide preview
    python -m textbook.ddods_styling_guide flow --steps "prep,bake,fit" --title "Recipe path" -o /tmp/recipe
    python textbook/scripts/ddods_figure.py comparison --panels "Holdout|Nested CV" --style B -o /tmp/cv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .graphics.ddods_figures import (
    PREVIEW_STEMS,
    Style,
    annotated_code_window,
    build_preview_figure,
    comparison,
    flow_diagram,
    partition_bars,
    save,
    transformation,
    width_comparison,
    write_annotated_code_svg,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREVIEW = REPO_ROOT / "textbook" / "textbook" / "assets" / "images" / "ddods-style-preview"


def _split_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def cmd_preview(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stems = list(PREVIEW_STEMS) if args.stem == "all" else [args.stem]
    for stem in stems:
        paths = save(build_preview_figure(stem), stem, out)
        for path in paths:
            print("wrote", path)
    extra = write_annotated_code_svg(out)
    if extra:
        print("wrote", extra)
    return 0


def cmd_flow(args: argparse.Namespace) -> int:
    steps = _split_csv(args.steps)
    if not steps:
        raise SystemExit("--steps is required (comma-separated labels)")
    fig = flow_diagram(
        steps,
        title=args.title,
        style=Style.parse(args.style),
        colors=_split_csv(args.colors) or None,
        orientation=args.orientation,
        footnote=args.footnote,
    )
    for path in save(fig, args.out, Path(args.out).parent or Path(".")):
        print("wrote", path)
    return 0


def cmd_comparison(args: argparse.Namespace) -> int:
    panels = [p.strip() for p in (args.panels or "").split("|") if p.strip()]
    if len(panels) < 2:
        raise SystemExit("--panels needs at least two titles separated by |")
    fig = comparison(panels, title=args.title, style=Style.parse(args.style), subtitle=args.subtitle)
    for path in save(fig, args.out, Path(args.out).parent or Path(".")):
        print("wrote", path)
    return 0


def cmd_partition(args: argparse.Namespace) -> int:
    labels = [p.strip() for p in (args.labels or "Holdout|CV|Nested").split("|") if p.strip()]
    splits = [
        {"title": labels[0] if labels else "Holdout", "bars": [[(0.78, "data"), (0.22, "coral")]], "body": "Train once."},
        {"title": labels[1] if len(labels) > 1 else "CV", "bars": [[(0.70, "data"), (0.20, "gold"), (0.10, "rest")]], "body": "Assess slides."},
        {"title": labels[2] if len(labels) > 2 else "Nested", "bars": [[(0.78, "data"), (0.22, "coral")]], "body": "Outer sealed."},
    ][: len(labels)]
    fig = partition_bars(splits, title=args.title, style=Style.parse(args.style), subtitle=args.subtitle)
    for path in save(fig, args.out, Path(args.out).parent or Path(".")):
        print("wrote", path)
    return 0


def cmd_width(args: argparse.Namespace) -> int:
    fig = width_comparison(title=args.title, style=Style.parse(args.style), subtitle=args.subtitle)
    for path in save(fig, args.out, Path(args.out).parent or Path(".")):
        print("wrote", path)
    return 0


def cmd_transform(args: argparse.Namespace) -> int:
    fig = transformation(
        args.input,
        args.process,
        args.output,
        title=args.title,
        style=Style.parse(args.style),
        warning=args.warning,
    )
    for path in save(fig, args.out, Path(args.out).parent or Path(".")):
        print("wrote", path)
    return 0


def cmd_code(args: argparse.Namespace) -> int:
    source = Path(args.file).read_text(encoding="utf-8") if args.file else args.code
    if not source:
        raise SystemExit("pass --file or --code")
    anns = []
    for raw in args.annotate or []:
        if ":" not in raw:
            continue
        line, text = raw.split(":", 1)
        anns.append({"line": int(line), "text": text.strip()})
    fig = annotated_code_window(
        source,
        filename=args.filename or (Path(args.file).name if args.file else "snippet.py"),
        annotations=anns,
        title=args.title,
        style=Style.parse(args.style),
    )
    for path in save(fig, args.out, Path(args.out).parent or Path(".")):
        print("wrote", path)
    return 0


def _add_common(parser: argparse.ArgumentParser, default_title: str) -> None:
    parser.add_argument("--title", default=default_title)
    parser.add_argument(
        "--style",
        default="A",
        help="A (canonical, ayu dark, default) or B (special-case gradient slide)",
    )
    parser.add_argument("--subtitle", default=None)
    parser.add_argument("-o", "--out", required=True, help="Output path stem (png+svg written beside it)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m textbook.ddods_styling_guide",
        description=(
            "Generate original DDODS-style teaching figures (no scraped art). "
            "Style A (whiteboard) is the canonical textbook default; "
            "Style B is opt-in for special-case gradient slides."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    preview = sub.add_parser("preview", help="Regenerate the style-preview gallery via the API")
    preview.add_argument("--out", default=str(DEFAULT_PREVIEW), help="Output directory")
    preview.add_argument("--stem", default="all", help="One stem or 'all'")
    preview.set_defaults(func=cmd_preview)

    flow = sub.add_parser("flow", help="Algorithm / approve-gate flow")
    flow.add_argument("--steps", required=True, help="Comma-separated step labels")
    flow.add_argument("--colors", default=None, help="Comma-separated pastel names")
    flow.add_argument("--orientation", choices=("horizontal", "vertical"), default="horizontal")
    flow.add_argument("--footnote", default=None)
    _add_common(flow, "Process flow")
    flow.set_defaults(func=cmd_flow)

    compare = sub.add_parser("comparison", help="Side-by-side concept comparison")
    compare.add_argument("--panels", required=True, help="Panel titles separated by |")
    _add_common(compare, "Comparison")
    compare.set_defaults(func=cmd_comparison)

    part = sub.add_parser("partition", help="Holdout / CV / nested partition bars")
    part.add_argument("--labels", default="Holdout|CV|Nested")
    _add_common(part, "Holdout vs CV vs Nested CV")
    part.set_defaults(func=cmd_partition)

    width = sub.add_parser("width", help="Point vs interval comparison")
    _add_common(width, "Point vs conformal")
    width.set_defaults(func=cmd_width)

    trans = sub.add_parser("transform", help="Input → process → output")
    trans.add_argument("--input", required=True)
    trans.add_argument("--process", required=True)
    trans.add_argument("--output", required=True)
    trans.add_argument("--warning", default=None)
    _add_common(trans, "Transformation")
    trans.set_defaults(func=cmd_transform)

    code = sub.add_parser("code", help="Annotated traffic-light code window")
    code.add_argument("--file", default=None)
    code.add_argument("--code", default=None)
    code.add_argument("--filename", default=None)
    code.add_argument("--annotate", action="append", default=[], help="line:text (repeatable)")
    _add_common(code, "recipe  →  workflow  →  fit")
    code.set_defaults(func=cmd_code)
    return parser


def main(argv: list[str] | None = None) -> int:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
