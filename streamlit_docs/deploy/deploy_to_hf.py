#!/usr/bin/env python3
"""Deploy the py-tidymodels interactive textbook to its HuggingFace Docker Space.

This is the CORRECT deploy path (see ``streamlit_docs/deploy/README.md``). The Space
``helwyr55/py-tidymodels-textbook`` is a curated Docker Space, NOT a git mirror of this
monorepo — so ``git push hf-textbook main:main`` is wrong (it would publish the whole
private tree, and never worked anyway: no ``HF_TOKEN`` was ever configured for it).
Instead we upload only the content ``streamlit_docs/app.py`` actually reads:

    - textbook/textbook/**   -> textbook/textbook/**   (chapters, quickstart, images, ...)
    - docs/**                -> docs/**                (Sphinx .rst/.md SOURCE, not _build/)
    - app.py, requirements.txt, .streamlit/config.toml  (relocated to the Space root)
    - Dockerfile             (the Space runtime manifest, at Space root)
    - SPACE_README.md -> README.md  (HF front-matter: sdk: docker, app_port: 7860)

docs/_build/ (Sphinx HTML build output, ~159 MB) and docs/_static/ (Sphinx theme assets)
are excluded — the app converts .rst/.md source to Markdown at render time and never
reads either.

Auth: you must be logged in as the Space owner. Either run
``huggingface-cli login`` once, or set ``HF_TOKEN`` in the environment. The token
is NOT embedded in any URL.

Usage
-----
    python streamlit_docs/deploy/deploy_to_hf.py --dry-run   # preview, no upload
    python streamlit_docs/deploy/deploy_to_hf.py             # deploy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SPACE_ID = "helwyr55/py-tidymodels-textbook"

ALLOW_PATTERNS = [
    "textbook/textbook/**",
    "docs/**",
]
IGNORE_PATTERNS = [
    "docs/_build/**",  # Sphinx HTML build output (~159 MB) — app reads .rst/.md source only
    "docs/_static/**",  # Sphinx theme assets — unused by the Streamlit app
    "**/__pycache__/**",
    "*.pyc",
    "**/.DS_Store",
]

# Extra remote paths to prune even though nothing local is uploaded to them — orphaned
# content from an earlier, uncurated full-repo push (has its own CLAUDE.md, mkdocs.yml,
# etc. — never read by streamlit_docs/app.py).
ORPHAN_PRUNE_PATTERNS = [
    ".github/**",
    "CHANGELOG.md",
    "LICENSE",
    "scripts/**",
    "ddods_styling_guide/**",
    "textbook-site/**",
]

# Files uploaded individually to the Space root (path_in_repo -> source path
# relative to the repo root).
ROOT_FILES = {
    "app.py": "streamlit_docs/app.py",
    "requirements.txt": "streamlit_docs/requirements.txt",
    ".streamlit/config.toml": "streamlit_docs/.streamlit/config.toml",
    "Dockerfile": "streamlit_docs/deploy/Dockerfile",
    "README.md": "streamlit_docs/deploy/SPACE_README.md",
}


def _repo_root() -> Path:
    # this file lives at <root>/streamlit_docs/deploy/deploy_to_hf.py
    return Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List what would be uploaded and exit without uploading.",
    )
    parser.add_argument(
        "--space",
        default=SPACE_ID,
        help=f"Target HF Space (default: {SPACE_ID}).",
    )
    parser.add_argument(
        "--branch",
        default=None,
        help=(
            "Target a non-default Space branch (created from main if absent). "
            "Use for staging/preview uploads — NOTE: HF Spaces build & serve only "
            "from `main`, so a non-main branch is stored but not auto-built. "
            "Omit to deploy to the live `main` Space."
        ),
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help=(
            "Mirror mode: delete remote files under the managed trees (textbook/textbook/, "
            "docs/) that are absent from this local source, PLUS a fixed list of "
            "known-orphaned top-level Space content left over from an earlier, uncurated "
            "full-repo push (.github/, CHANGELOG.md, LICENSE, scripts/, "
            "ddods_styling_guide/, textbook-site/). Without this, the Space only ever grows."
        ),
    )
    args = parser.parse_args()
    revision = args.branch or None
    delete_patterns = list(ALLOW_PATTERNS) + ORPHAN_PRUNE_PATTERNS if args.prune else None

    root = _repo_root()
    deploy_dir = root / "streamlit_docs" / "deploy"

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print(
            "ERROR: huggingface_hub is not installed. Run:\n"
            "  pip install huggingface_hub",
            file=sys.stderr,
        )
        return 2

    api = HfApi()

    # --- Auth check (skipped for dry-run so you can preview offline) ---
    if not args.dry_run:
        try:
            who = api.whoami()
            print(f"Authenticated as: {who.get('name', '<unknown>')}")
        except Exception as exc:  # noqa: BLE001 — surface any auth failure clearly
            print(
                "ERROR: not authenticated with HuggingFace.\n"
                "  Option A: run `huggingface-cli login` and paste a WRITE token.\n"
                "  Option B: export HF_TOKEN=hf_...  (never embed it in a URL)\n"
                f"  Underlying error: {exc}",
                file=sys.stderr,
            )
            return 3

    # --- Sanity: the manifest / root files exist ---
    missing = [
        root / src for src in ROOT_FILES.values() if not (root / src).is_file()
    ]
    if missing:
        print(
            f"ERROR: missing deploy source file(s): {missing}",
            file=sys.stderr,
        )
        return 4

    print(f"Repo root:    {root}")
    print(f"Target Space: {args.space} (repo_type=space)")
    if revision:
        print(f"Target branch: {revision}  (NOT main — stored but not auto-built)")
    print("Folder upload — allow_patterns:")
    for p in ALLOW_PATTERNS:
        print(f"    + {p}")
    print("Folder upload — ignore_patterns:")
    for p in IGNORE_PATTERNS:
        print(f"    - {p}")
    print("Root files (relocated):")
    for dest, src in ROOT_FILES.items():
        print(f"    {src}  ->  {dest}")
    if delete_patterns:
        print("Prune (mirror) — delete remote files absent locally under:")
        for p in delete_patterns:
            print(f"    ~ {p}")

    if args.dry_run:
        print("\n[dry-run] No upload performed. Re-run without --dry-run to deploy.")
        return 0

    if revision:
        print(f"\nEnsuring branch '{revision}' exists (branched from main if new) ...")
        api.create_branch(
            repo_id=args.space,
            repo_type="space",
            branch=revision,
            exist_ok=True,
        )

    print("\nUploading textbook + docs source ...")
    api.upload_folder(
        repo_id=args.space,
        repo_type="space",
        folder_path=str(root),
        allow_patterns=ALLOW_PATTERNS,
        ignore_patterns=IGNORE_PATTERNS,
        delete_patterns=delete_patterns,
        revision=revision,
        commit_message="Deploy: sync textbook + docs source",
    )

    print("Uploading Space runtime manifest (app.py / requirements.txt / Dockerfile / README) ...")
    for dest, src in ROOT_FILES.items():
        api.upload_file(
            path_or_fileobj=str(root / src),
            path_in_repo=dest,
            repo_id=args.space,
            repo_type="space",
            revision=revision,
            commit_message=f"Deploy: update {dest}",
        )

    if revision:
        print(
            f"\nUpload complete to branch '{revision}'. HF Spaces build & serve only "
            "from `main`, so this branch is stored but NOT auto-built.\n"
            f"  Branch tree: https://huggingface.co/spaces/{args.space}/tree/{revision}\n"
            "  To make it live, re-run this script WITHOUT --branch (deploys to main),\n"
            "  or open a PR on the Space from this branch."
        )
    else:
        print(
            "\nPush complete. The Space will rebuild "
            "(BUILDING -> APP_STARTING -> RUNNING; no frontend build, so this is fast).\n"
            f"  Space: https://huggingface.co/spaces/{args.space}\n"
            f"  Logs:  https://huggingface.co/spaces/{args.space}/logs"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
