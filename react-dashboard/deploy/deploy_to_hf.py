#!/usr/bin/env python3
"""Deploy the py-tidymodels dashboard to its HuggingFace Docker Space.

This is the CORRECT deploy path (see ``react-dashboard/deploy/README.md``). The
Space ``helwyr55/py-tidymodels-dashboard`` is a curated Docker Space, NOT a git
mirror of this monorepo — so ``git push hf-dashboard main:main`` is wrong (it
rejects on divergent history and would publish the whole private tree). Instead
we upload only the curated subset via ``huggingface_hub``:

    - py_*/                         (the library packages — built/installed in-image)
    - react-dashboard/backend/      (FastAPI app)
    - react-dashboard/frontend/     (incl. the PREBUILT dist/ — the Space serves it)
    - docs/reviews/feature-selection-catalogue.md (copied to /app/docs/reviews/)
    - Dockerfile, serve.py          (the Space runtime manifest, at Space root)
    - SPACE_README.md -> README.md  (HF front-matter: sdk: docker, app_port: 7860)

The frontend is built LOCALLY (`cd react-dashboard/frontend && npm run build`) and
shipped as `dist/`; the Dockerfile does NOT run `npm run build`, because HF's free
`cpu-basic` build container OOM-kills (exit 137) when bundling this plotly+three.js
app. Run the frontend build before deploying — this script aborts if dist/ is missing.

node_modules / dist / __pycache__ / *.pyc / .DS_Store / *.egg-info are excluded.

Auth: you must be logged in as the Space owner. Either run
``huggingface-cli login`` once, or set ``HF_TOKEN`` in the environment. The token
is NOT embedded in any URL.

Usage
-----
    python react-dashboard/deploy/deploy_to_hf.py --dry-run   # preview, no upload
    python react-dashboard/deploy/deploy_to_hf.py             # deploy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SPACE_ID = "helwyr55/py-tidymodels-dashboard"

ALLOW_PATTERNS = [
    "py_*/**",
    "react-dashboard/backend/**",
    "react-dashboard/frontend/**",
    # The catalogue route reads this at request time. The image has no repo
    # root, so the file has to be in the Space build context for the Dockerfile
    # COPY into /app/docs/reviews/.
    "docs/reviews/feature-selection-catalogue.md",
]
IGNORE_PATTERNS = [
    "**/node_modules/**",
    # NOTE: we intentionally do NOT ignore **/dist/** — the prebuilt frontend
    # bundle (react-dashboard/frontend/dist/) is the deploy artifact the Space
    # serves (the Dockerfile no longer runs `npm run build`; see its header).
    "**/.vite/**",  # Vite's local dep-prebundle cache — large, not needed on the Space
    "**/__pycache__/**",
    "*.pyc",
    "**/.DS_Store",
    "**/*.egg-info/**",
    "**/.env",
    "**/.env.*",
    # Runtime artifacts — prior-run results and user-uploaded datasets. These get
    # swept in by react-dashboard/backend/** (they live under backend/results and
    # backend/uploads) and bloat the Space to ~800MB+ of stale data. The image
    # recreates empty /app/results and /app/uploads at build time, so excluding
    # them is both leaner and avoids publishing prior run data to the Space.
    "react-dashboard/backend/results/**",
    "react-dashboard/backend/uploads/**",
]

# Files uploaded individually to the Space root (path_in_repo -> source path
# relative to react-dashboard/deploy/).
ROOT_FILES = {
    "Dockerfile": "Dockerfile",
    ".dockerignore": ".dockerignore",
    "serve.py": "serve.py",
    "README.md": "SPACE_README.md",
}


def _repo_root() -> Path:
    # this file lives at <root>/react-dashboard/deploy/deploy_to_hf.py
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
            "Mirror mode: delete remote files under the deploy trees (py_*/, "
            "react-dashboard/backend|frontend/) that are absent from this local "
            "source. Removes stale files left by prior deploys — e.g. deleted "
            "source dirs (src/three) and prior-run results/uploads. Without this, "
            "the Space only ever grows and can break when source files are removed "
            "but their now-missing imports/deps remain on the Space."
        ),
    )
    args = parser.parse_args()
    revision = args.branch or None
    # Mirror only within the curated deploy trees so prune never reaches anything
    # outside what this script manages.
    delete_patterns = list(ALLOW_PATTERNS) if args.prune else None

    root = _repo_root()
    deploy_dir = root / "react-dashboard" / "deploy"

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

    # --- Sanity: the manifest files exist ---
    missing = [src for src in ROOT_FILES.values() if not (deploy_dir / src).is_file()]
    if missing:
        print(
            f"ERROR: missing deploy manifest file(s) in {deploy_dir}: {missing}",
            file=sys.stderr,
        )
        return 4

    # --- Sanity: the prebuilt frontend exists (the Space serves dist/, not source) ---
    dist_index = root / "react-dashboard" / "frontend" / "dist" / "index.html"
    if not dist_index.is_file():
        print(
            "ERROR: prebuilt frontend not found at "
            "react-dashboard/frontend/dist/index.html.\n"
            "  Build it first:  cd react-dashboard/frontend && npm run build\n"
            "  (The Space serves the prebuilt dist; it does not run npm build.)",
            file=sys.stderr,
        )
        return 5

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
    print("Root files:")
    for dest, src in ROOT_FILES.items():
        print(f"    react-dashboard/deploy/{src}  ->  {dest}")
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

    print("\nUploading library + dashboard source ...")
    api.upload_folder(
        repo_id=args.space,
        repo_type="space",
        folder_path=str(root),
        allow_patterns=ALLOW_PATTERNS,
        ignore_patterns=IGNORE_PATTERNS,
        delete_patterns=delete_patterns,
        revision=revision,
        commit_message="Deploy: sync library packages + dashboard source",
    )

    print("Uploading Space runtime manifest (Dockerfile / serve.py / README) ...")
    for dest, src in ROOT_FILES.items():
        api.upload_file(
            path_or_fileobj=str(deploy_dir / src),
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
            "(BUILDING -> APP_STARTING -> RUNNING; ~1-3 min for the frontend build).\n"
            f"  Space: https://huggingface.co/spaces/{args.space}\n"
            f"  Logs:  https://huggingface.co/spaces/{args.space}/logs"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
