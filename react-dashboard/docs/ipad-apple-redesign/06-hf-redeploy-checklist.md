# Hugging Face Space redeploy checklist

This is a later step. Do not run it while the redesign is still a written package, and do not run it until the implementation pull requests you intend to ship are merged and a person has confirmed the upload.

Space: `helwyr55/py-tidymodels-dashboard`  
Live URL: https://huggingface.co/spaces/helwyr55/py-tidymodels-dashboard  
Logs: https://huggingface.co/spaces/helwyr55/py-tidymodels-dashboard/logs

The only upload tool is `react-dashboard/deploy/deploy_to_hf.py`. The Space serves a prebuilt `react-dashboard/frontend/dist/`. The Dockerfile does not run `npm run build`. A git push, including any old CI workflow, is not a deploy path and must not be used.

These markdown files are not in the script's upload set. The Space changes only when the built frontend (and the rest of the curated trees) is uploaded.

## Before anyone confirms

1. The implementation slices you want on the Space are merged to the branch you will build.
2. `cd react-dashboard/frontend && npm run lint` passed on that commit.
3. You are the Space owner, or you have a write token in the environment as `HF_TOKEN`, or you have already run `huggingface-cli login`. Do not paste the token into a shell history line, a URL, or this repo.
4. No new top-level `py_*` package was added. If one was, stop: `react-dashboard/deploy/Dockerfile` needs a matching `COPY` line and `tests/test_architecture/test_deploy_manifest.py` must pass. This redesign does not add a package, so the Dockerfile stays as it is.

## Steps

Run commands from the repository root unless the step says otherwise.

### 1. Build the frontend

```bash
cd react-dashboard/frontend && npm run build
```

`npm run build` runs `tsc -b && vite build`. The script aborts later if `react-dashboard/frontend/dist/index.html` is missing. This step writes local files. It does not upload.

### 2. Preview the upload

```bash
python react-dashboard/deploy/deploy_to_hf.py --dry-run
```

Dry-run does not authenticate and does not upload. Read the file list. Confirm `dist/index.html` is included and that nothing outside the curated trees is staged. Stop if the preview is wrong.

### 3. Confirm, then upload

**confirm** — a person must agree before the next command. It uploads to the live Space branch `main`. Hugging Face builds and serves only `main`. Do not pass `--branch` for this redesign. A non-main branch is stored and is not what iPad users load.

```bash
python react-dashboard/deploy/deploy_to_hf.py
```

### 4. Prune only with a second confirm

**confirm** — a person must agree separately before prune. `--prune` deletes remote files under the deploy trees that are no longer present locally. Use it when the preview shows stale remote files. Skip it on the first redesign upload if the dry-run does not show removals you intend.

```bash
python react-dashboard/deploy/deploy_to_hf.py --prune
```

Prune still requires the same local `npm run build` first. Do not prune against an empty or half-built `dist/`.

## After upload

The Space moves `BUILDING` → `APP_STARTING` → `RUNNING`, or stops on `BUILD_ERROR` / `RUNTIME_ERROR`. Watch the logs link above. The image does not rebuild the frontend; a runtime error here is the Python image or a missing `dist/`, not Vite.

On a running Space, check iPad 12.9 Safari:

- Portrait and landscape.
- Light (`data-theme="light"`) and dark (attribute removed).
- Drawer follows the finger and settles on release.
- Sidebar shows labels in both orientations until the user collapses it.
- Header is lighter glass than the sidebar, and the page scrolls under it.
- `/dashboard/comparison` and `/dashboard/forecast` do not overflow sideways in portrait.

If the stage is `BUILD_ERROR` or `RUNTIME_ERROR`, do not re-run the upload in a loop. Read the log, fix the repo, rebuild, dry-run, and **confirm** again before another upload.

## Do not

- Do not run `deploy_to_hf.py` from this documentation pass.
- Do not git-push the monorepo to the Space.
- Do not add a GitHub Actions deploy workflow.
- Do not put `HF_TOKEN` in the repository.
