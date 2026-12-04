# HuggingFace Space deploy manifest — `helwyr55/py-tidymodels-dashboard`

These files mirror the deployment manifest for the **private HuggingFace Docker Space**
that hosts the React dashboard. They are versioned here for reproducibility and review —
the Space is the live runtime, but if it were lost it can be rebuilt from these files.

| File | Role |
|---|---|
| `Dockerfile` | Single-stage Python image: copies every `py_*` library package + `react-dashboard/backend` + `docs/reviews/feature-selection-catalogue.md` (into `/app/docs/reviews/`) + the **prebuilt** frontend `dist/` (into `./static/`), then runs `serve.py`. It does **not** run `npm run build` — see "Build the frontend first" below. |
| `serve.py` | Uvicorn entrypoint the Space runs (`uvicorn serve:app`). |
| `SPACE_README.md` | The Space's own `README.md` (HuggingFace front-matter: `sdk: docker`, `app_port: 7860`, framing config). |

## Redeploying

`deploy_to_hf.py` is the **only** deploy path. There is no CI deploy: a
`sync-huggingface.yml` workflow used to force-push this monorepo to the Space, but it
never once succeeded (67/67 runs failed from 2026-05-04 to 2026-07-29 — no `HF_TOKEN`
secret was ever set), and the git-push approach is wrong for this Space anyway: it is a
curated Docker Space, not a mirror of this private tree. It was deleted on 2026-08-01.

Authenticate as the Space owner first — `huggingface-cli login` (write token) or
`export HF_TOKEN=hf_...`. Never embed the token in a URL.

```bash
# 1. Build the frontend first — the Space serves a PREBUILT dist/, not source.
cd react-dashboard/frontend && npm run build && cd -

# 2. Preview what would be uploaded (no auth needed, no upload)
python react-dashboard/deploy/deploy_to_hf.py --dry-run

# 3. Deploy. --prune mirrors: deletes remote files under the deploy trees that no
#    longer exist locally. Without it the Space only ever grows, and stale files
#    from deleted source dirs can break the build.
python react-dashboard/deploy/deploy_to_hf.py --prune
```

The script aborts if `react-dashboard/frontend/dist/index.html` is missing. The build runs
`tsc -b && vite build`, which is stricter than `tsc --noEmit` — keep `npm run build` green.

Uploading triggers a rebuild; the Space passes through `BUILDING → APP_STARTING → RUNNING`
(or `BUILD_ERROR`/`RUNTIME_ERROR`), typically ~1-2 min since no frontend build happens
on HF. Check with `HfApi().space_info(SPACE).runtime.stage`, or the
[logs](https://huggingface.co/spaces/helwyr55/py-tidymodels-dashboard/logs).

Use `--branch <name>` for a staging upload — but note HF Spaces build and serve only from
`main`, so a non-main branch is stored without being built.

## Drift guard

The `Dockerfile` copies each `py_*` package with an **explicit** `COPY` line. Adding a new
top-level `py_*` package (e.g. the Layer-0 `py_core` extraction) without a matching `COPY`
line causes a `ModuleNotFoundError` at Space startup — a runtime crash, not a build error.

`tests/test_architecture/test_deploy_manifest.py` enforces that **every `py_*` package in
the repo has a `COPY` line here**, so the drift is caught at test time. If you add a package,
add `COPY <pkg>/ ./<pkg>/` to `Dockerfile` (and re-upload it to the Space).
