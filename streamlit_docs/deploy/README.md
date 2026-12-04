# HuggingFace Space deploy manifest — `helwyr55/py-tidymodels-textbook`

These files mirror the deployment manifest for the **private HuggingFace Docker Space**
that hosts the Streamlit textbook app. They are versioned here for reproducibility and
review — the Space is the live runtime, but if it were lost it can be rebuilt from these
files.

| File | Role |
|---|---|
| `Dockerfile` | Single-stage image: `pip install -r requirements.txt`, copy the app, run `streamlit run app.py`. No build step. |
| `SPACE_README.md` | The Space's own `README.md` (HuggingFace front-matter: `sdk: docker`, `app_port: 7860`, framing config). |

There was previously a `.github/workflows/sync-huggingface.yml` job that force-pushed
this whole GitHub repo to this Space via `git push`. It never worked (no `HF_TOKEN`
secret was ever configured — 67/67 runs failed from 2026-05-04 to 2026-07-29) and it was
the wrong approach besides: the Space needs only a curated slice of content the Streamlit
app actually reads (see below), not the whole private monorepo. It was deleted on
2026-08-01 along with the dashboard's equivalent job. `deploy_to_hf.py` is the only
deploy path now.

## What actually gets shipped

`streamlit_docs/app.py` resolves its content from two directories, both relative to its
own location (see `app.py`'s `_tb_candidates`/`_docs_candidates`):

- `TEXTBOOK_DIR` → `textbook/textbook/` (chapters, quickstart guides, images, notebooks —
  **not** the outer `textbook/mkdocs.yml` / `textbook/_site` / `textbook/README.md`,
  which belong to a separate mkdocs build the Streamlit app never touches)
- `DOCS_DIR` → `docs/` (Sphinx **source** — `.rst`/`.md` files the app lightly converts
  to Markdown at render time — **not** `docs/_build/` or `docs/_static/`, the built HTML
  and theme assets, which the app never reads and which add ~159 MB for nothing)

Note: the repo also has a top-level `quickstart/` directory. It looks like a duplicate of
`textbook/textbook/quickstart/` but is a **stale, independently-drifted copy** (last
touched 2026-06-26 vs. 2026-07-25 for the one the app actually reads) — it is not part of
this deploy and should not be treated as a source of truth for the textbook app.

## Redeploying

Authenticate as the Space owner first — `huggingface-cli login` (write token) or
`export HF_TOKEN=hf_...`. Never embed the token in a URL.

```bash
# Preview what would be uploaded (no auth needed, no upload)
python streamlit_docs/deploy/deploy_to_hf.py --dry-run

# Deploy. --prune mirrors: deletes remote files under the managed trees (textbook/textbook/,
# docs/) that no longer exist locally, PLUS a fixed list of known-orphaned top-level Space
# content (.github/, CHANGELOG.md, LICENSE, scripts/, ddods_styling_guide/, textbook-site/)
# left over from an earlier, uncurated full-repo push. Without --prune the Space only ever
# grows.
python streamlit_docs/deploy/deploy_to_hf.py --prune
```

Uploading triggers a rebuild; the Space passes through `BUILDING → APP_STARTING → RUNNING`
(or `BUILD_ERROR`/`RUNTIME_ERROR`). Check with `HfApi().space_info(SPACE).runtime.stage`,
or the [logs](https://huggingface.co/spaces/helwyr55/py-tidymodels-textbook/logs).

Use `--branch <name>` for a staging upload — but note HF Spaces build and serve only from
`main`, so a non-main branch is stored without being built.
