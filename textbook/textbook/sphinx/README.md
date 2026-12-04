# Sphinx docs (MkDocs mirror)

These pages are generated from the Sphinx sources in `docs/` so the Vercel
MkDocs site can show the same API / User Guide / Models / Examples /
Development sections as the HuggingFace Streamlit app.

Regenerate after Sphinx source edits:

```bash
python textbook/scripts/sync_sphinx_to_mkdocs.py
```

Do not edit these files by hand. Autodoc members are stubs — the live
signatures still come from Sphinx (`docs/` + `sphinx-build`) or the
library source. Missing `_static` figures (never committed to `docs/`)
are shown as a short note instead of a broken image.
