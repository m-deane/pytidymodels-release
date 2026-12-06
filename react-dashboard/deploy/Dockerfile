# py-tidymodels dashboard — HuggingFace Docker Space image.
#
# IMPORTANT: the frontend is built LOCALLY and shipped as a prebuilt `dist/`.
# We do NOT run `npm run build` here. HF's free `cpu-basic` *build* container has
# a hard RAM cap, and bundling this app (plotly.js ~10MB + three.js + ~4800
# modules) is SIGKILLed (exit 137, OOMKilled) regardless of NODE_OPTIONS heap —
# raising the heap can't lower RSS, and disabling minify only made the chunk
# bigger. So `deploy_to_hf.py` uploads `react-dashboard/frontend/dist/` (built on
# the dev machine, where RAM is ample) and this image just serves it. Result: no
# node toolchain on HF, fast rebuilds, no OOM.
# python:3.11-slim: smooth (adam_reg) requires Python >= 3.11.
# The image installs NumPy 2, matching the Python 3.10+ test gate.
# nlopt stays <2.8 so the image matches the [adam] extra: 2.7.x installs
# on NumPy 2, and a NumPy 1.x environment can still resolve that extra.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (skip heavy optional ones)
# feature_engine, pyHSICLasso, asgl, ruptures, kneed and sage-importance are
# optional packages of Feature Selection steps (step_select_psi,
# step_select_smart_corr, step_select_hsic_lasso, step_select_sgl, step_safe,
# step_safe_v2, step_select_sage). Each installs beside the pins below without
# changing them. Left out on purpose: powershap (needs shap<0.46) and probatus
# (needs shap>=0.50), which both conflict with the shap pin; knockpy, which
# has no wheel and needs a C compiler this image does not carry; and the
# deep-learning package step_select_genetic_rl needs, too large for the image.
# pymc, pytensor, arviz and pymc-bart are the [bayes] extra with pyproject's
# caps (tests/test_architecture/test_deploy_bayes_deps.py keeps them equal);
# without them every PyMC model fails on the Space. The image has no C++
# compiler, so py_bayes.utils.backend compiles PyTensor graphs with numba,
# listed explicitly rather than left to arrive through shap. Checked on
# Python 3.11 with this whole list: resolves to pymc 5.25.1, pytensor 2.31.7,
# numba 0.68.1 with no other pin moved, about 46 MB more site-packages, and a
# linear_reg(engine="pymc") fit and predict runs with PYTENSOR_FLAGS='cxx='.
RUN pip install --no-cache-dir \
    "fastapi>=0.104.0" \
    "uvicorn[standard]>=0.24.0" \
    "python-multipart>=0.0.6" \
    "pydantic>=2.5.0" \
    "pydantic-settings>=2.0.0" \
    "pandas>=2.0.0" \
    "numpy>=2" \
    "smooth>=1.0.8,<1.1" \
    "nlopt<2.8" \
    "aiofiles>=23.2.0" \
    "websockets>=12.0" \
    "scikit-learn>=1.5.0" \
    "scipy>=1.8.0" \
    "statsmodels>=0.14.0" \
    "joblib>=1.3.0" \
    "shap==0.48.0" \
    "pyarrow>=16.1.0,<26" \
    "orjson>=3.9,<4" \
    "slowapi>=0.1.9" \
    "formulaic>=1.0.0" \
    "plotly>=5.0.0" \
    "xgboost>=2.0.0" \
    "lightgbm>=4.0.0" \
    "feature_engine>=1.9.4,<2" \
    "pyHSICLasso>=1.4.2,<2" \
    "asgl>=2.2.0,<3" \
    "ruptures>=1.1.10,<2" \
    "kneed>=0.9.0,<1" \
    "sage-importance>=0.0.6,<0.1" \
    "matplotlib>=3.5.0" \
    "mapie>=0.9.0" \
    "anthropic>=0.40.0" \
    "openai>=1.0.0" \
    "pymc>=5.10.0,<5.26" \
    "pytensor>=2.30.2,<2.32" \
    "arviz>=0.16.0,<1.0" \
    "pymc-bart>=0.9.0,<0.12" \
    "numba>=0.60"

# Copy py-tidymodels source packages directly (avoids pip install from git)
WORKDIR /app
COPY py_core/ ./py_core/
COPY py_hardhat/ ./py_hardhat/
COPY py_parsnip/ ./py_parsnip/
COPY py_recipes/ ./py_recipes/
COPY py_rsample/ ./py_rsample/
COPY py_workflows/ ./py_workflows/
COPY py_workflowsets/ ./py_workflowsets/
COPY py_yardstick/ ./py_yardstick/
COPY py_tune/ ./py_tune/
COPY py_visualize/ ./py_visualize/
COPY py_interpret/ ./py_interpret/
COPY py_story/ ./py_story/
COPY py_mlflow/ ./py_mlflow/
COPY py_backtest/ ./py_backtest/
COPY py_stacks/ ./py_stacks/
COPY py_reconcile/ ./py_reconcile/
COPY py_bayes/ ./py_bayes/
COPY py_causal/ ./py_causal/
COPY py_mcp/ ./py_mcp/
COPY py_sensitivity/ ./py_sensitivity/
COPY py_optimize/ ./py_optimize/
COPY py_signals/ ./py_signals/

# Add /app to PYTHONPATH so py_* packages are importable
ENV PYTHONPATH="/app:${PYTHONPATH}"

# Copy backend
COPY react-dashboard/backend/ ./backend_src/

# Move backend files to /app level for imports
RUN cp -r backend_src/* . && rm -rf backend_src

# Feature-selection catalogue. The backend is flat under /app, so the resolver
# looks beside that root (/app/docs/reviews/...) rather than three parents up.
COPY docs/reviews/feature-selection-catalogue.md ./docs/reviews/feature-selection-catalogue.md

# Prebuilt frontend (built locally; see header) -> served as static assets.
COPY react-dashboard/frontend/dist/ ./static/

RUN mkdir -p /app/results /app/uploads

# HuggingFace Spaces embeds the running app inside an iframe on
# https://huggingface.co/spaces/<user>/<space>. Opt into framing so the
# SecurityHeadersMiddleware drops X-Frame-Options: DENY and relaxes the
# CSP frame-ancestors directive to allow huggingface.co.
ENV ALLOW_FRAME_EMBED=1
# Public bind. The backend refuses to start on a non-loopback bind without
# API_KEY unless ALLOW_UNAUTHENTICATED=1 is set. This Space is a deliberate
# public demo with no key, so it opts in explicitly. A private deployment
# should set the API_KEY secret instead and drop ALLOW_UNAUTHENTICATED.
ENV API_HOST=0.0.0.0
ENV ALLOW_UNAUTHENTICATED=1
# Stop a runaway Feature Selection run on the shared public Space after an
# hour (config.py's default, used locally, is 0 = no limit).
ENV FEATURE_SELECTION_MAX_RUN_SECONDS=3600

COPY serve.py ./
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "7860"]
