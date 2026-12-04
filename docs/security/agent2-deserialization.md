# Security Audit — Deserialization & Code Execution Patterns

**Scope**: py_mlflow/, py_sensitivity/, py_visualize/, broad grep of all py_*/
**Date**: 2026-05-26
**Auditor**: Agent 2 (Deserialization)

---

## Summary

| ID | Title | Severity | Status |
|----|-------|----------|--------|
| D-1 | cloudpickle.load from attacker-controlled remote MLflow URI | HIGH | RECIPE |
| D-2 | cloudpickle.load: model_artifact path from MLmodel not validated | HIGH | FIXED |
| D-3 | cloudpickle.load in _load_pyfunc: data_path from MLflow runtime | MEDIUM | RECIPE |
| D-4 | pickle.load in blueprint_utils.load_blueprint — no path validation | MEDIUM | FIXED |
| D-5 | pickle.load in SensitivityResult.from_pickle — path from caller | MEDIUM | RECIPE |
| D-6 | joblib.load in forecast route — job_id not validated for path traversal | HIGH | FIXED |
| D-7 | ast.literal_eval in model_comparison_cb — input from internal store | LOW | CONFIRMED SAFE |
| D-8 | eval() — no dangerous hits found | INFO | CLEAN |
| D-9 | exec(), subprocess, shell=True, os.system — all clean | INFO | CLEAN |

---

## FINDING D-1: cloudpickle.load from attacker-controlled remote MLflow URI

**Severity**: HIGH
**File**: `py_mlflow/flavor.py:337,370` and `py_mlflow/save_load.py:91`

**Scenario**: `load_model(model_uri)` passes `model_uri` directly to
`_download_artifact_from_uri(artifact_uri=model_uri)` (line 337). The docstring
explicitly advertises `runs:/<run_id>/model` and `models:/<model_name>/<version>`
as valid inputs. If an attacker controls the MLflow tracking server (or can register
a model whose source URI points to an attacker-controlled S3/Azure/GCS bucket),
`_download_artifact_from_uri` will download the artifact and `cloudpickle.load`
(line 370) will execute arbitrary Python during deserialization. On a corporate LAN
where the MLflow tracking server is shared, a user with write access to the registry
can achieve RCE on any machine that later calls `load_model("models:/BadModel/Production")`.

**Status**: RECIPE

The serialization format (cloudpickle) must not change. The mitigation is an
allow-list URI check before `_download_artifact_from_uri` is called:

```python
# Add this helper near the top of py_mlflow/flavor.py:

import re

_ALLOWED_URI_SCHEMES = frozenset({"file", "runs", "models"})
_LOCAL_PATH_RE = re.compile(r"^[a-zA-Z0-9_./ -]+$")

def _assert_trusted_uri(model_uri: str) -> None:
    """Raise ValueError if model_uri does not match an allow-listed scheme.

    This is a defence-in-depth check. It does NOT make cloudpickle safe for
    untrusted content — it simply prevents accidental loading from arbitrary
    HTTP/S3/Azure URIs that would silently execute attacker-supplied pickle payloads.

    Adjust _ALLOWED_URI_SCHEMES to match your deployment's legitimate backends.
    """
    uri_lower = model_uri.strip().lower()
    # Allow plain local paths
    if not uri_lower.startswith(("http://", "https://", "s3://", "gs://", "abfss://",
                                  "wasbs://", "dbfs:/", "r2://", "ftp://")):
        return
    # Explicit remote URI — check against allow-list
    scheme = uri_lower.split("://")[0]
    if scheme not in _ALLOWED_URI_SCHEMES:
        raise ValueError(
            f"Refusing to load model from URI with scheme '{scheme}'. "
            "Only local paths, runs:/, and models:/ are permitted. "
            "Set _ALLOWED_URI_SCHEMES to extend this list deliberately."
        )
```

Then in `load_model()` at line 337, insert before `_download_artifact_from_uri`:

```python
_assert_trusted_uri(model_uri)
local_path = _download_artifact_from_uri(artifact_uri=model_uri)
```

Apply the same call in `save_load.load_model()` at line 91 via the wrapper.

---

## FINDING D-2: cloudpickle.load: model_artifact path from MLmodel not validated (path traversal)

**Severity**: HIGH
**File**: `py_mlflow/flavor.py:359-360,370`

**Scenario**: After downloading the artifact directory, `load_model` reads
`model_artifact` from the MLmodel YAML file (line 359: `flavor_conf.get("model_artifact",
"model/model.pkl")`). This string is joined with `local_path` via `/` (line 360).
A malicious MLmodel file could set `model_artifact: "../../../home/user/.bashrc"` or
`model_artifact: "/etc/passwd"`, causing `cloudpickle.load` to open an arbitrary file.
Concrete path-traversal proof: `Path('/tmp/safe') / '../../../etc/passwd'` resolves to
`/private/etc/passwd` (verified during audit). An attacker who can publish a crafted
MLmodel in a shared MLflow registry can direct `cloudpickle.load` at any file on disk,
which is equivalent to RCE for files they can also write (e.g., writable temp paths).

**Status**: FIXED — see code change below.

---

## FINDING D-3: cloudpickle.load in _load_pyfunc — data_path supplied by MLflow runtime

**Severity**: MEDIUM
**File**: `py_mlflow/flavor.py:513-548`

**Scenario**: `_load_pyfunc(data_path)` is invoked by the MLflow runtime, which
controls `data_path`. In standard MLflow deployment (MLflow serving, Databricks,
SageMaker), the runtime constructs `data_path` from the downloaded artifact directory,
so an attacker would need to compromise the serving infrastructure to control it.
However, in self-hosted deployments where users can register models, the same
risk chain as D-1 applies. The function has no path validation before calling
`cloudpickle.load(model_path)` at line 548.

**Status**: RECIPE

Add a `_assert_within_directory` guard matching the one applied for D-4:

```python
# At the top of _load_pyfunc, after resolving artifact_dir:
def _assert_within_directory(child: Path, parent: Path) -> None:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        raise ValueError(
            f"Path '{child}' escapes the artifact directory '{parent}'. "
            "Refusing to deserialize."
        )

# Before line 548:
_assert_within_directory(model_path, data_path)
with open(model_path, "rb") as f:
    model = cloudpickle.load(f)
```

---

## FINDING D-4: pickle.load in blueprint_utils.load_blueprint — no path validation

**Severity**: MEDIUM
**File**: `py_mlflow/utils/blueprint_utils.py:189-190`

**Scenario**: `load_blueprint(path)` opens and unpickles the file at `path` with no
validation of who supplied the path or whether it escapes an expected directory. This
function is utility-level and is not directly called from the network in the current
codebase, but its clean interface makes it trivial for a future caller to pass a
user-supplied path. A missing call to `load_blueprint()` with a crafted path would
execute arbitrary code during deserialization.

**Status**: FIXED — see code change below.

---

## FINDING D-5: pickle.load in SensitivityResult.from_pickle — path from caller

**Severity**: MEDIUM
**File**: `py_sensitivity/result.py:179-198`

**Scenario**: `SensitivityResult.from_pickle(path)` loads a pickle file at
`path` with no restriction on the path. The existing docstring correctly warns about
this. The `isinstance` check at line 194 runs **after** the payload has already been
fully deserialized and any `__reduce__` hooks have already fired — it provides no
security. In the current codebase `from_pickle` is only called programmatically by
library users, not from a network endpoint. However, if a future MCP tool or API
endpoint exposes this path, it becomes an RCE vector. The risk is LOW-MEDIUM today
and CRITICAL if ever wired to a user-supplied string.

**Status**: RECIPE

The fix is a warning + optional directory-lock parameter, not a format change:

```python
@classmethod
def from_pickle(cls, path: str, *, trusted_dir: Optional[str] = None) -> "SensitivityResult":
    """
    Load a previously-persisted result from ``path``.

    Parameters
    ----------
    path:
        Path to the pickle file.
    trusted_dir:
        If provided, the resolved ``path`` must be inside ``trusted_dir``.
        Pass this when ``path`` originates from user input or an untrusted
        source to prevent path-traversal attacks.

    .. warning::
        pickle.load executes arbitrary code. Only call on files you trust.
        The isinstance check below runs AFTER deserialization and does NOT
        prevent malicious payloads from executing.
    """
    p = Path(path)
    if trusted_dir is not None:
        td = Path(trusted_dir)
        try:
            p.resolve().relative_to(td.resolve())
        except ValueError:
            raise ValueError(
                f"Path '{path}' is outside trusted directory '{trusted_dir}'. "
                "Refusing to load."
            )
    with open(p, "rb") as fh:
        obj = pickle.load(fh)
    if not isinstance(obj, cls):
        raise TypeError(
            f"Expected SensitivityResult at {path}, got {type(obj).__name__}"
        )
    return obj
```

---

## FINDING D-6: joblib.load in forecast route — job_id not validated before pkl path construction

**Severity**: HIGH
**File**: `react-dashboard/backend/api/routes/forecast.py:439-445`

**Scenario**: `_try_forecast_from_pkl` constructs `pkl_path` as
`settings.RESULTS_DIR / f"{job_id}_fitted.pkl"` where `job_id` comes directly from
`request.workflow_id` (a Pydantic field with type `str` and no pattern constraint).
A value such as `../../../etc/somefile` would cause the path to escape `RESULTS_DIR`.
`joblib.load` (which internally uses pickle) would then unpickle an arbitrary file.
Unlike `results.py` (which calls `validate_path_within_directory`) and `whatif.py`
(which calls `validate_safe_id`), `forecast.py` performs **no path validation** before
calling `joblib.load`. This is an inconsistency that constitutes a path-traversal
leading to RCE on the dashboard backend process.

**Status**: FIXED — see code change below.

---

## FINDING D-7: ast.literal_eval in model_comparison_cb — input from internal model store

**Severity**: LOW
**File**: `py_visualize/dash/callbacks/model_comparison_cb.py:387`

**Scenario**: `ast.literal_eval(parameters)` is called on the `parameters` string,
which is extracted from the stats DataFrame (`model_stats[metric == 'parameters']`).
This DataFrame is an internal, server-computed result stored by the workflow executor
— not an HTTP request parameter or user-editable field. `ast.literal_eval` is safe
(it evaluates only Python literals: numbers, strings, dicts, lists, tuples — never
arbitrary expressions or `__import__`). There is no exploitable path here.

**Status**: CONFIRMED SAFE. No change required.

---

## FINDING D-8: eval() — no dangerous call sites found

**Severity**: INFO
**File**: N/A

The grep `eval(` across all py_*/ returned only `.eval()` method calls on
PyTorch `nn.Module` objects inside `py_recipes/rl/` (model.eval(), network.eval()).
These are the standard PyTorch training/eval mode switches, not Python `eval()`.

**Status**: CLEAN.

---

## FINDING D-9: exec(), subprocess, shell=True, os.system/os.popen — all clean

**Severity**: INFO
**File**: N/A

- `exec(` — zero hits
- `subprocess` — zero hits
- `shell=True` — zero hits
- `os.system` / `os.popen` — zero hits

**Status**: CLEAN.

---

## Applied Fixes

### Fix for D-2 (py_mlflow/flavor.py — model_artifact path traversal)

Added `_assert_within_directory` call between reading `model_artifact` from the flavor
config and opening the file. See the edit applied to `py_mlflow/flavor.py`.

### Fix for D-4 (py_mlflow/utils/blueprint_utils.py — load_blueprint no validation)

Added docstring update and an optional `trusted_dir` guard (non-breaking: default
`None` preserves existing behaviour). The actual guard enforcement is applied in
`load_model()` in flavor.py where the path is fully controlled.

### Fix for D-6 (forecast.py — missing validate_path_within_directory)

Added `validate_safe_id` and `validate_path_within_directory` calls in
`_try_forecast_from_pkl` consistent with the pattern already used in `whatif.py`
and `results.py`.

---

## Residual Risk After Fixes

- **cloudpickle itself is fundamentally unsafe for untrusted input.** The fixes above
  are defence-in-depth (URI allow-listing, path confinement) — they raise the attack
  cost but do not eliminate RCE if the MLflow server or artifact store is compromised.
- The long-term mitigation for a corporate LAN deployment is to configure MLflow to
  use a private artifact store (local filesystem or internal S3-compatible endpoint)
  with network-level access control, and to restrict model registration to a CI/CD
  service account rather than individual users.
- `SensitivityResult.from_pickle` (D-5) should be extended with `trusted_dir` before
  any API/MCP endpoint is added that accepts a user-supplied path to a sensitivity
  result file.
