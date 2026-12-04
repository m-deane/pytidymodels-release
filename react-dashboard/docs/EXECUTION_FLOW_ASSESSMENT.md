# React Dashboard Execution Flow Assessment

**Date:** 2025-12-31
**Status:** CRITICAL - NO ACTUAL py-tidymodels EXECUTION

## Executive Summary

The React dashboard is **NOT** executing workflows against the py-tidymodels backend. Both frontend and backend are generating synthetic/mock data with no actual model training or predictions.

### Key Finding
- **Frontend:** Generates synthetic results client-side
- **Backend:** Simulates execution with asyncio.sleep()
- **Integration:** Zero py-tidymodels package usage
- **Data Flow:** Entirely mocked from upload to results

---

## 1. Frontend Execution Service Analysis

### File: `src/services/workflowExecutionService.ts`

**Lines 1-4 (Critical Evidence):**
```typescript
/**
 * Workflow Execution Service
 * Generates realistic model results from workflow configuration
 * In production, this would call the py-tidymodels backend
 */
```

**Verdict:** 100% Client-Side Mock Data Generation

#### What It Actually Does:
1. **No API Calls:** Zero fetch/axios calls to backend
2. **Synthetic Data:** Generates fake results using:
   - `normalRandom()` for fitted values
   - `MODEL_CHARACTERISTICS` lookup table for model "accuracy"
   - Hardcoded coefficients with fake p-values/VIF
   - Synthetic time series with trend + seasonality

3. **Simulation Logic (Lines 322-442):**
   ```typescript
   export async function executeWorkflow(
     config: GenerationConfig,
     onProgress?: (progress: number, step: string) => void
   ): Promise<WorkflowResult>
   ```
   - Loops through recipes × models × groups
   - Calls `setTimeout(resolve, 100)` to simulate delay
   - Generates outputs/coefficients/stats from formulas
   - Returns mock `WorkflowResult` object

#### Model Characteristics (Lines 37-48):
Hardcoded "performance" profiles:
- `linear_reg`: 82% accuracy
- `boost_tree`: 91% accuracy
- `rand_forest`: 88% accuracy
- All values are **synthetic**, not real model training results

---

## 2. Backend API Routes Analysis

### File: `backend/api/routes/workflow.py`

**Lines 295-370: `_execute_workflow()` Function**

**Critical Line 322:**
```python
# Simulate work (replace with actual py-tidymodels execution)
await asyncio.sleep(0.5)
```

**Verdict:** Backend Only Simulates Execution

#### What Backend Actually Does:
1. **No py-tidymodels Imports:** Zero imports from py_workflows, py_parsnip, py_tune
2. **Fake Progress Updates:** WebSocket messages with simulated fold numbers
3. **No Data Processing:** Never loads uploaded CSV data
4. **Mock Metrics (Line 345):**
   ```python
   "metric": 3.5 + workflow_idx * 0.1,  # Simulated metric
   ```

#### Validation Endpoint (Lines 124-155):
- Validates configuration structure
- Does **NOT** validate against actual py-tidymodels capabilities
- No checks for model/engine compatibility

---

### File: `backend/api/routes/results.py`

**Lines 62-167: `_generate_sample_results()` Function**

**Verdict:** Results Endpoint Returns Pure Synthetic Data

#### What It Does:
- Generates synthetic time series with numpy.random
- Creates fake coefficients, p-values, VIF scores
- Returns hardcoded residual diagnostics
- **Never reads actual model results from disk**

---

### File: `backend/api/routes/data.py`

**Partial Credit:** This route DOES work with real uploaded data:
- Reads CSV/Parquet files correctly
- Uses pandas for column analysis
- Stores files in `./uploads/` directory

**However:** Uploaded data is **never used** by workflow execution

---

## 3. Backend py-tidymodels Integration Status

### File: `backend/requirements.txt`

**Lines 17-19:**
```txt
# py-tidymodels (install from parent directory)
# Uncomment and adjust path as needed:
# -e ../../
```

**Verdict:** py-tidymodels NOT Installed

#### Package Search Results:
```bash
$ grep -r "py_workflows|py_parsnip|extract_outputs" backend/
# No results found
```

**Zero py-tidymodels code in backend:**
- No imports from py_workflows
- No WorkflowSet usage
- No tune_grid/tune_bayes calls
- No extract_outputs() calls
- No model fitting whatsoever

---

## 4. Data Flow Verification

### Current Flow (All Mock):
```
User uploads CSV
    ↓
[Stored in uploads/] ← REAL DATA STOPS HERE
    ↓
User configures workflow
    ↓
Frontend calls executeWorkflow() ← CLIENT-SIDE MOCK
    ↓
Generates synthetic outputs using Math.random()
    ↓
Displays fake results in dashboard
```

### Expected Flow (Not Implemented):
```
User uploads CSV
    ↓
Backend loads data with pandas
    ↓
Backend creates WorkflowSet from config
    ↓
Backend calls fit_resamples() or tune_grid()
    ↓
Backend calls extract_outputs()
    ↓
Backend saves results to disk
    ↓
Frontend fetches real results via API
    ↓
Displays actual model performance
```

---

## 5. Known Issues Summary

| Component | Issue | Severity |
|-----------|-------|----------|
| **Frontend Service** | No API calls, 100% synthetic data | CRITICAL |
| **Backend Execution** | asyncio.sleep() simulation, no model training | CRITICAL |
| **Backend Results** | Hardcoded sample data generation | CRITICAL |
| **Dependencies** | py-tidymodels not installed in backend | CRITICAL |
| **Data Integration** | Uploaded CSV never used by models | CRITICAL |
| **API Contract** | No endpoints for actual execution | HIGH |
| **WebSocket** | Only sends fake progress updates | MEDIUM |

---

## 6. Fix Recommendations

### Phase 1: Backend Core Integration (2-3 days)

#### File: `backend/requirements.txt`
**Action:** Install py-tidymodels
```txt
# Add:
-e ../../
```

#### File: `backend/services/workflow_executor.py` (NEW)
**Action:** Create actual executor service
```python
import pandas as pd
from py_workflows import Workflow
from py_workflowsets import WorkflowSet
from py_parsnip.models import linear_reg, rand_forest, boost_tree
from py_tune import tune_grid, fit_resamples
from py_rsample import time_series_cv, vfold_cv

class WorkflowExecutor:
    def __init__(self, data_path: str, config: dict):
        self.data = pd.read_csv(data_path)
        self.config = config

    def execute(self, on_progress=None):
        # Create WorkflowSet
        wf_set = WorkflowSet.from_cross(
            formulas=[r['formula'] for r in self.config['recipes']],
            models=self._create_models(),
            data=self.data
        )

        # Execute with cross-validation
        if self.config['tuning']['method'] == 'tune_grid':
            results = wf_set.tune_grid(
                cv=self._create_cv_splits(),
                metrics=self.config['metrics']['all'],
                grid_levels=self.config['tuning']['grid_levels']
            )
        else:
            results = wf_set.fit_resamples(
                cv=self._create_cv_splits(),
                metrics=self.config['metrics']['all']
            )

        # Extract outputs
        outputs, coefs, stats = results.extract_outputs()

        return {
            'outputs': outputs.to_dict('records'),
            'coefficients': coefs.to_dict('records'),
            'stats': stats.to_dict('records')
        }

    def _create_models(self):
        models = []
        for m in self.config['models']:
            if m['model_type'] == 'linear_reg':
                models.append(linear_reg(engine=m['engine']))
            elif m['model_type'] == 'rand_forest':
                models.append(rand_forest(engine=m['engine'], **m['params']))
            elif m['model_type'] == 'boost_tree':
                models.append(boost_tree(engine=m['engine'], **m['params']))
            # Add other models...
        return models

    def _create_cv_splits(self):
        cv_config = self.config['cv']
        if cv_config['type'] == 'time_series_cv':
            return time_series_cv(
                self.data,
                initial=cv_config['initial'],
                assess=cv_config['assess'],
                skip=cv_config['skip'],
                slices=cv_config['slices'],
                cumulative=cv_config['cumulative']
            )
        else:
            return vfold_cv(self.data, v=cv_config['v'])
```

#### File: `backend/api/routes/workflow.py`
**Action:** Replace `_execute_workflow()` with actual execution
```python
# Line 295 - Replace entire function:
async def _execute_workflow(job_id: str, workflow: WorkflowConfig):
    """Execute workflow with actual py-tidymodels."""
    job = _jobs[job_id]
    job["status"] = "running"
    job["started_at"] = datetime.utcnow().isoformat()

    try:
        # Get uploaded data
        data_path = settings.UPLOAD_DIR / f"{workflow.data_file_id}.csv"

        # Create executor
        executor = WorkflowExecutor(
            data_path=str(data_path),
            config=workflow.model_dump()
        )

        # Execute with progress callback
        def progress_callback(pct, message):
            job["progress"] = pct
            asyncio.create_task(_notify_subscribers(job_id, {
                "type": "progress",
                "progress": pct,
                "message": message
            }))

        # Run execution in thread pool (CPU-bound)
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            executor.execute,
            progress_callback
        )

        # Save results to disk
        result_path = settings.RESULTS_DIR / f"{job_id}.json"
        with open(result_path, 'w') as f:
            json.dump(results, f)

        job["status"] = "completed"
        job["progress"] = 100
        job["results_path"] = str(result_path)

        await _notify_subscribers(job_id, {"type": "completed"})

    except Exception as e:
        job["status"] = "failed"
        job["error"] = str(e)
        await _notify_subscribers(job_id, {"type": "error", "error": str(e)})
```

#### File: `backend/api/routes/results.py`
**Action:** Load actual results from disk
```python
# Lines 170-200 - Replace _generate_sample_results():
def _load_results(job_id: str) -> Dict[str, Any]:
    """Load actual results from disk."""
    result_path = settings.RESULTS_DIR / f"{job_id}.json"

    if not result_path.exists():
        raise HTTPException(404, f"Results not found: {job_id}")

    with open(result_path) as f:
        return json.load(f)

@router.get("/{job_id}/outputs")
async def get_outputs(job_id: str, ...):
    results = _load_results(job_id)  # Use real results
    outputs = results["outputs"]
    # ... rest of filtering logic
```

---

### Phase 2: Frontend API Integration (1-2 days)

#### File: `src/services/apiClient.ts` (NEW)
**Action:** Create API client
```typescript
const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';

export async function executeWorkflow(config: WorkflowConfig): Promise<string> {
  const response = await fetch(`${API_BASE}/workflow/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(config)
  });

  if (!response.ok) throw new Error('Workflow execution failed');

  const { job_id } = await response.json();
  return job_id;
}

export async function getJobStatus(jobId: string): Promise<JobStatus> {
  const response = await fetch(`${API_BASE}/workflow/status/${jobId}`);
  if (!response.ok) throw new Error('Failed to get job status');
  return response.json();
}

export async function getResults(jobId: string): Promise<WorkflowResult> {
  const [outputs, coefficients, stats] = await Promise.all([
    fetch(`${API_BASE}/results/${jobId}/outputs`).then(r => r.json()),
    fetch(`${API_BASE}/results/${jobId}/coefficients`).then(r => r.json()),
    fetch(`${API_BASE}/results/${jobId}/stats`).then(r => r.json())
  ]);

  return { outputs, coefficients, stats };
}
```

#### File: `src/services/workflowExecutionService.ts`
**Action:** Replace with API calls
```typescript
// DELETE lines 1-442 (entire mock implementation)

// REPLACE with:
import { executeWorkflow as apiExecuteWorkflow, getJobStatus, getResults } from './apiClient';

export async function executeWorkflow(
  config: GenerationConfig,
  onProgress?: (progress: number, step: string) => void
): Promise<WorkflowResult> {
  // Submit job to backend
  const jobId = await apiExecuteWorkflow({
    data_file_id: config.dataConfig.fileId,
    column_roles: { /* map from config */ },
    recipes: config.recipes,
    models: config.models,
    workflow_set: config.workflowSetConfig,
    // ... rest of mapping
  });

  // Poll for progress
  while (true) {
    const status = await getJobStatus(jobId);
    onProgress?.(status.progress, status.current_workflow || '');

    if (status.status === 'completed') break;
    if (status.status === 'failed') throw new Error(status.error);

    await new Promise(resolve => setTimeout(resolve, 1000));
  }

  // Get final results
  return await getResults(jobId);
}
```

---

### Phase 3: WebSocket Integration (1 day)

#### File: `src/services/apiClient.ts`
**Action:** Add WebSocket progress monitoring
```typescript
export function monitorWorkflowProgress(
  jobId: string,
  onProgress: (progress: number, message: string) => void
): () => void {
  const ws = new WebSocket(`ws://localhost:8000/api/workflow/progress/${jobId}`);

  ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.type === 'progress') {
      onProgress(data.progress, data.message);
    }
  };

  return () => ws.close();
}
```

---

## 7. Test Scenario Feasibility

### Scenario 1: Basic Linear Regression
**Current Status:** FAILS - No actual execution
**After Fix:** SHOULD WORK
```
1. Upload CSV → ✅ Works (data.py handles this)
2. Configure linear_reg → ✅ Config stored
3. Call fit_resamples → ❌ NOT IMPLEMENTED
4. Display results → ❌ Shows mock data
```

**Required Changes:**
- Implement WorkflowExecutor service
- Wire up backend execution
- Replace frontend mock service with API calls

---

### Scenario 2: Time Series with Tuning
**Current Status:** FAILS - No actual execution
**After Fix:** SHOULD WORK
```
1. Upload CSV with date column → ✅ Works
2. Add lag features via recipe → ❌ Recipe not processed
3. Configure rand_forest with tuning → ✅ Config stored
4. Run time_series_cv → ❌ NOT IMPLEMENTED
5. Execute tune_grid → ❌ NOT IMPLEMENTED
6. Display tuned results → ❌ Shows mock data
```

**Required Changes:**
- All Phase 1 changes
- Add recipe processing to WorkflowExecutor
- Implement time_series_cv creation
- Wire up tune_grid execution

---

### Scenario 3: Multi-Model Comparison
**Current Status:** FAILS - No actual execution
**After Fix:** SHOULD WORK
```
1. Configure 3+ models → ✅ Config stored
2. Create WorkflowSet (cross mode) → ❌ NOT IMPLEMENTED
3. Execute fit_resamples → ❌ NOT IMPLEMENTED
4. Rank by test RMSE → ❌ Uses mock data
5. Display comparison → ❌ Shows mock rankings
```

**Required Changes:**
- Implement WorkflowSet.from_cross() in executor
- Wire up fit_resamples execution
- Return actual ranked results

---

## 8. Implementation Priority

### High Priority (Week 1):
1. Install py-tidymodels in backend environment
2. Create WorkflowExecutor service
3. Replace workflow.py execution with real py-tidymodels
4. Replace results.py to load actual results

### Medium Priority (Week 2):
5. Create frontend API client
6. Replace workflowExecutionService with API calls
7. Test basic linear regression end-to-end
8. Add WebSocket progress monitoring

### Low Priority (Week 3):
9. Add recipe preprocessing support
10. Add time series CV support
11. Add tuning method support (tune_grid, tune_bayes)
12. Add nested/global modeling support

---

## 9. Testing Strategy

### Unit Tests Needed:
```python
# tests/test_workflow_executor.py
def test_executor_creates_models():
    config = {...}
    executor = WorkflowExecutor(data_path, config)
    models = executor._create_models()
    assert len(models) == 3
    assert isinstance(models[0], LinearReg)

def test_executor_creates_cv_splits():
    executor = WorkflowExecutor(data_path, config)
    cv = executor._create_cv_splits()
    assert cv.slices == 5

def test_executor_executes_workflow():
    executor = WorkflowExecutor(data_path, config)
    results = executor.execute()
    assert 'outputs' in results
    assert len(results['outputs']) > 0
```

### Integration Tests Needed:
```python
# tests/test_api_integration.py
@pytest.mark.asyncio
async def test_end_to_end_workflow():
    # Upload data
    file_id = await upload_csv('test_data.csv')

    # Run workflow
    job_id = await execute_workflow(config)

    # Wait for completion
    status = await get_job_status(job_id)
    assert status['status'] == 'completed'

    # Get results
    results = await get_results(job_id)
    assert len(results['outputs']) > 0
    assert all(isinstance(o['fitted'], float) for o in results['outputs'])
```

---

## 10. Risks and Mitigation

### Risk 1: py-tidymodels Performance in Production
**Issue:** Model training may be too slow for web app
**Mitigation:**
- Add job queue (Celery/Redis)
- Implement result caching
- Add timeout limits
- Stream progress updates via WebSocket

### Risk 2: Data Format Mismatches
**Issue:** Frontend expects different format than extract_outputs() returns
**Mitigation:**
- Create schema adapter layer
- Add comprehensive validation
- Document API contract

### Risk 3: Error Handling
**Issue:** py-tidymodels errors may crash backend
**Mitigation:**
- Wrap all model execution in try/catch
- Return detailed error messages
- Add rollback logic for failed jobs

---

## Conclusion

The React dashboard is currently a **complete simulation** with zero py-tidymodels integration. Fixing this requires:

1. **Backend Rewrite:** Replace all mock execution with actual py-tidymodels calls
2. **Frontend Rewrite:** Replace client-side data generation with API calls
3. **Integration Testing:** Verify end-to-end execution with real data

**Estimated Effort:** 2-3 weeks for full implementation

**Files Requiring Major Changes:**
- `backend/api/routes/workflow.py` (200+ lines)
- `backend/api/routes/results.py` (100+ lines)
- `backend/services/workflow_executor.py` (NEW, 300+ lines)
- `frontend/src/services/workflowExecutionService.ts` (REWRITE, 150+ lines)
- `frontend/src/services/apiClient.ts` (NEW, 100+ lines)

**Current Dashboard Value:** Good UI/UX prototype, zero analytical value until backend integration complete.
