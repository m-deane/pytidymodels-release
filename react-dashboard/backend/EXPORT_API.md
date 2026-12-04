# Export API Documentation

The Export API provides endpoints for exporting data, results, and generating reports in various formats.

## Base URL

All export endpoints are available under `/api/export`.

## Endpoints

### 1. Export CSV

**Endpoint:** `POST /api/export/csv`

Export data or results as CSV format.

**Request Body:**
```json
{
  "data_id": "file-id-or-job-id",
  "format": "csv",
  "options": {
    "index": false,
    "separator": ","
  }
}
```

**Parameters:**
- `data_id` (string, required): File ID (uploaded data) or Job ID (workflow results)
- `format` (string, required): Export format (must be "csv")
- `options` (object, optional):
  - `index` (boolean): Include index column (default: false)
  - `separator` (string): Column separator (default: ",")
  - `table` (string): For job results, specify table: "outputs", "coefficients", "stats", "model_stats"

**Response:** CSV file download

**Example:**
```bash
curl -X POST http://localhost:8000/api/export/csv \
  -H "Content-Type: application/json" \
  -d '{
    "data_id": "abc123",
    "format": "csv",
    "options": {"table": "outputs"}
  }' \
  -o results.csv
```

---

### 2. Export JSON

**Endpoint:** `POST /api/export/json`

Export data or results as JSON format.

**Request Body:**
```json
{
  "data_id": "file-id-or-job-id",
  "format": "json",
  "options": {
    "orient": "records",
    "indent": 2
  }
}
```

**Parameters:**
- `data_id` (string, required): File ID or Job ID
- `format` (string, required): Export format (must be "json")
- `options` (object, optional):
  - `orient` (string): JSON orientation: "records", "split", "index", "columns", "values" (default: "records")
  - `indent` (integer): JSON indentation (default: 2)
  - `table` (string): For job results, specify table name

**Response:** JSON file download

**Example:**
```bash
curl -X POST http://localhost:8000/api/export/json \
  -H "Content-Type: application/json" \
  -d '{
    "data_id": "abc123",
    "format": "json",
    "options": {"orient": "records", "table": "coefficients"}
  }' \
  -o coefficients.json
```

---

### 3. Export Parquet

**Endpoint:** `POST /api/export/parquet`

Export data or results as Parquet format (requires pyarrow).

**Request Body:**
```json
{
  "data_id": "file-id-or-job-id",
  "format": "parquet",
  "options": {
    "compression": "snappy"
  }
}
```

**Parameters:**
- `data_id` (string, required): File ID or Job ID
- `format` (string, required): Export format (must be "parquet")
- `options` (object, optional):
  - `compression` (string): Compression algorithm: "snappy", "gzip", "brotli", "zstd", "none" (default: "snappy")
  - `table` (string): For job results, specify table name

**Response:** Parquet file download

**Example:**
```bash
curl -X POST http://localhost:8000/api/export/parquet \
  -H "Content-Type: application/json" \
  -d '{
    "data_id": "abc123",
    "format": "parquet",
    "options": {"compression": "gzip"}
  }' \
  -o results.parquet
```

**Note:** If pyarrow is not installed, the endpoint returns a 400 error with installation instructions.

---

### 4. Export PDF Report

**Endpoint:** `POST /api/export/pdf`

Generate a PDF report (structured data format).

**Request Body:**
```json
{
  "workflow_id": "job-id",
  "include_sections": ["summary", "features", "metrics", "predictions"],
  "title": "Model Performance Report"
}
```

**Parameters:**
- `workflow_id` (string, required): Job ID of completed workflow
- `include_sections` (array, optional): Sections to include (default: all)
  - `"summary"`: Model summary statistics
  - `"features"`: Feature importance
  - `"metrics"`: Performance metrics
  - `"predictions"`: Predictions summary
- `title` (string, optional): Report title (default: "Model Report")

**Response:**
```json
{
  "filename": "report_abc123.pdf.json",
  "content_type": "application/json",
  "size": 12345,
  "download_url": "/api/export/download/report_abc123.pdf.json"
}
```

**Example:**
```bash
curl -X POST http://localhost:8000/api/export/pdf \
  -H "Content-Type: application/json" \
  -d '{
    "workflow_id": "abc123",
    "include_sections": ["summary", "metrics"],
    "title": "Q4 Model Performance"
  }'
```

**Implementation Note:**
This endpoint returns structured JSON data that can be rendered as PDF using reportlab. To generate actual PDFs, install reportlab and implement a PDF renderer using the structured data.

**Structured Data Format:**
```json
{
  "title": "Model Report",
  "generated_at": "2026-01-05T12:00:00Z",
  "workflow_id": "abc123",
  "sections": [
    {
      "type": "summary",
      "title": "Model Summary",
      "content": {
        "total_models": 5,
        "total_observations": 1000,
        "cv_method": "time_series_cv",
        "cv_folds": 5
      }
    }
  ]
}
```

---

### 5. Export PowerPoint Report

**Endpoint:** `POST /api/export/pptx`

Generate a PowerPoint presentation (structured data format).

**Request Body:**
```json
{
  "workflow_id": "job-id",
  "include_sections": ["summary", "features", "metrics", "predictions"],
  "title": "Model Presentation"
}
```

**Parameters:** Same as PDF export

**Response:**
```json
{
  "filename": "report_abc123.pptx.json",
  "content_type": "application/json",
  "size": 15678,
  "download_url": "/api/export/download/report_abc123.pptx.json"
}
```

**Implementation Note:**
This endpoint returns structured JSON data that can be rendered as PPTX using python-pptx. To generate actual presentations, install python-pptx and implement a PPTX renderer.

**Structured Data Format:**
```json
{
  "title": "Model Report",
  "generated_at": "2026-01-05T12:00:00Z",
  "workflow_id": "abc123",
  "slides": [
    {
      "type": "title",
      "title": "Model Report",
      "subtitle": "Generated: 2026-01-05"
    },
    {
      "type": "bullet",
      "title": "Model Summary",
      "bullets": [
        "Total Models: 5",
        "CV Folds: 5"
      ]
    },
    {
      "type": "table",
      "title": "Performance Metrics",
      "table_data": [
        ["Model", "RMSE", "MAE"],
        ["model_1", "10.5", "8.2"]
      ]
    }
  ]
}
```

---

### 6. Export HTML Report

**Endpoint:** `POST /api/export/html`

Generate a standalone HTML report with embedded CSS.

**Request Body:**
```json
{
  "workflow_id": "job-id",
  "include_sections": ["summary", "features", "metrics", "predictions"],
  "title": "Model Report"
}
```

**Parameters:** Same as PDF export

**Response:** HTML file download

**Example:**
```bash
curl -X POST http://localhost:8000/api/export/html \
  -H "Content-Type: application/json" \
  -d '{
    "workflow_id": "abc123",
    "include_sections": ["summary", "features", "metrics"],
    "title": "Monthly Model Review"
  }' \
  -o report.html
```

**Features:**
- Standalone HTML with embedded CSS (no external dependencies)
- Responsive design
- Gradient header with purple theme
- Interactive tables
- Summary metrics with visual indicators
- Sample predictions table
- Professional styling

---

### 7. Download File

**Endpoint:** `GET /api/export/download/{filename}`

Download a previously generated export file.

**Parameters:**
- `filename` (string, required): Filename returned from export endpoint

**Response:** File download

**Example:**
```bash
curl -X GET http://localhost:8000/api/export/download/report_abc123.pdf.json \
  -o report_data.json
```

---

## Usage Examples

### Export Workflow Results as CSV

```python
import requests

# Export outputs table
response = requests.post(
    "http://localhost:8000/api/export/csv",
    json={
        "data_id": "workflow-job-id",
        "format": "csv",
        "options": {
            "table": "outputs",
            "index": False
        }
    }
)

with open("outputs.csv", "wb") as f:
    f.write(response.content)
```

### Generate HTML Report

```python
import requests

# Generate comprehensive HTML report
response = requests.post(
    "http://localhost:8000/api/export/html",
    json={
        "workflow_id": "workflow-job-id",
        "include_sections": ["summary", "features", "metrics", "predictions"],
        "title": "Q4 2025 Model Performance Report"
    }
)

with open("model_report.html", "wb") as f:
    f.write(response.content)
```

### Export Multiple Tables

```python
import requests

job_id = "abc123"
tables = ["outputs", "coefficients", "stats", "model_stats"]

for table in tables:
    response = requests.post(
        "http://localhost:8000/api/export/csv",
        json={
            "data_id": job_id,
            "format": "csv",
            "options": {"table": table}
        }
    )

    with open(f"{table}.csv", "wb") as f:
        f.write(response.content)
```

### Generate PDF Report Structure

```python
import requests
import json

# Get PDF report structure
response = requests.post(
    "http://localhost:8000/api/export/pdf",
    json={
        "workflow_id": "abc123",
        "include_sections": ["summary", "features", "metrics"],
        "title": "Model Analysis Report"
    }
)

result = response.json()
print(f"Report saved: {result['filename']}")
print(f"Download URL: {result['download_url']}")

# Download the structured data
download_response = requests.get(
    f"http://localhost:8000{result['download_url']}"
)

report_data = download_response.json()

# Use reportlab to render PDF (requires implementation)
# render_pdf_from_structure(report_data, "final_report.pdf")
```

---

## Error Handling

All endpoints return standard HTTP error codes:

- **400 Bad Request**: Invalid parameters or missing dependencies (e.g., pyarrow for Parquet)
- **404 Not Found**: Data/workflow not found
- **500 Internal Server Error**: Server-side error during export

**Error Response Format:**
```json
{
  "detail": "Error message describing the issue"
}
```

**Example Errors:**

```json
{
  "detail": "Data file error: Data not found: invalid-id"
}
```

```json
{
  "detail": "Parquet export requires pyarrow. Install with: pip install pyarrow"
}
```

---

## Integration with Frontend

### React Example

```typescript
// Export results as CSV
const exportResults = async (jobId: string, table: string) => {
  const response = await fetch('/api/export/csv', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      data_id: jobId,
      format: 'csv',
      options: { table }
    })
  });

  const blob = await response.blob();
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${table}_${jobId}.csv`;
  a.click();
};

// Generate HTML report
const generateReport = async (jobId: string) => {
  const response = await fetch('/api/export/html', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      workflow_id: jobId,
      include_sections: ['summary', 'features', 'metrics', 'predictions'],
      title: 'Model Performance Report'
    })
  });

  const blob = await response.blob();
  const url = window.URL.createObjectURL(blob);
  window.open(url, '_blank');
};
```

---

## Dependencies

### Required
- pandas >= 2.0.0
- fastapi >= 0.100.0
- pydantic >= 2.0.0

### Optional
- pyarrow >= 10.0.0 (for Parquet export)
- reportlab >= 4.0.0 (for actual PDF generation)
- python-pptx >= 0.6.0 (for actual PPTX generation)

---

## Notes

1. **File Storage**: All exported files are stored in the `RESULTS_DIR` configured in settings.

2. **PDF/PPTX**: The PDF and PPTX endpoints return structured JSON data. To generate actual binary files, you'll need to implement renderers using reportlab and python-pptx respectively.

3. **HTML Reports**: HTML reports are fully functional and can be opened directly in a browser. They are self-contained with embedded CSS.

4. **Data Sources**: Export endpoints accept both uploaded file IDs and workflow job IDs, automatically detecting the correct data source.

5. **Security**: Consider adding authentication/authorization middleware for production deployments to protect sensitive data.

6. **Performance**: For large datasets, consider implementing streaming responses or pagination.
