"""The data preview reports per-group row counts for text group columns.

pandas 3 reads text as ``StringDtype``, not ``object``, so a check on
``dtype == "object"`` found no group columns and the builder never warned
that a group was under the minimum size.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402

CSV = "date,region,y\n" + "".join(
    f"2020-{m:02d}-01,{r},{i}\n" for i, (m, r) in enumerate((m, r) for m in range(1, 13) for r in ("North", "South"))
) + "".join(f"2021-{m:02d}-01,North,{m}\n" for m in range(1, 13))


def test_preview_counts_rows_per_text_group():
    client = TestClient(app)
    up = client.post("/api/data/upload", files={"file": ("panel.csv", io.BytesIO(CSV.encode()), "text/csv")})
    assert up.status_code == 200
    preview = client.get(f"/api/data/preview/{up.json()['file_id']}?rows=500")
    assert preview.status_code == 200
    stats = preview.json()["group_stats"]
    assert stats is not None and "region" in stats
    counts = {row["group"]: row["count"] for row in stats["region"]}
    assert counts == {"North": 24, "South": 12}
