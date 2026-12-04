"""
Pydantic schemas for data endpoints.
"""

from pydantic import BaseModel
from typing import List, Any, Optional


class ColumnInfo(BaseModel):
    """Information about a data column."""
    name: str
    dtype: str
    nullable: bool
    unique_count: int
    sample_values: List[Any]
    suggested_role: Optional[str] = None  # outcome, predictor, date, group, id


class DataUploadResponse(BaseModel):
    """Response from file upload."""
    file_id: str
    filename: str
    rows: int
    columns: List[ColumnInfo]
    preview: List[dict]
    column_roles: Optional[List[dict]] = None
    # False when the upload was sent with save=false: the file is usable by
    # its file_id but is not listed in GET /datasets until it is saved.
    saved: bool = True


class DataPreviewResponse(BaseModel):
    """Response from data preview."""
    file_id: str
    rows: int
    columns: List[ColumnInfo]
    preview: List[dict]
    date_ranges: Optional[dict] = None  # {col_name: {minDate, maxDate}} over full dataset
    group_stats: Optional[dict] = None  # {group_col: [{group, count, minDate, maxDate}]} over full dataset
    date_window: Optional[dict] = None  # rows/groups before and after a modeling window
    as_of: Optional[dict] = None  # vintage snapshot applied before the preview


class ColumnAnalysisResponse(BaseModel):
    """Response from column analysis."""
    columns: List[ColumnInfo]


class ColumnRolesRequest(BaseModel):
    """Request to set column roles."""
    outcome: str
    date: Optional[str] = None
    group: Optional[str] = None
    id_column: Optional[str] = None
    predictors: List[str]


class SplitConfig(BaseModel):
    """Train/test split configuration."""
    type: str  # "time", "random", "grouped"
    train_proportion: float
    train_end_date: Optional[str] = None
