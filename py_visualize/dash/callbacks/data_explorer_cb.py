"""Data Explorer callbacks - Handle filtering and data table updates."""

from dash import Input, Output, State
from dash.exceptions import PreventUpdate
import pandas as pd
from typing import List
from datetime import datetime

from py_visualize.dash.utils.data_processing import (
    get_model_unique_values,
)


def register_data_explorer_callbacks(
    app,
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    stats: pd.DataFrame,
):
    """
    Register callbacks for the Data Explorer tab.

    Parameters
    ----------
    app : Dash
        Dash application instance
    outputs : pd.DataFrame
        Model outputs from extract_outputs()
    coefficients : pd.DataFrame
        Coefficients from extract_outputs()
    stats : pd.DataFrame
        Stats from extract_outputs()
    """

    # Total models for count display
    total_models = len(get_model_unique_values(outputs))

    # Helper to get column list for dataset
    def get_columns_for_dataset(dataset: str) -> List[str]:
        if dataset == "outputs":
            return list(outputs.columns)
        elif dataset == "coefficients":
            return list(coefficients.columns)
        else:
            return list(stats.columns)

    # Helper to filter data based on all filters
    def apply_filters(
        df: pd.DataFrame,
        wflow_filter: List[str],
        model_group_filter: List[str],
        group_filter: List[str],
        model_filter: List[str],
        model_type_filter: List[str],
        split_filter: List[str],
        year_filter: List[int],
        month_filter: List[int],
    ) -> pd.DataFrame:
        """Apply all filters to the dataframe."""
        filtered = df.copy()

        # Workflow filter
        if wflow_filter and len(wflow_filter) > 0 and "wflow_id" in filtered.columns:
            filtered = filtered[filtered["wflow_id"].isin(wflow_filter)]

        # Model group filter
        if (
            model_group_filter
            and len(model_group_filter) > 0
            and "model_group_name" in filtered.columns
        ):
            filtered = filtered[filtered["model_group_name"].isin(model_group_filter)]

        # Group filter
        if group_filter and len(group_filter) > 0 and "group" in filtered.columns:
            filtered = filtered[filtered["group"].isin(group_filter)]

        # Model type filter
        if model_type_filter and len(model_type_filter) > 0 and "model" in filtered.columns:
            filtered = filtered[filtered["model"].isin(model_type_filter)]

        # Model unique filter (requires constructing model_unique)
        if model_filter and len(model_filter) > 0:
            # Try to match on model_unique column or construct it
            if "model_unique" in filtered.columns:
                filtered = filtered[filtered["model_unique"].isin(model_filter)]
            else:
                # Construct model_unique and filter
                def make_model_unique(row):
                    parts = []
                    if "wflow_id" in row and pd.notna(row.get("wflow_id")):
                        parts.append(str(row["wflow_id"]))
                    if "group" in row and pd.notna(row.get("group")):
                        parts.append(str(row["group"]))
                    if "model" in row and pd.notna(row.get("model")):
                        parts.append(str(row["model"]))
                    return " | ".join(parts) if parts else ""

                if not filtered.empty:
                    filtered["_model_unique"] = filtered.apply(make_model_unique, axis=1)
                    filtered = filtered[filtered["_model_unique"].isin(model_filter)]
                    filtered = filtered.drop(columns=["_model_unique"])

        # Split filter
        if split_filter and len(split_filter) > 0 and "split" in filtered.columns:
            filtered = filtered[filtered["split"].isin(split_filter)]

        # Year filter
        if year_filter and len(year_filter) > 0 and "date" in filtered.columns:
            filtered["date"] = pd.to_datetime(filtered["date"], errors="coerce")
            filtered = filtered[filtered["date"].dt.year.isin(year_filter)]

        # Month filter
        if month_filter and len(month_filter) > 0 and "date" in filtered.columns:
            filtered["date"] = pd.to_datetime(filtered["date"], errors="coerce")
            filtered = filtered[filtered["date"].dt.month.isin(month_filter)]

        return filtered

    # Callback: Update column visibility options when dataset changes
    @app.callback(
        Output("explorer-column-visibility", "options"),
        Output("explorer-column-visibility", "value"),
        Input("explorer-dataset-selector", "value"),
        State("explorer-output-columns", "data"),
        State("explorer-coef-columns", "data"),
        State("explorer-stats-columns", "data"),
    )
    def update_column_options(dataset, output_cols, coef_cols, stats_cols):
        """Update column visibility dropdown when dataset changes."""
        if dataset == "outputs":
            cols = output_cols or []
        elif dataset == "coefficients":
            cols = coef_cols or []
        else:
            cols = stats_cols or []

        options = [{"label": col, "value": col} for col in cols]
        return options, cols  # All columns selected by default

    # Callback: Update data table when filters or dataset changes
    @app.callback(
        Output("explorer-data-table", "data"),
        Output("explorer-data-table", "columns"),
        Output("explorer-data-table", "page_size"),
        Output("explorer-data-table", "tooltip_data"),
        Output("explorer-table-info", "children"),
        Output("explorer-filter-model-count", "children"),
        [
            Input("explorer-dataset-selector", "value"),
            Input("explorer-wflow-filter", "value"),
            Input("explorer-model-group-filter", "value"),
            Input("explorer-group-filter", "value"),
            Input("explorer-model-filter", "value"),
            Input("explorer-model-type-filter", "value"),
            Input("explorer-split-filter", "value"),
            Input("explorer-year-filter", "value"),
            Input("explorer-month-filter", "value"),
            Input("explorer-column-visibility", "value"),
            Input("explorer-rows-per-page", "value"),
        ],
    )
    def update_data_table(
        dataset,
        wflow_filter,
        model_group_filter,
        group_filter,
        model_filter,
        model_type_filter,
        split_filter,
        year_filter,
        month_filter,
        visible_columns,
        rows_per_page,
    ):
        """Update the data table based on selected dataset and filters."""
        # Select dataset
        if dataset == "outputs":
            df = outputs.copy()
            dataset_label = "Outputs"
        elif dataset == "coefficients":
            df = coefficients.copy()
            dataset_label = "Coefficients"
        else:
            df = stats.copy()
            dataset_label = "Stats"

        if df.empty:
            return (
                [],
                [],
                rows_per_page or 25,
                [],
                f"No {dataset_label.lower()} data available",
                "0",
            )

        # Apply filters
        filtered = apply_filters(
            df,
            wflow_filter,
            model_group_filter,
            group_filter,
            model_filter,
            model_type_filter,
            split_filter,
            year_filter,
            month_filter,
        )

        # Filter columns based on visibility
        if visible_columns and len(visible_columns) > 0:
            # Only keep columns that exist in the dataframe
            visible_columns = [c for c in visible_columns if c in filtered.columns]
            if visible_columns:
                filtered = filtered[visible_columns]

        # Count unique models in filtered data
        model_count = 0
        if not filtered.empty:
            model_unique_vals = get_model_unique_values(filtered)
            model_count = len(model_unique_vals)

        # Create columns for DataTable
        columns = []
        for col in filtered.columns:
            col_config = {
                "name": col,
                "id": col,
            }
            # Format numeric columns
            if filtered[col].dtype in ["float64", "float32"]:
                col_config["type"] = "numeric"
                col_config["format"] = {"specifier": ".4f"}
            columns.append(col_config)

        # Create tooltip data for cell content preview
        tooltip_data = []
        for _, row in filtered.iterrows():
            row_tooltip = {}
            for col in filtered.columns:
                val = row[col]
                if pd.notna(val):
                    # Show full value in tooltip for truncated cells
                    row_tooltip[col] = {"value": str(val), "type": "text"}
            tooltip_data.append(row_tooltip)

        # Prepare table info text
        info_text = f"Showing {len(filtered):,} rows from {dataset_label}"
        if len(filtered) < len(df):
            info_text += f" (filtered from {len(df):,} total)"

        # Convert to records for DataTable
        data = filtered.to_dict("records")

        return data, columns, rows_per_page or 25, tooltip_data, info_text, str(model_count)

    # Callback: Reset all filters
    @app.callback(
        Output("explorer-wflow-filter", "value"),
        Output("explorer-model-group-filter", "value"),
        Output("explorer-group-filter", "value"),
        Output("explorer-model-filter", "value"),
        Output("explorer-model-type-filter", "value"),
        Output("explorer-split-filter", "value"),
        Output("explorer-year-filter", "value"),
        Output("explorer-month-filter", "value"),
        Input("explorer-reset-all-filters", "n_clicks"),
        prevent_initial_call=True,
    )
    def reset_all_filters(n_clicks):
        """Reset all filters to empty (show all)."""
        if not n_clicks:
            raise PreventUpdate
        return [], [], [], [], [], [], [], []

    # Callback: Export to CSV
    @app.callback(
        Output("explorer-download-csv", "data"),
        Input("explorer-export-csv", "n_clicks"),
        [
            State("explorer-dataset-selector", "value"),
            State("explorer-wflow-filter", "value"),
            State("explorer-model-group-filter", "value"),
            State("explorer-group-filter", "value"),
            State("explorer-model-filter", "value"),
            State("explorer-model-type-filter", "value"),
            State("explorer-split-filter", "value"),
            State("explorer-year-filter", "value"),
            State("explorer-month-filter", "value"),
            State("explorer-column-visibility", "value"),
        ],
        prevent_initial_call=True,
    )
    def export_csv(
        n_clicks,
        dataset,
        wflow_filter,
        model_group_filter,
        group_filter,
        model_filter,
        model_type_filter,
        split_filter,
        year_filter,
        month_filter,
        visible_columns,
    ):
        """Export filtered data to CSV."""
        if not n_clicks:
            raise PreventUpdate

        # Select dataset
        if dataset == "outputs":
            df = outputs.copy()
        elif dataset == "coefficients":
            df = coefficients.copy()
        else:
            df = stats.copy()

        # Apply filters
        filtered = apply_filters(
            df,
            wflow_filter,
            model_group_filter,
            group_filter,
            model_filter,
            model_type_filter,
            split_filter,
            year_filter,
            month_filter,
        )

        # Filter columns
        if visible_columns and len(visible_columns) > 0:
            visible_columns = [c for c in visible_columns if c in filtered.columns]
            if visible_columns:
                filtered = filtered[visible_columns]

        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{dataset}_{timestamp}.csv"

        return dict(content=filtered.to_csv(index=False), filename=filename)

    # Callback: Export to Excel
    @app.callback(
        Output("explorer-download-excel", "data"),
        Input("explorer-export-excel", "n_clicks"),
        [
            State("explorer-dataset-selector", "value"),
            State("explorer-wflow-filter", "value"),
            State("explorer-model-group-filter", "value"),
            State("explorer-group-filter", "value"),
            State("explorer-model-filter", "value"),
            State("explorer-model-type-filter", "value"),
            State("explorer-split-filter", "value"),
            State("explorer-year-filter", "value"),
            State("explorer-month-filter", "value"),
            State("explorer-column-visibility", "value"),
        ],
        prevent_initial_call=True,
    )
    def export_excel(
        n_clicks,
        dataset,
        wflow_filter,
        model_group_filter,
        group_filter,
        model_filter,
        model_type_filter,
        split_filter,
        year_filter,
        month_filter,
        visible_columns,
    ):
        """Export filtered data to Excel."""
        if not n_clicks:
            raise PreventUpdate

        # Select dataset
        if dataset == "outputs":
            df = outputs.copy()
        elif dataset == "coefficients":
            df = coefficients.copy()
        else:
            df = stats.copy()

        # Apply filters
        filtered = apply_filters(
            df,
            wflow_filter,
            model_group_filter,
            group_filter,
            model_filter,
            model_type_filter,
            split_filter,
            year_filter,
            month_filter,
        )

        # Filter columns
        if visible_columns and len(visible_columns) > 0:
            visible_columns = [c for c in visible_columns if c in filtered.columns]
            if visible_columns:
                filtered = filtered[visible_columns]

        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{dataset}_{timestamp}.xlsx"

        # Convert to Excel bytes
        import io

        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            filtered.to_excel(writer, index=False, sheet_name=dataset.title())
        output.seek(0)

        return dict(
            content=output.getvalue(),
            filename=filename,
            base64=True,
        )
