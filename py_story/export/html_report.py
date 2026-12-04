"""
HTML report generation for stakeholder-friendly model explanations.

Generates comprehensive HTML reports with embedded Plotly visualizations,
narratives, and analysis summaries.
"""

from typing import Optional, TYPE_CHECKING
import html
import pandas as pd
from pathlib import Path

if TYPE_CHECKING:
    from py_story import ModelStory


_PLOTLY_CDN_TAG = '<script src="https://cdn.plot.ly/plotly-2.26.0.min.js"></script>'

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Model Story Report: {title}</title>
    <script src="https://cdn.plot.ly/plotly-2.26.0.min.js"></script>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #2C3E50;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #F8F9FA;
        }}
        h1 {{
            color: #2C3E50;
            border-bottom: 3px solid #3498DB;
            padding-bottom: 10px;
            margin-bottom: 30px;
        }}
        h2 {{
            color: #34495E;
            border-bottom: 2px solid #BDC3C7;
            padding-bottom: 8px;
            margin-top: 40px;
            margin-bottom: 20px;
        }}
        h3 {{
            color: #7F8C8D;
            margin-top: 25px;
            margin-bottom: 15px;
        }}
        .section {{
            background-color: white;
            padding: 25px;
            margin-bottom: 25px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .executive-summary {{
            background-color: #EBF5FB;
            border-left: 5px solid #3498DB;
            padding: 20px;
            margin-bottom: 30px;
            border-radius: 5px;
        }}
        .key-finding {{
            background-color: #E8F8F5;
            border-left: 4px solid #27AE60;
            padding: 15px;
            margin: 10px 0;
            border-radius: 4px;
        }}
        .caution {{
            background-color: #FEF5E7;
            border-left: 4px solid #F39C12;
            padding: 15px;
            margin: 10px 0;
            border-radius: 4px;
        }}
        .feature-story {{
            background-color: #F8F9FA;
            padding: 20px;
            margin: 15px 0;
            border-radius: 6px;
            border: 1px solid #DEE2E6;
        }}
        .feature-story h3 {{
            color: #2C3E50;
            margin-top: 0;
        }}
        .feature-story p {{
            margin-bottom: 12px;
            text-align: justify;
        }}
        .feature-story .quantitative {{
            font-weight: 600;
            color: #2C3E50;
        }}
        .key-findings {{
            background-color: #E8F8F5;
            border: 2px solid #27AE60;
            border-radius: 8px;
            padding: 20px;
            margin: 20px 0;
        }}
        .key-findings h3 {{
            color: #27AE60;
            margin-top: 0;
        }}
        .key-findings ul {{
            list-style-type: none;
            padding-left: 0;
        }}
        .key-findings li {{
            padding: 5px 0;
            border-bottom: 1px solid #E0E0E0;
        }}
        .key-findings li:last-child {{
            border-bottom: none;
        }}
        .data-summary {{
            background-color: #F5F6FA;
            border-radius: 6px;
            padding: 15px;
            margin: 15px 0;
            font-size: 0.9em;
        }}
        .data-summary table {{
            width: 100%;
            border-collapse: collapse;
        }}
        .data-summary th, .data-summary td {{
            padding: 8px 12px;
            text-align: left;
            border-bottom: 1px solid #E0E0E0;
        }}
        .data-summary th {{
            font-weight: 600;
            color: #34495E;
        }}
        .plot-container {{
            margin: 20px 0;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #DEE2E6;
        }}
        th {{
            background-color: #34495E;
            color: white;
            font-weight: 600;
        }}
        tr:hover {{
            background-color: #F8F9FA;
        }}
        .legend {{
            display: inline-block;
            width: 15px;
            height: 15px;
            margin-right: 5px;
            border-radius: 3px;
        }}
        .critical {{ background-color: #E74C3C; }}
        .moderate {{ background-color: #F39C12; }}
        .minor {{ background-color: #95A5A6; }}
        .causal-icon {{ color: #27AE60; font-weight: bold; }}
        footer {{
            margin-top: 40px;
            padding: 20px;
            text-align: center;
            color: #7F8C8D;
            font-size: 0.9em;
            border-top: 1px solid #DEE2E6;
        }}
        .toc {{
            background-color: white;
            padding: 20px;
            margin-bottom: 25px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .toc ul {{
            list-style-type: none;
            padding-left: 0;
        }}
        .toc li {{
            padding: 5px 0;
        }}
        .toc a {{
            color: #3498DB;
            text-decoration: none;
        }}
        .toc a:hover {{
            text-decoration: underline;
        }}
    </style>
</head>
<body>
    <h1>{title}</h1>

    <!-- Table of Contents -->
    <div class="toc">
        <h2>Table of Contents</h2>
        <ul>
            <li><a href="#executive-summary">Executive Summary</a></li>
            <li><a href="#feature-importance">Feature Importance</a></li>
            <li><a href="#causal-analysis">Causal vs Predictive Analysis</a></li>
            <li><a href="#feature-stories">Feature Stories</a></li>
            <li><a href="#relationships">Feature Relationships</a></li>
            <li><a href="#dashboard">Interactive Dashboard</a></li>
            <li><a href="#recommendations">Recommendations & Caveats</a></li>
        </ul>
    </div>

    <!-- Executive Summary -->
    <div id="executive-summary" class="section">
        <h2>Executive Summary</h2>
        <div class="executive-summary">
            {executive_summary}
        </div>
    </div>

    <!-- Feature Importance -->
    <div id="feature-importance" class="section">
        <h2>Feature Importance & Causal Evidence</h2>
        <p>The following chart shows which variables have the strongest influence on predictions.
           Features marked with 🔗 have evidence of causal relationships.</p>
        <div class="plot-container">
            {importance_plot}
        </div>
        {importance_table}
    </div>

    <!-- Causal Analysis -->
    <div id="causal-analysis" class="section">
        <h2>Causal vs Predictive Analysis</h2>
        <p>Understanding the difference between causal drivers and predictive correlations
           is critical for making informed decisions:</p>
        <ul>
            <li><strong>Causal (🔗)</strong>: Changing these variables will likely change outcomes. Actionable levers.</li>
            <li><strong>Predictive (📊)</strong>: Correlate with outcomes but may not cause them. Useful for forecasting, not intervention.</li>
        </ul>
        {causal_table}
    </div>

    <!-- Feature Stories -->
    <div id="feature-stories" class="section">
        <h2>How Each Feature Affects the Target</h2>
        {feature_stories_html}
    </div>

    <!-- Relationships -->
    <div id="relationships" class="section">
        <h2>Feature-Target Relationships</h2>
        <p>These plots show how changing each feature affects the target variable:</p>
        <div class="plot-container">
            {relationships_plot}
        </div>
    </div>

    <!-- Dashboard -->
    <div id="dashboard" class="section">
        <h2>Interactive Dashboard</h2>
        <div class="plot-container">
            {dashboard_plot}
        </div>
    </div>

    <!-- Recommendations -->
    <div id="recommendations" class="section">
        <h2>Recommendations & Caveats</h2>
        {recommendations_html}
    </div>

    <footer>
        <p>Generated by py-story • Model Storytelling for Stakeholders</p>
        <p>Report generated on {timestamp}</p>
    </footer>

    <script>
        // Ensure Plotly plots resize with window
        window.addEventListener('resize', function() {{
            var plots = document.querySelectorAll('[data-plotly]');
            plots.forEach(function(plot) {{
                Plotly.Plots.resize(plot);
            }});
        }});
    </script>
</body>
</html>
"""


def _format_narrative_to_html(text: str) -> str:
    """Convert narrative text with section headers to HTML.

    Handles the multi-section format produced by the narrative engine, where
    sections are labelled with ALL CAPS headers (e.g. "MODEL PERFORMANCE:"),
    bullet points are prefixed with "- ", and paragraphs are separated by blank
    lines.  Plain text without any such markers is also handled gracefully and
    will be wrapped in ``<p>`` tags.

    Parameters
    ----------
    text : str
        Raw narrative text, potentially containing section headers, bullet
        points, and/or plain paragraphs.

    Returns
    -------
    str
        HTML string suitable for embedding inside a report div.

    Examples
    --------
    >>> html = _format_narrative_to_html("MODEL PERFORMANCE:\\nRMSE is 0.05.")
    >>> "<h3>" in html
    True
    """
    import re

    if not text or not text.strip():
        return ""

    # Normalise line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Convert section headers: lines that are ALL CAPS (with optional trailing
    # colon).  Strip() the captured group so trailing whitespace/newlines are
    # not included inside the <h3> tag.
    def _header_sub(m: "re.Match") -> str:
        return f"<h3>{html.escape(m.group(1).strip())}</h3>"

    text = re.sub(r"^([A-Z][A-Z\s]+):?[ \t]*$", _header_sub, text, flags=re.MULTILINE)

    # Convert bullet points: lines starting with "- "
    text = re.sub(
        r"^- (.+)$",
        lambda m: f"<li>{html.escape(m.group(1))}</li>",
        text,
        flags=re.MULTILINE,
    )

    # Wrap consecutive <li> items in <ul>
    text = re.sub(r"(<li>.+?</li>\n?)+", lambda m: f"<ul>{m.group(0)}</ul>", text, flags=re.DOTALL)

    # Ensure <h3> and <ul> tags are separated from adjacent content by blank
    # lines so the block-splitter below can treat them as independent elements.
    text = re.sub(r"(<h3>[^<]*</h3>)", r"\n\n\1\n\n", text)
    text = re.sub(r"(<ul>.*?</ul>)", r"\n\n\1\n\n", text, flags=re.DOTALL)

    # Split on one or more blank lines to obtain logical blocks
    blocks = re.split(r"\n{2,}", text)
    formatted = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if block.startswith("<h3>") or block.startswith("<ul>"):
            formatted.append(block)
        else:
            # Collapse any remaining single newlines within a block
            block = block.replace("\n", " ")
            formatted.append(f"<p>{html.escape(block)}</p>")

    return "\n".join(formatted)


def generate_html_report(
    story: "ModelStory",
    output_path: str,
    title: Optional[str] = None,
    include_code: bool = False,
    offline: bool = False,
) -> str:
    """
    Generate comprehensive HTML report.

    Parameters
    ----------
    story : ModelStory
        ModelStory object with analyses
    output_path : str
        Path to save HTML file
    title : str, optional
        Custom report title (default: auto-generated)
    include_code : bool
        Whether to include code appendix (default: False)
    offline : bool
        When False (default) the report loads plotly.js from a CDN, so the file is
        small but its charts need an internet connection. When True the plotly.js
        bundle (about 3.5 MB) is inlined, so the report works offline and as a
        single forwarded file.

    Returns
    -------
    str
        Path to generated HTML file

    Examples
    --------
    >>> from py_story import ModelStory
    >>> from py_story.export import generate_html_report
    >>>
    >>> story = ModelStory(fit, data, 'sales')
    >>> generate_html_report(story, 'sales_model_report.html')
    'sales_model_report.html'
    """
    from datetime import datetime

    # Generate title if not provided
    if title is None:
        title = f"{story.target_col.title()} Prediction"
    title = html.escape(title)

    # Generate components
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Executive summary — use the rich formatter to handle multi-section output
    exec_summary = story.generate_executive_summary()
    exec_summary_html = _format_narrative_to_html(exec_summary)

    # Get importance data (use cached or analyze fresh)
    importance_df = getattr(story, "_importance", None)
    if importance_df is None:
        importance_df = story.analyze_importance(top_n=10)

    # Get causal classification (use cached or analyze fresh)
    causal_df = getattr(story, "_causal_classification", None)
    if causal_df is None:
        try:
            causal_df = story.distinguish_causal_predictive()
        except Exception:
            causal_df = pd.DataFrame(columns=["feature", "causal_evidence", "causal_source"])

    # Importance plot
    importance_fig = story.plot_importance(top_n=10)
    importance_plot_html = importance_fig.to_html(full_html=False, include_plotlyjs=False)

    # Importance table
    importance_table_html = _create_importance_table(importance_df, causal_df)

    # Causal classification table
    causal_table_html = _create_causal_table(causal_df)

    # Feature stories
    feature_stories = story.generate_feature_stories(max_features=5)
    feature_stories_html = _create_feature_stories_html(feature_stories)

    # Relationships plot
    relationships_fig = story.plot_relationships()
    relationships_plot_html = relationships_fig.to_html(full_html=False, include_plotlyjs=False)

    # Dashboard
    dashboard_fig = story.create_dashboard()
    dashboard_plot_html = dashboard_fig.to_html(full_html=False, include_plotlyjs=False)

    # Recommendations - extract causal and top features from DataFrames
    causal_features = []
    if causal_df is not None and "causal_evidence" in causal_df.columns:
        causal_features = causal_df[causal_df["causal_evidence"].isin(["strong", "moderate"])][
            "feature"
        ].tolist()

    top_features = (
        importance_df["feature"].tolist()[:5]
        if importance_df is not None and "feature" in importance_df.columns
        else []
    )

    reader = getattr(story, "sensitivity_caveats", None)
    found = reader() if callable(reader) else []
    sensitivity_notes = found if isinstance(found, list) else []
    recommendations_html = _create_recommendations_html(
        causal_features, top_features, sensitivity_notes=sensitivity_notes
    )

    # Code appendix (optional)
    code_appendix_html = ""
    if include_code:
        target = html.escape(story.target_col, quote=True)
        safe_output_path = html.escape(output_path, quote=True)
        code_appendix_html = f"""
    <div id="code-appendix" class="section">
        <h2>Code Appendix</h2>
        <pre><code>from py_story import ModelStory

# Create story
story = ModelStory(fit, data, '{target}')

# Analyze
story.analyze_importance()
story.analyze_relationships()
story.distinguish_causal_predictive()

# Generate report
story.export_report('{safe_output_path}')
</code></pre>
    </div>
"""

    # Fill template
    html_content = HTML_TEMPLATE.format(
        title=title,
        executive_summary=exec_summary_html,
        importance_plot=importance_plot_html,
        importance_table=importance_table_html,
        causal_table=causal_table_html,
        feature_stories_html=feature_stories_html,
        relationships_plot=relationships_plot_html,
        dashboard_plot=dashboard_plot_html,
        recommendations_html=recommendations_html,
        timestamp=timestamp,
    )

    if offline:
        from plotly.offline import get_plotlyjs

        html_content = html_content.replace(
            _PLOTLY_CDN_TAG, "<script>" + get_plotlyjs() + "</script>", 1
        )

    # Insert code appendix before footer if requested
    if code_appendix_html:
        html_content = html_content.replace("</body>", code_appendix_html + "</body>")

    # Ensure target_col appears in the HTML content (for searchability)
    target_meta = (
        f'<meta name="target-variable" content="{html.escape(story.target_col, quote=True)}">'
    )
    html_content = html_content.replace(
        '<meta charset="UTF-8">', f'<meta charset="UTF-8">\n    {target_meta}'
    )

    # Write to file
    output_file = Path(output_path)
    output_file.write_text(html_content, encoding="utf-8")

    return str(output_file)


_IMPORTANCE_CLASSES = {"critical", "moderate", "minor"}


def _create_importance_table(importance_df: pd.DataFrame, causal_df: pd.DataFrame = None) -> str:
    """Create HTML table for feature importance."""
    # Merge importance with causal evidence if causal_df provided
    if causal_df is not None and len(causal_df) > 0:
        merge_cols = [
            c for c in ["feature", "causal_evidence", "causal_source"] if c in causal_df.columns
        ]
        if "feature" in merge_cols:
            merged = importance_df.merge(causal_df[merge_cols], on="feature", how="left")
        else:
            merged = importance_df.copy()
    else:
        merged = importance_df.copy()

    rows = []
    for _, row in merged.head(10).iterrows():
        causal_icon = "🔗" if row.get("causal_evidence", "none") in ["strong", "moderate"] else ""
        raw_class = row.get("importance_category", "moderate")
        category_class = raw_class if raw_class in _IMPORTANCE_CLASSES else "moderate"
        rank_val = row.get("rank", "-")
        importance_val = row.get("importance", 0)
        category_display = category_class.capitalize()
        feature_name = html.escape(str(row["feature"]))
        evidence = html.escape(str(row.get("causal_evidence", "none")).capitalize())

        rows.append(f"""
            <tr>
                <td><span class="legend {category_class}"></span> {causal_icon} {feature_name}</td>
                <td>{importance_val:.3f}</td>
                <td>{html.escape(str(rank_val))}</td>
                <td>{category_display}</td>
                <td>{evidence}</td>
            </tr>
        """)

    return f"""
        <table>
            <thead>
                <tr>
                    <th>Feature</th>
                    <th>Importance</th>
                    <th>Rank</th>
                    <th>Category</th>
                    <th>Causal Evidence</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    """


def _create_causal_table(causal_df: pd.DataFrame) -> str:
    """Create HTML table for causal classification."""
    rows = []
    for _, row in causal_df.head(10).iterrows():
        evidence = row["causal_evidence"]
        icon = "🔗" if evidence in ["strong", "moderate"] else "📊"
        recommendation = (
            row.get("recommendation", "") if "recommendation" in causal_df.columns else ""
        )
        rec_display = html.escape(f"{recommendation[:80]}...") if recommendation else "-"

        rows.append(f"""
            <tr>
                <td>{icon} {html.escape(str(row['feature']))}</td>
                <td>{html.escape(str(evidence).capitalize())}</td>
                <td>{html.escape(str(row['causal_source']).capitalize())}</td>
                <td>{rec_display}</td>
            </tr>
        """)

    return f"""
        <table>
            <thead>
                <tr>
                    <th>Feature</th>
                    <th>Evidence Level</th>
                    <th>Source</th>
                    <th>Recommendation</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
    """


def _create_feature_stories_html(feature_stories: dict) -> str:
    """Create HTML for feature stories.

    Each story narrative is passed through ``_format_narrative_to_html`` so
    that multi-sentence, multi-paragraph narratives from the narrative engine
    render as proper HTML rather than a single flat text block.
    """
    stories_html = []

    for feature, story in feature_stories.items():
        display_name = html.escape(str(feature).replace("_", " ").title())
        story_body = _format_narrative_to_html(story)
        stories_html.append(f"""
            <div class="feature-story" data-feature="{html.escape(str(feature), quote=True)}">
                <h3>{display_name}</h3>
                {story_body}
            </div>
        """)

    return "\n".join(stories_html)


def _create_recommendations_html(causal_features, top_features=None, sensitivity_notes=None) -> str:
    """Create recommendations section.

    Parameters
    ----------
    causal_features : list or pd.DataFrame
        List of causal feature names, or a DataFrame with 'feature' and
        'causal_evidence'/'recommendation' columns.
    top_features : list, optional
        List of top feature names. If None and causal_features is a DataFrame,
        feature names are extracted from it.
    """
    html_parts = []

    # Handle DataFrame input (backward compat with single-arg callers)
    recommendations_map = {}
    if hasattr(causal_features, "columns"):
        df = causal_features
        if top_features is None:
            top_features = df["feature"].tolist() if "feature" in df.columns else []
        # Build recommendations map from DataFrame
        if "recommendation" in df.columns and "feature" in df.columns:
            recommendations_map = dict(zip(df["feature"], df["recommendation"]))
        # Extract causal features from DataFrame
        if "causal_evidence" in df.columns:
            causal_features = df[df["causal_evidence"].isin(["strong", "moderate"])][
                "feature"
            ].tolist()
        elif "recommendation" in df.columns:
            causal_features = df["feature"].tolist()
        else:
            causal_features = df["feature"].tolist() if "feature" in df.columns else []

    if top_features is None:
        top_features = []

    # High confidence actions (Recommendation section)
    if causal_features:
        html_parts.append('<div class="key-finding">')
        html_parts.append("<h3>Recommendation: Candidate Actions (Test Before Acting)</h3>")
        html_parts.append("<ul>")
        for feature in causal_features[:3]:
            rec_text = recommendations_map.get(feature, "")
            if rec_text:
                html_parts.append(f"<li>{html.escape(str(rec_text))}</li>")
            else:
                safe_name = html.escape(str(feature).replace("_", " "))
                html_parts.append(
                    f"<li>Consider {safe_name} as a candidate lever; test an intervention on a small scale before acting</li>"
                )
        html_parts.append("</ul>")
        html_parts.append("</div>")

    # Predictive indicators
    predictive = [f for f in top_features if f not in causal_features]
    if predictive:
        html_parts.append('<div class="caution">')
        html_parts.append("<h3>⚠️ Predictive Indicators (Not Necessarily Causal)</h3>")
        html_parts.append(
            "<p>These variables are useful for forecasting but changing them may not directly affect outcomes:</p>"
        )
        html_parts.append("<ul>")
        for feature in predictive[:3]:
            html_parts.append(f"<li>{html.escape(str(feature).replace('_', ' ').title())}</li>")
        html_parts.append("</ul>")
        html_parts.append("</div>")

    # General caveats
    html_parts.append("""
        <h3>General Caveats</h3>
        <ul>
            <li>Model predictions are based on historical patterns and may not account for unprecedented events</li>
            <li>Correlation does not imply causation - test interventions before large-scale implementation</li>
            <li>Model performance may degrade over time as data distributions change</li>
            <li>Always combine model insights with domain expertise and business context</li>
        </ul>
    """)

    if sensitivity_notes:
        html_parts.append("<h3>Sensitivity notes</h3>")
        html_parts.append("<ul>")
        for note in sensitivity_notes:
            if isinstance(note, dict):
                method = str(note.get("method", "")).strip()
                message = str(note.get("message", ""))
            else:
                method, message = "", str(note)
            label = f"{method}: {message}" if method else message
            html_parts.append(f"<li>{html.escape(label)}</li>")
        html_parts.append("</ul>")

    return "\n".join(html_parts)
