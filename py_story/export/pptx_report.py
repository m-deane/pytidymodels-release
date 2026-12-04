"""
PowerPoint export for model stories (Phase 4).

Generates stakeholder-ready PowerPoint presentations from ModelStory objects.

Usage:
    from py_story.export import generate_pptx_report

    generate_pptx_report(story, 'model_story.pptx', title='Sales Model Analysis')
"""

from typing import Optional

from py_story.story import ModelStory


def generate_pptx_report(
    story: "ModelStory", output_path: str, title: Optional[str] = None, theme: str = "emerald_dark"
) -> str:
    """
    Generate PowerPoint presentation from ModelStory.

    Creates a professional PowerPoint presentation with:
    - Title slide
    - Executive summary (split by section over as many slides as it needs)
    - Feature importance (table + chart)
    - Causal vs predictive classification
    - Top feature stories
    - Recommendations

    Parameters
    ----------
    story : ModelStory
        Fitted ModelStory object
    output_path : str
        Path to save .pptx file
    title : str, optional
        Presentation title (default: f"{target} Model Story")
    theme : str
        Visualization theme for charts ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
        Default: 'emerald_dark'

    Returns
    -------
    str
        Output file path

    Examples
    --------
    >>> from py_story.export import generate_pptx_report
    >>> generate_pptx_report(story, 'sales_model.pptx', title='Sales Forecasting Analysis')
    """
    try:
        from pptx import Presentation
        from pptx.util import Inches
    except ImportError:
        raise ImportError(
            "python-pptx required for PowerPoint export. Install with:\n" "pip install python-pptx"
        )

    # Create presentation
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(7.5)

    # Set title
    if title is None:
        title = f"{story.target_col.title()} Model Story"

    # Slide 1: Title
    _add_title_slide(prs, title)

    # Slides 2..: Executive Summary, split by section so each slide fits
    summary = story.generate_executive_summary(max_features=5)
    _add_text_slides(prs, "Executive Summary", summary, theme)

    # Slide 3: Feature Importance
    importance = story.analyze_importance()
    _add_importance_slide(prs, importance, story, theme)

    # Slide 4: Causal vs Predictive
    causal = story.distinguish_causal_predictive()
    _add_causal_slide(prs, causal, theme)

    # Top Feature Stories (a long story continues on the next slide)
    stories = story.generate_feature_stories(max_features=3)
    for feature, feature_story in stories.items():
        _add_feature_story_slide(prs, feature, feature_story, story, theme)

    # Recommendations
    _add_recommendations_slide(prs, causal, theme)

    # Save
    prs.save(output_path)

    return output_path


def _add_title_slide(prs, title):
    """Add title slide."""

    slide_layout = prs.slide_layouts[0]  # Title slide layout
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title_shape = slide.shapes.title
    title_shape.text = title

    # Subtitle
    subtitle = slide.placeholders[1]
    subtitle.text = "Data-Driven Model Explanation"


#: Characters of body text per slide (14 pt in the layout's 9 x 5.5 inch body placeholder).
MAX_SLIDE_CHARS = 1200


def _split_for_slides(content, max_chars=MAX_SLIDE_CHARS):
    """Split ``content`` into chunks of whole paragraphs, each at most ``max_chars``.

    Blank-line separated blocks (the summary's sections) are kept together. A block
    longer than ``max_chars`` is split on sentence ends, and only a single sentence
    longer than the budget is left over-long.
    """
    import re

    blocks = [b.strip() for b in re.split(r"\n\s*\n", content or "") if b.strip()]
    pieces = []
    for block in blocks:
        if len(block) <= max_chars:
            pieces.append(block)
            continue
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", block):
            if current and len(current) + 1 + len(sentence) > max_chars:
                pieces.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            pieces.append(current)

    chunks, current = [], []
    size = 0
    for piece in pieces:
        if current and size + len(piece) > max_chars:
            chunks.append(current)
            current, size = [], 0
        current.append(piece)
        size += len(piece)
    if current:
        chunks.append(current)
    return chunks or [[""]]


def _add_text_slides(prs, title, content, theme, font_pt=14):
    """Add one or more text slides, writing into the layout's body placeholder."""
    from pptx.util import Pt

    chunks = _split_for_slides(content)
    for i, paragraphs in enumerate(chunks, start=1):
        slide = prs.slides.add_slide(prs.slide_layouts[1])  # Title and content
        slide.shapes.title.text = title if len(chunks) == 1 else f"{title} ({i} of {len(chunks)})"
        text_frame = slide.placeholders[1].text_frame
        text_frame.word_wrap = True
        for j, text in enumerate(paragraphs):
            p = text_frame.paragraphs[0] if j == 0 else text_frame.add_paragraph()
            p.text = text
            p.font.size = Pt(font_pt)


def _add_text_slide(prs, title, content, theme):
    """Add text content slide(s); kept for callers of the old helper."""
    _add_text_slides(prs, title, content, theme)


def _add_importance_slide(prs, importance, story, theme):
    """Add feature importance slide with chart."""
    from pptx.util import Inches
    from pptx.chart.data import CategoryChartData
    from pptx.enum.chart import XL_CHART_TYPE

    slide_layout = prs.slide_layouts[5]  # Title only
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title = slide.shapes.title
    title.text = "Feature Importance"

    # Top 10 features
    top_imp = importance.head(10)

    # Add chart
    chart_data = CategoryChartData()
    chart_data.categories = top_imp["feature"].tolist()
    chart_data.add_series("Importance", top_imp["importance"].tolist())

    x, y, cx, cy = Inches(1), Inches(1.5), Inches(8), Inches(5)
    chart = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, x, y, cx, cy, chart_data).chart

    # Style chart
    chart.has_legend = False


def _add_causal_slide(prs, causal, theme):
    """Add causal vs predictive classification slide."""
    from pptx.util import Inches

    slide_layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(slide_layout)

    # Title
    title = slide.shapes.title
    title.text = "Causal vs Predictive Analysis"

    # Add table
    rows = min(len(causal) + 1, 11)  # Max 10 features
    cols = 3

    left = Inches(1)
    top = Inches(2)
    width = Inches(8)
    height = Inches(4)

    table = slide.shapes.add_table(rows, cols, left, top, width, height).table

    # Header
    table.cell(0, 0).text = "Feature"
    table.cell(0, 1).text = "Evidence"
    table.cell(0, 2).text = "Recommendation"

    # Data
    for i, row in enumerate(causal.head(10).itertuples(), start=1):
        table.cell(i, 0).text = row.feature
        table.cell(i, 1).text = row.causal_evidence
        table.cell(i, 2).text = row.recommendation[:50] + "..."  # Truncate


def _add_feature_story_slide(prs, feature, story_text, story_obj, theme):
    """Add feature story slide(s)."""
    _add_text_slides(prs, f"Feature Deep Dive: {feature.title()}", story_text, theme, font_pt=12)


def _add_recommendations_slide(prs, causal, theme):
    """Add recommendations slide, written into the layout's body placeholder."""
    from pptx.util import Pt

    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Recommendations"

    causal_features = causal[causal["causal_evidence"].isin(["strong", "moderate"])]
    text_frame = slide.placeholders[1].text_frame
    text_frame.word_wrap = True

    if len(causal_features) == 0:
        p = text_frame.paragraphs[0]
        p.text = "No causal features identified. Focus on model improvement or additional data collection."
        p.font.size = Pt(14)
        return

    for i, row in enumerate(causal_features.head(5).itertuples()):
        p = text_frame.paragraphs[0] if i == 0 else text_frame.add_paragraph()
        p.text = f"{row.feature}: {row.recommendation}"
        p.level = 0
        p.font.size = Pt(12)

    p = text_frame.add_paragraph()
    p.text = "Important caveats:"
    p.font.size = Pt(12)
    p.font.bold = True

    for caveat in (
        "Test interventions on small scale before full deployment",
        "Monitor for unintended consequences",
    ):
        p = text_frame.add_paragraph()
        p.text = caveat
        p.level = 1
        p.font.size = Pt(11)
