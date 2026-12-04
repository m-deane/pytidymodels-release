"""
PDF export for model stories (Phase 4).

Generates professional PDF reports from ModelStory objects using HTML as intermediate format.

Usage:
    from py_story.export import generate_pdf_report

    generate_pdf_report(story, 'model_story.pdf', title='Sales Model Analysis')
"""

from typing import Optional
import warnings
import tempfile
import os

from py_story.story import ModelStory


def generate_pdf_report(
    story: "ModelStory", output_path: str, title: Optional[str] = None, include_code: bool = False
) -> str:
    """
    Generate PDF report from ModelStory.

    Converts HTML report to PDF using weasyprint. When weasyprint (or its Pango
    libraries) is not available, writes an ``.html`` file next to ``output_path``
    and warns, so a report job that asked for a file always gets one;
    ``variable_report(output="pdf")`` behaves the same way. The returned path is the
    file that was written.

    Parameters
    ----------
    story : ModelStory
        Fitted ModelStory object
    output_path : str
        Path to save .pdf file
    title : str, optional
        Report title
    include_code : bool
        Include code examples in report

    Returns
    -------
    str
        Path of the file written: ``output_path`` for a PDF, the ``.html`` path on
        fallback.

    Examples
    --------
    >>> from py_story.export import generate_pdf_report
    >>> generate_pdf_report(story, 'sales_model.pdf', title='Sales Analysis')
    """
    from py_story.export.html_report import generate_html_report

    # Swap the extension whatever its case (or add one) so HTML never lands in a
    # file that is named like a PDF.
    html_fallback_path = os.path.splitext(output_path)[0] + ".html"
    try:
        from weasyprint import HTML, CSS
    except (ImportError, OSError) as exc:
        warnings.warn(
            f"WeasyPrint is not available ({exc}). Install with: pip install weasyprint "
            "(and Pango). Wrote an HTML report to "
            f"{html_fallback_path!r} instead of {output_path!r}; the returned path is the "
            "file that was written.",
            UserWarning,
            stacklevel=2,
        )
        return generate_html_report(story, html_fallback_path, title, include_code)

    # Generate HTML first
    from py_story.export.html_report import generate_html_report

    with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as tmp:
        html_path = tmp.name

    try:
        # Generate HTML
        generate_html_report(story, html_path, title, include_code)

        # Convert to PDF
        HTML(html_path).write_pdf(output_path, stylesheets=[CSS(string=_get_pdf_css())])

        return output_path

    finally:
        # Clean up temp file
        if os.path.exists(html_path):
            os.remove(html_path)


def _get_pdf_css() -> str:
    """
    Get additional CSS for PDF rendering.

    WeasyPrint has different CSS support than browsers,
    so we add PDF-specific styles.
    """
    return """
    @page {
        size: A4;
        margin: 2cm;
    }

    body {
        font-family: 'Helvetica', 'Arial', sans-serif;
        font-size: 11pt;
        line-height: 1.4;
    }

    h1 {
        font-size: 20pt;
        page-break-after: avoid;
    }

    h2 {
        font-size: 16pt;
        page-break-after: avoid;
        margin-top: 1.5em;
    }

    h3 {
        font-size: 13pt;
        page-break-after: avoid;
    }

    table {
        page-break-inside: avoid;
        width: 100%;
        border-collapse: collapse;
        margin: 1em 0;
    }

    th, td {
        padding: 0.5em;
        border: 1px solid #ddd;
        text-align: left;
    }

    th {
        background-color: #f8f9fa;
        font-weight: bold;
    }

    pre {
        page-break-inside: avoid;
        background-color: #f5f5f5;
        padding: 1em;
        border-left: 3px solid #3498db;
        font-size: 10pt;
    }

    /* Page breaks */
    .page-break {
        page-break-after: always;
    }

    /* Avoid breaks inside elements */
    .no-break {
        page-break-inside: avoid;
    }

    /* Print optimization */
    @media print {
        .no-print {
            display: none;
        }
    }
    """
