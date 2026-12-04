"""Visualization configuration, color schemes, and styling utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from py_signals.exceptions import ConfigurationError

if TYPE_CHECKING:

    # Union return type for all public plot functions.
    # Quoted so the literal string is used at runtime (no hard import).
    PlotFigure = "matplotlib.figure.Figure | plotly.graph_objects.Figure"
else:
    # At runtime PlotFigure is just an alias for Any; callers should use
    # ``from py_signals.visualization.config import PlotFigure`` only
    # inside ``TYPE_CHECKING`` blocks or quoted annotations.
    PlotFigure = Any

# =============================================================================
# Color Schemes
# =============================================================================

# Divergence colormap: Red = negative, Blue = positive, White = zero
DIVERGENCE_CMAP = "RdBu_r"

# Horizon palette: Darker = closer to settlement
HORIZON_PALETTE: dict[int, str] = {
    1: "#1a1a2e",  # Darkest (M+1, closest to settlement)
    2: "#16213e",
    3: "#0f3460",
    4: "#4a69bd",
    5: "#6a89cc",
    6: "#b8c5d6",  # Lightest (M+6, furthest from settlement)
    7: "#d4dce8",
    8: "#e8ecf2",
    9: "#f0f3f7",
    10: "#f7f9fb",
    11: "#fafbfc",
    12: "#fdfdfe",
}

# Outcome colors for cohort visualization
OUTCOME_COLORS: dict[str, str] = {
    "converged": "#2ecc71",  # Green - divergence compressed
    "diverged": "#e74c3c",  # Red - divergence expanded
    "in_progress": "#f39c12",  # Orange - not yet settled
    "neutral": "#95a5a6",  # Gray - no clear pattern
}

# Direction colors
DIRECTION_COLORS: dict[str, str] = {
    "long": "#3498db",  # Blue - fundamental > forward
    "short": "#e74c3c",  # Red - fundamental < forward
    "neutral": "#95a5a6",  # Gray
}

# Confidence band alphas
CONFIDENCE_BAND_ALPHA: dict[tuple[float, float], float] = {
    (5, 95): 0.10,
    (10, 90): 0.15,
    (25, 75): 0.25,
    (1, 99): 0.05,
}

# Signal strength colors
SIGNAL_STRENGTH_COLORS: dict[str, str] = {
    "strong_long": "#1a5276",  # Dark blue
    "moderate_long": "#3498db",  # Medium blue
    "weak_long": "#85c1e9",  # Light blue
    "neutral": "#bdc3c7",  # Gray
    "weak_short": "#f1948a",  # Light red
    "moderate_short": "#e74c3c",  # Medium red
    "strong_short": "#922b21",  # Dark red
}


# =============================================================================
# Plot Configuration
# =============================================================================


@dataclass
class PlotConfig:
    """
    Global plotting configuration.

    Attributes
    ----------
    default_backend : str
        Default plotting backend ("matplotlib" or "plotly")
    default_figsize : tuple[float, float]
        Default figure size in inches
    default_dpi : int
        Default DPI for rasterized output
    style : str
        Matplotlib style to apply
    font_family : str
        Font family for text
    title_fontsize : int
        Font size for titles
    label_fontsize : int
        Font size for axis labels
    tick_fontsize : int
        Font size for tick labels
    legend_fontsize : int
        Font size for legend
    line_width : float
        Default line width
    marker_size : float
        Default marker size
    grid_alpha : float
        Grid line transparency
    """

    default_backend: str = "matplotlib"
    default_figsize: tuple[float, float] = (10, 6)
    default_dpi: int = 100
    style: str = "seaborn-v0_8-whitegrid"
    font_family: str = "sans-serif"
    title_fontsize: int = 14
    label_fontsize: int = 12
    tick_fontsize: int = 10
    legend_fontsize: int = 10
    line_width: float = 1.5
    marker_size: float = 6.0
    grid_alpha: float = 0.3

    # Interactive options (plotly)
    hover_template: str = field(
        default=(
            "<b>Date</b>: %{x}<br>"
            "<b>Divergence</b>: $%{y:.2f}<br>"
            "<b>Horizon</b>: M+%{customdata[0]}<br>"
            "<extra></extra>"
        )
    )


# Global config instance
_config = PlotConfig()


def get_config() -> PlotConfig:
    """Get the current plot configuration."""
    return _config


def set_config(**kwargs: Any) -> None:
    """
    Update plot configuration.

    Parameters
    ----------
    **kwargs
        Configuration parameters to update. Valid keys are
        attributes of PlotConfig.

    Examples
    --------
    >>> set_config(default_backend="plotly", default_figsize=(12, 8))
    """
    global _config
    for key, value in kwargs.items():
        if hasattr(_config, key):
            setattr(_config, key, value)
        else:
            raise ConfigurationError(f"Unknown config parameter: {key}", parameter=key)


# matplotlib rcParams as they were before the first ``apply_style()`` call,
# so ``reset_config()`` can put them back.
_rc_snapshot: dict[str, Any] | None = None


def reset_config() -> None:
    """Reset configuration to defaults.

    Also restores the matplotlib ``rcParams`` that ``apply_style()`` changed,
    returning them to the values they had before the first styled plot.
    """
    global _config, _rc_snapshot
    _config = PlotConfig()
    if _rc_snapshot is not None:
        try:
            import matplotlib as mpl

            mpl.rcParams.update(_rc_snapshot)
        except ImportError:  # pragma: no cover - snapshot implies matplotlib
            pass
        _rc_snapshot = None


# =============================================================================
# Utility Functions
# =============================================================================


def get_horizon_color(horizon: int) -> str:
    """
    Get color for a specific horizon.

    Parameters
    ----------
    horizon : int
        Relative horizon (1 = M+1, 2 = M+2, etc.)

    Returns
    -------
    str
        Hex color code
    """
    if horizon in HORIZON_PALETTE:
        return HORIZON_PALETTE[horizon]
    # For horizons beyond 12, use the lightest color
    if horizon > 12:
        return HORIZON_PALETTE[12]
    # For horizon 0 or negative, use darkest
    return HORIZON_PALETTE[1]


def get_outcome_color(outcome: str) -> str:
    """
    Get color for a cohort outcome.

    Parameters
    ----------
    outcome : str
        Outcome category: "converged", "diverged", "in_progress", "neutral"

    Returns
    -------
    str
        Hex color code
    """
    return OUTCOME_COLORS.get(outcome, OUTCOME_COLORS["neutral"])


def get_band_alpha(percentiles: tuple[float, float]) -> float:
    """
    Get alpha value for confidence band.

    Parameters
    ----------
    percentiles : tuple[float, float]
        Lower and upper percentile bounds

    Returns
    -------
    float
        Alpha value for the band
    """
    return CONFIDENCE_BAND_ALPHA.get(percentiles, 0.15)


def apply_style() -> None:
    """Apply the configured matplotlib style.

    This changes the global matplotlib ``rcParams`` (style sheet, font and line
    settings). The values from before the first call are remembered, and
    :func:`reset_config` restores them.
    """
    global _rc_snapshot
    try:
        import matplotlib.pyplot as plt

        if _rc_snapshot is None:
            _rc_snapshot = dict(plt.rcParams)
        config = get_config()
        try:
            plt.style.use(config.style)
        except OSError:
            # Fallback if style not available
            plt.style.use(
                "seaborn-v0_8-whitegrid" if "seaborn" in config.style else "default"
            )

        # Apply font settings
        plt.rcParams["font.family"] = config.font_family
        plt.rcParams["axes.titlesize"] = config.title_fontsize
        plt.rcParams["axes.labelsize"] = config.label_fontsize
        plt.rcParams["xtick.labelsize"] = config.tick_fontsize
        plt.rcParams["ytick.labelsize"] = config.tick_fontsize
        plt.rcParams["legend.fontsize"] = config.legend_fontsize
        plt.rcParams["lines.linewidth"] = config.line_width
        plt.rcParams["lines.markersize"] = config.marker_size
        plt.rcParams["grid.alpha"] = config.grid_alpha
    except ImportError:
        pass  # matplotlib not installed


def check_backend(backend: str) -> str:
    """
    Validate and return the backend to use.

    Parameters
    ----------
    backend : str or None
        Requested backend, or None to use default

    Returns
    -------
    str
        Validated backend name

    Raises
    ------
    ValueError
        If backend is not supported
    ImportError
        If backend library is not installed
    """
    if backend is None:
        backend = get_config().default_backend

    valid_backends = {"matplotlib", "plotly"}
    if backend not in valid_backends:
        raise ConfigurationError(
            "Backend must be one of "
            f"{', '.join(sorted(valid_backends))}, got: {backend}",
            parameter="backend",
        )

    # Check if backend is available
    if backend == "matplotlib":
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            raise ImportError(
                "matplotlib is required for this backend. "
                "Install it with: pip install matplotlib"
            ) from None
    elif backend == "plotly":
        try:
            import plotly  # noqa: F401
        except ImportError:
            raise ImportError(
                "plotly is required for this backend. "
                "Install it with: pip install plotly"
            ) from None

    return backend


def create_figure(
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
    nrows: int = 1,
    ncols: int = 1,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """
    Create a figure with the specified backend.

    Parameters
    ----------
    figsize : tuple[float, float], optional
        Figure size. Uses default if not specified.
    backend : str, optional
        Backend to use. Uses default if not specified.
    nrows : int, default 1
        Number of subplot rows
    ncols : int, default 1
        Number of subplot columns
    **kwargs
        Additional arguments passed to figure creation

    Returns
    -------
    tuple[Figure, Axes or list[Axes]]
        Figure and axes objects
    """
    backend = check_backend(backend)
    config = get_config()

    if figsize is None:
        figsize = config.default_figsize

    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        apply_style()
        fig, ax = plt.subplots(nrows, ncols, figsize=figsize, **kwargs)
        return fig, ax

    elif backend == "plotly":
        from plotly.subplots import make_subplots

        # Convert figsize to plotly dimensions (rough approximation)
        width = int(figsize[0] * 80)
        height = int(figsize[1] * 80)

        fig = make_subplots(rows=nrows, cols=ncols, **kwargs)
        fig.update_layout(width=width, height=height)
        return fig, fig  # plotly uses same object for fig and "axes"

    raise ConfigurationError(f"Unknown backend: {backend}", parameter="backend")
