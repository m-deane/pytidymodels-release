"""
Comparative causal graph visualizations.

Visualizes causal graphs extracted from PCMCI/VARLiNGAM recipe steps
and enables comparison across multiple models.

Usage:
    from py_story.visualizations import plot_causal_graph, compare_causal_graphs

    # Single model
    fig = plot_causal_graph(causal_df, target='sales')
    fig.show()

    # Multi-model comparison
    causal_graphs = {
        'model1': causal_df1,
        'model2': causal_df2
    }
    fig = compare_causal_graphs(causal_graphs, target='sales')
    fig.show()
"""

from typing import TYPE_CHECKING, Dict
import pandas as pd
import numpy as np
import warnings
import plotly.graph_objects as go

if TYPE_CHECKING:
    import networkx as nx


def plot_causal_graph(
    causal_df: pd.DataFrame,
    target: str,
    title: str = "Causal Graph",
    layout: str = "spring",
    node_size: int = 3000,
    edge_width_scale: float = 3.0,
    height: int = 600,
    width: int = 800,
    theme: str = "emerald_dark",
) -> "go.Figure":
    """
    Plot causal graph as network diagram.

    Creates a network visualization showing causal relationships between
    features and the target variable. Edge thickness represents causal strength.

    Parameters
    ----------
    causal_df : pd.DataFrame
        Causal graph DataFrame from CausalAnalyzer
        Must have columns: source, target, causal_strength
    target : str
        Target variable name (highlighted differently)
    title : str
        Plot title
    layout : str
        Network layout ('spring', 'circular', 'hierarchical')
    node_size : int
        Size of nodes
    edge_width_scale : float
        Scale factor for edge widths
    height : int
        Plot height in pixels
    width : int
        Plot width in pixels
    theme : str
        Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
        Default: 'emerald_dark'

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive network diagram

    Examples
    --------
    >>> from py_story.visualizations import plot_causal_graph
    >>> fig = plot_causal_graph(causal_df, target='sales')
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
        import networkx as nx
    except ImportError as e:
        if "plotly" in str(e):
            raise ImportError("Plotly required. Install with: pip install plotly>=5.0.0")
        elif "networkx" in str(e):
            raise ImportError("NetworkX required. Install with: pip install networkx>=3.0")

    # Create directed graph
    G = nx.DiGraph()

    # Add edges from causal_df
    for _, row in causal_df.iterrows():
        source = row["source"]
        target_node = row["target"]
        strength = row.get("causal_strength", 1.0)

        G.add_edge(source, target_node, weight=strength)

    # Compute layout
    if layout == "spring":
        pos = nx.spring_layout(G, k=2, iterations=50)
    elif layout == "circular":
        pos = nx.circular_layout(G)
    elif layout == "hierarchical":
        # Try to create hierarchical layout with target at top
        pos = _hierarchical_layout(G, target)
    else:
        warnings.warn(f"Unknown layout '{layout}'. Using 'spring'.")
        pos = nx.spring_layout(G, k=2, iterations=50)

    # Create edge traces
    edge_traces = []
    for edge in G.edges(data=True):
        source, target_node, data = edge
        x0, y0 = pos[source]
        x1, y1 = pos[target_node]

        weight = data.get("weight", 1.0)
        edge_width = weight * edge_width_scale

        # Create edge trace
        edge_trace = go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            mode="lines",
            line=dict(width=edge_width, color="#888"),
            hoverinfo="none",
            showlegend=False,
        )
        edge_traces.append(edge_trace)

        # Add arrow
        arrow_trace = _create_arrow(x0, y0, x1, y1, weight)
        edge_traces.append(arrow_trace)

    # Create node trace
    node_x = []
    node_y = []
    node_text = []
    node_colors = []
    node_sizes = []

    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)

        # Count incoming and outgoing edges
        in_degree = G.in_degree(node)
        out_degree = G.out_degree(node)

        # Color nodes
        if node == target:
            color = "#e74c3c"  # Red for target
            size = node_size * 1.2
        elif out_degree > 0 and in_degree == 0:
            color = "#3498db"  # Blue for root causes
            size = node_size
        else:
            color = "#95a5a6"  # Gray for intermediates
            size = node_size

        node_colors.append(color)
        node_sizes.append(size)

        # Node hover text
        node_text.append(
            f"<b>{node}</b><br>" f"Incoming: {in_degree}<br>" f"Outgoing: {out_degree}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[node for node in G.nodes()],
        textposition="top center",
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(color=node_colors, size=node_sizes, line=dict(width=2, color="white")),
        textfont=dict(size=10, color="#2c3e50"),
        showlegend=False,
    )

    # Create figure
    fig = go.Figure(data=edge_traces + [node_trace])

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50"), x=0.5, xanchor="center"),
        showlegend=False,
        hovermode="closest",
        height=height,
        width=width,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="white",
        paper_bgcolor="#F8F9FA",
    )

    # Apply theme
    from py_story.visualizations.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def compare_causal_graphs(
    causal_graphs: Dict[str, pd.DataFrame],
    target: str,
    title: str = "Causal Graph Comparison",
    height: int = 400,
    width: int = 1400,
    theme: str = "emerald_dark",
) -> "go.Figure":
    """
    Compare causal graphs across multiple models.

    Creates side-by-side network diagrams showing how different models
    discover different causal structures. Helps identify robust causal
    relationships (present in multiple models).

    Parameters
    ----------
    causal_graphs : dict
        Mapping of model_id → causal_df
    target : str
        Target variable name
    title : str
        Plot title
    height : int
        Plot height per subplot
    width : int
        Total plot width
    theme : str
        Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
        Default: 'emerald_dark'

    Returns
    -------
    plotly.graph_objects.Figure
        Multi-panel causal graph comparison

    Examples
    --------
    >>> causal_graphs = {
    ...     'linear_reg': causal_df1,
    ...     'rand_forest': causal_df2
    ... }
    >>> fig = compare_causal_graphs(causal_graphs, target='sales')
    >>> fig.show()
    """
    try:
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError("Plotly required. Install with: pip install plotly>=5.0.0")

    n_models = len(causal_graphs)
    ncols = min(3, n_models)
    nrows = (n_models + ncols - 1) // ncols

    # Create subplots
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=list(causal_graphs.keys()),
        specs=[[{"type": "scatter"}] * ncols for _ in range(nrows)],
        vertical_spacing=0.15,
        horizontal_spacing=0.10,
    )

    # Plot each causal graph
    for idx, (model_id, causal_df) in enumerate(causal_graphs.items()):
        row = (idx // ncols) + 1
        col = (idx % ncols) + 1

        # Create individual plot
        single_fig = plot_causal_graph(
            causal_df, target=target, title="", height=height, width=width // ncols, theme=theme
        )

        # Add traces to subplot
        for trace in single_fig.data:
            fig.add_trace(trace, row=row, col=col)

        # Update axes
        fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, row=row, col=col)
        fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, row=row, col=col)

    # Update layout
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50"), x=0.5, xanchor="center"),
        showlegend=False,
        height=height * nrows,
        width=width,
        plot_bgcolor="white",
        paper_bgcolor="#F8F9FA",
    )

    # Apply theme
    from py_story.visualizations.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def identify_robust_causal_edges(
    causal_graphs: Dict[str, pd.DataFrame], min_models: int = 2
) -> pd.DataFrame:
    """
    Identify causal edges present in multiple models.

    Robust causal relationships appear across different modeling approaches,
    suggesting they are not model-specific artifacts.

    Parameters
    ----------
    causal_graphs : dict
        Mapping of model_id → causal_df
    min_models : int
        Minimum number of models an edge must appear in

    Returns
    -------
    pd.DataFrame
        Robust causal edges with columns:
        - source: Source variable
        - target: Target variable
        - n_models: Number of models with this edge
        - avg_strength: Average causal strength across models
        - std_strength: Standard deviation of strength
        - models: List of model IDs with this edge

    Examples
    --------
    >>> robust_edges = identify_robust_causal_edges(causal_graphs, min_models=2)
    >>> print(robust_edges.sort_values('n_models', ascending=False))
    """
    # Collect all edges
    edge_counts = {}

    for model_id, causal_df in causal_graphs.items():
        for _, row in causal_df.iterrows():
            edge = (row["source"], row["target"])
            strength = row.get("causal_strength", 1.0)

            if edge not in edge_counts:
                edge_counts[edge] = {"models": [], "strengths": []}

            edge_counts[edge]["models"].append(model_id)
            edge_counts[edge]["strengths"].append(strength)

    # Filter to robust edges
    robust_edges = []

    for edge, data in edge_counts.items():
        n_models = len(data["models"])

        if n_models >= min_models:
            robust_edges.append(
                {
                    "source": edge[0],
                    "target": edge[1],
                    "n_models": n_models,
                    "avg_strength": np.mean(data["strengths"]),
                    "std_strength": np.std(data["strengths"]),
                    "models": ", ".join(data["models"]),
                }
            )

    robust_df = pd.DataFrame(robust_edges)

    if len(robust_df) == 0:
        return pd.DataFrame(
            columns=["source", "target", "n_models", "avg_strength", "std_strength", "models"]
        )

    # Sort by n_models, then avg_strength
    robust_df = robust_df.sort_values(["n_models", "avg_strength"], ascending=[False, False])
    robust_df = robust_df.reset_index(drop=True)

    return robust_df


def _hierarchical_layout(G: "nx.DiGraph", target: str) -> Dict:
    """
    Create hierarchical layout with target at top.

    Parameters
    ----------
    G : networkx.DiGraph
        Directed graph
    target : str
        Target variable (top level)

    Returns
    -------
    dict
        Node positions {node: (x, y)}
    """
    try:
        pass
    except ImportError:
        raise ImportError("NetworkX required")

    # Try to create layers
    layers = {}

    # Target at top (layer 0)
    layers[0] = [target]

    # Nodes that point to target (layer 1)
    layer_1 = [node for node in G.nodes() if node != target and G.has_edge(node, target)]
    if layer_1:
        layers[1] = layer_1

    # Nodes that point to layer 1 (layer 2)
    layer_2 = [
        node
        for node in G.nodes()
        if node not in layers.get(0, [])
        and node not in layers.get(1, [])
        and any(G.has_edge(node, n) for n in layers.get(1, []))
    ]
    if layer_2:
        layers[2] = layer_2

    # Remaining nodes (layer 3)
    all_layered = set()
    for layer_nodes in layers.values():
        all_layered.update(layer_nodes)

    layer_3 = [node for node in G.nodes() if node not in all_layered]
    if layer_3:
        layers[3] = layer_3

    # Compute positions
    pos = {}
    max_layer = max(layers.keys())

    for layer_idx, nodes in layers.items():
        y = 1.0 - (layer_idx / (max_layer + 1))  # Top to bottom
        n_nodes = len(nodes)

        for i, node in enumerate(nodes):
            x = (i + 1) / (n_nodes + 1)  # Distribute evenly
            pos[node] = (x, y)

    return pos


def _create_arrow(x0: float, y0: float, x1: float, y1: float, weight: float) -> "go.Scatter":
    """
    Create arrow annotation for directed edge.

    Parameters
    ----------
    x0, y0 : float
        Start coordinates
    x1, y1 : float
        End coordinates
    weight : float
        Edge weight

    Returns
    -------
    plotly.graph_objects.Scatter
        Arrow trace
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("Plotly required")

    # Compute arrow position (80% along edge)
    arrow_frac = 0.8
    ax = x0 + arrow_frac * (x1 - x0)
    ay = y0 + arrow_frac * (y1 - y0)

    # Compute arrow direction
    dx = x1 - x0
    dy = y1 - y0
    length = np.sqrt(dx**2 + dy**2)

    if length == 0:
        return go.Scatter(x=[], y=[], mode="markers", showlegend=False)

    # Normalize
    dx = dx / length
    dy = dy / length

    # Arrow size based on weight
    arrow_size = 10 + weight * 5

    # Create arrowhead (simple triangle)
    arrow_trace = go.Scatter(
        x=[ax],
        y=[ay],
        mode="markers",
        marker=dict(
            symbol="triangle-up",
            size=arrow_size,
            color="#888",
            angle=np.degrees(np.arctan2(dy, dx)) - 90,
        ),
        hoverinfo="none",
        showlegend=False,
    )

    return arrow_trace
