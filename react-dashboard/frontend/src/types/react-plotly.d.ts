declare module 'react-plotly.js' {
  import type { Component } from 'react';

  interface PlotParams {
    data: Plotly.Data[];
    layout?: Partial<Plotly.Layout>;
    config?: Partial<Plotly.Config>;
    style?: React.CSSProperties;
    className?: string;
    useResizeHandler?: boolean;
    onInitialized?: (figure: Plotly.Figure, graphDiv: HTMLElement) => void;
    onUpdate?: (figure: Plotly.Figure, graphDiv: HTMLElement) => void;
    onPurge?: (figure: Plotly.Figure, graphDiv: HTMLElement) => void;
    onError?: (err: Error) => void;
    onClick?: (event: Plotly.PlotMouseEvent) => void;
    onHover?: (event: Plotly.PlotMouseEvent) => void;
    onUnhover?: (event: Plotly.PlotMouseEvent) => void;
    onSelected?: (event: Plotly.PlotMouseEvent) => void;
    divId?: string;
  }

  class Plot extends Component<PlotParams> {}

  export default Plot;
}

declare namespace Plotly {
  interface PlotMouseEvent {
    points: Array<{
      x?: string | number;
      y?: string | number;
      z?: string | number;
      data: Data;
      pointNumber?: number;
      pointIndex?: number;
      curveNumber?: number;
      id?: string;
      label?: string;
      [key: string]: unknown;
    }>;
    event: MouseEvent;
  }

  interface PlotDimension {
    label?: string;
    values?: number[];
    range?: [number, number];
    tickvals?: number[];
    ticktext?: string[];
    [key: string]: unknown;
  }

  interface Data {
    x?: (string | number | Date | null)[];
    y?: (string | number | Date | null)[];
    z?: (string | number | null)[][] | (string | number | null)[];
    r?: number[];
    theta?: string[];
    type?: string;
    mode?: string;
    name?: string;
    text?: string | string[] | string[][];
    texttemplate?: string;
    textposition?: string;
    textfont?: Partial<Font>;
    hovertemplate?: string;
    marker?: Partial<PlotMarker>;
    line?: Partial<PlotLine>;
    fill?: string;
    fillcolor?: string;
    orientation?: 'h' | 'v';
    showlegend?: boolean;
    nbinsx?: number;
    colorscale?: string | (string | [number, string])[];
    colorbar?: Partial<ColorBar>;
    showscale?: boolean;
    zmin?: number;
    zmax?: number;
    measure?: string[];
    connector?: Record<string, unknown>;
    increasing?: Record<string, unknown>;
    decreasing?: Record<string, unknown>;
    totals?: Record<string, unknown>;
    bargap?: number;
    dimensions?: PlotDimension[];
    hoverinfo?: string;
    customdata?: unknown[];
    xaxis?: string;
    yaxis?: string;
    [key: string]: unknown;
  }

  interface PlotMarker {
    color?: string | number | (string | number | null)[];
    colorscale?: string | (string | [number, string])[];
    reversescale?: boolean;
    showscale?: boolean;
    colorbar?: Partial<ColorBar>;
    size?: number | number[];
    opacity?: number;
    symbol?: string;
    line?: Partial<PlotLine>;
  }

  interface PlotLine {
    color?: string;
    width?: number;
    dash?: string;
  }

  interface ColorBar {
    title?: string | Partial<{ text: string; font: Partial<Font> }>;
    thickness?: number;
    len?: number;
    tickfont?: Partial<Font>;
    tickvals?: number[];
    ticktext?: string[];
  }

  interface Layout {
    title?: string | Partial<TitleOptions>;
    paper_bgcolor?: string;
    plot_bgcolor?: string;
    font?: Partial<Font>;
    xaxis?: Partial<LayoutAxis>;
    yaxis?: Partial<LayoutAxis>;
    xaxis2?: Partial<LayoutAxis>;
    yaxis2?: Partial<LayoutAxis>;
    margin?: Partial<Margin>;
    height?: number;
    width?: number;
    autosize?: boolean;
    showlegend?: boolean;
    legend?: Partial<Legend>;
    hovermode?: string | boolean;
    barmode?: string;
    bargap?: number;
    polar?: Partial<PolarOptions>;
    shapes?: Array<Partial<Shape>>;
    annotations?: Array<Partial<Annotation>>;
    transition?: {
      duration?: number;
      easing?: string;
    };
    treemapcolorway?: string[];
    [key: string]: unknown;
  }

  interface Annotation {
    text?: string;
    x?: number | string;
    y?: number | string;
    xref?: string;
    yref?: string;
    showarrow?: boolean;
    arrowhead?: number;
    ax?: number;
    ay?: number;
    font?: Partial<Font>;
    bgcolor?: string;
    bordercolor?: string;
    borderwidth?: number;
    borderpad?: number;
    align?: string;
  }

  interface Shape {
    type: string;
    x0: number | string;
    y0: number | string;
    x1: number | string;
    y1: number | string;
    xref?: string;
    yref?: string;
    line?: Partial<PlotLine>;
    fillcolor?: string;
    opacity?: number;
    layer?: string;
  }

  interface TitleOptions {
    text?: string;
    font?: Partial<Font>;
    x?: number;
    y?: number;
    xref?: 'container' | 'paper';
    yref?: 'container' | 'paper';
    xanchor?: 'auto' | 'left' | 'center' | 'right';
    yanchor?: 'auto' | 'top' | 'middle' | 'bottom';
    pad?: Partial<Margin>;
    /** Axis titles only: gap in px between the tick labels and the title. */
    standoff?: number;
  }

  interface Font {
    color?: string;
    size?: number;
    family?: string;
  }

  interface LayoutAxis {
    title?: string | Partial<TitleOptions>;
    type?: string;
    categoryorder?: string;
    categoryarray?: (string | number)[];
    rangemode?: string;
    gridcolor?: string;
    linecolor?: string;
    range?: [number, number];
    domain?: [number, number];
    zeroline?: boolean;
    zerolinecolor?: string;
    zerolinewidth?: number;
    showgrid?: boolean;
    showticklabels?: boolean;
    tickmode?: string;
    tickvals?: (number | string)[];
    ticktext?: string[];
    tickangle?: number;
    tickfont?: Partial<Font>;
    side?: string;
    automargin?: boolean;
    dtick?: number | string;
    direction?: string;
    visible?: boolean;
    overlaying?: string;
  }

  interface Margin {
    l?: number;
    r?: number;
    t?: number;
    b?: number;
  }

  interface Legend {
    orientation?: 'h' | 'v';
    x?: number;
    y?: number;
    xref?: 'paper' | 'container';
    yref?: 'paper' | 'container';
    xanchor?: string;
    yanchor?: string;
    font?: Partial<Font>;
    bgcolor?: string;
    bordercolor?: string;
    borderwidth?: number;
  }

  interface PolarOptions {
    bgcolor?: string;
    radialaxis?: Partial<LayoutAxis>;
    angularaxis?: Partial<LayoutAxis>;
  }

  interface Config {
    staticPlot?: boolean;
    displayModeBar?: boolean;
    displaylogo?: boolean;
    responsive?: boolean;
    modeBarButtonsToRemove?: string[];
    toImageButtonOptions?: {
      format?: string;
      filename?: string;
      width?: number;
      height?: number;
      scale?: number;
    };
  }

  interface Figure {
    data: Data[];
    layout: Layout;
  }
}
