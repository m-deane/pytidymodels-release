/**
 * Builds the HTML file of the report on screen and hands it to the browser.
 *
 * The file is made in the browser from the report's own tiles, so it needs no
 * stored run: an imported result exports the same way.
 */

import {
  buildReportHtml,
  captureReportSections,
  readThemeTokens,
  reportFileName,
  type ChartImager,
  type TileDescriptor,
} from './reportHtml';

interface PlotlyImager {
  toImage: (element: HTMLElement, options: Record<string, unknown>) => Promise<string>;
}

/** Each chart as an SVG image, drawn by the chart library that drew it on the page. */
export async function plotlyChartImager(): Promise<ChartImager> {
  let lib = (window as unknown as { Plotly?: PlotlyImager }).Plotly;
  if (!lib) {
    const mod = (await import('plotly.js')) as unknown as { default?: PlotlyImager } & PlotlyImager;
    lib = mod.default ?? mod;
  }
  const plotly = lib;
  return (chart) => {
    const box = chart.getBoundingClientRect();
    return plotly.toImage(chart, {
      format: 'svg',
      width: Math.max(320, Math.round(box.width)),
      height: Math.max(220, Math.round(box.height)),
    });
  };
}

export interface ReportExportRequest {
  title: string;
  run: string | null;
  scope: string | null;
  tiles: TileDescriptor[];
  root?: ParentNode;
  now?: Date;
  imageOf?: ChartImager;
}

export interface ReportExportFile {
  fileName: string;
  html: string;
  /** Charts that could not be drawn as images; the file says so in their place. */
  chartsMissing: number;
}

export async function buildReportExport(request: ReportExportRequest): Promise<ReportExportFile> {
  const root = request.root ?? document;
  const now = request.now ?? new Date();
  const imageOf = request.imageOf ?? (await plotlyChartImager());
  const sections = await captureReportSections(root, request.tiles, imageOf);
  const page = document.documentElement;
  const html = buildReportHtml({
    title: request.title,
    run: request.run,
    scope: request.scope,
    generatedAt: now,
    // The dashboard is dark unless the page says light.
    theme: page.getAttribute('data-theme') === 'light' ? 'light' : 'dark',
    tokens: readThemeTokens(page),
    sections,
  });
  const chartsMissing = sections.reduce(
    (n, section) => n + section.blocks.filter((block) => block.type === 'chart_missing').length,
    0,
  );
  return { fileName: reportFileName(request.title, now), html, chartsMissing };
}

export function downloadReportFile(file: ReportExportFile): void {
  const url = URL.createObjectURL(new Blob([file.html], { type: 'text/html;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = file.fileName;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
