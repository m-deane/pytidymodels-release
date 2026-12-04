/**
 * The HTML export of a report: one self-contained file holding the report's
 * own tiles, in the report's order, under their own titles.
 *
 * `captureReportSections` reads each tile from the page as it is shown (so a
 * filter, a group selection or an edited tile is exported as seen): text,
 * tables, and each chart as an image. `buildReportHtml` turns those sections
 * into the file. Every piece of text is escaped; nothing from the page is
 * copied in as markup.
 */

export type ReportBlock =
  | { type: 'text'; lines: string[] }
  | { type: 'heading'; text: string }
  | { type: 'table'; columns: string[]; rows: string[][] }
  | { type: 'chart'; src: string; alt: string }
  | { type: 'chart_missing'; alt: string };

export interface ReportSection {
  id: string;
  title: string;
  /** The tile's kind, e.g. `metric_card`; used only to style the section. */
  kind: string;
  /** Width of the tile in the report: small tiles sit side by side. */
  size: 'small' | 'medium' | 'large' | 'full';
  blocks: ReportBlock[];
}

export interface ReportDocument {
  title: string;
  /** Which run the report describes, as the dashboard labels it. */
  run: string | null;
  /** Filters in force when the report was exported, in words. */
  scope: string | null;
  generatedAt: Date;
  theme: 'light' | 'dark';
  /** CSS custom properties copied from the dashboard, so the file uses its theme. */
  tokens: Record<string, string>;
  sections: ReportSection[];
}

export function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/** The dashboard's tokens the file uses, each with a system-colour fallback. */
export const REPORT_TOKENS: Record<string, string> = {
  '--bg-primary': 'Canvas',
  '--bg-secondary': 'Canvas',
  '--text-primary': 'CanvasText',
  '--text-secondary': 'CanvasText',
  '--text-muted': 'GrayText',
  '--border-primary': 'GrayText',
  '--accent-text': 'LinkText',
};

/** Only a colour value is written into the file's stylesheet. */
function safeTokenValue(value: string): string | null {
  const trimmed = value.trim();
  return trimmed !== '' && trimmed.length <= 80 && /^[#\w\s(),.%/+-]+$/.test(trimmed) ? trimmed : null;
}

/** The image a chart was captured as: only an inline image is accepted. */
function safeImageSource(src: string): string | null {
  return /^data:image\/(svg\+xml|png)[;,]/.test(src) ? src : null;
}

function blockHtml(block: ReportBlock, kind: string, index: number): string {
  switch (block.type) {
    case 'heading':
      return `<h3>${escapeHtml(block.text)}</h3>`;
    case 'text':
      return block.lines
        .map((line, i) => {
          const lead = kind === 'metric_card' && index === 0 && i === 0;
          return `<p${lead ? ' class="lead"' : ''}>${escapeHtml(line)}</p>`;
        })
        .join('\n');
    case 'table':
      return [
        '<div class="table-wrap"><table>',
        block.columns.length > 0
          ? `<thead><tr>${block.columns.map((c) => `<th scope="col">${escapeHtml(c)}</th>`).join('')}</tr></thead>`
          : '',
        '<tbody>',
        ...block.rows.map((row) => `<tr>${row.map((cell) => `<td>${escapeHtml(cell)}</td>`).join('')}</tr>`),
        '</tbody></table></div>',
      ].join('\n');
    case 'chart': {
      const src = safeImageSource(block.src);
      return src
        ? `<figure><img src="${escapeHtml(src)}" alt="${escapeHtml(block.alt)}"></figure>`
        : `<p class="muted">${escapeHtml(block.alt)} (the chart could not be captured)</p>`;
    }
    case 'chart_missing':
      return `<p class="muted">${escapeHtml(block.alt)} (the chart could not be captured)</p>`;
  }
}

function sectionHtml(section: ReportSection): string {
  const body =
    section.blocks.length > 0
      ? section.blocks.map((block, i) => blockHtml(block, section.kind, i)).join('\n')
      : '<p class="muted">This tile has nothing to show.</p>';
  return [
    `<section class="tile tile-${escapeHtml(section.size)}" data-tile-kind="${escapeHtml(section.kind)}">`,
    `<h2>${escapeHtml(section.title)}</h2>`,
    body,
    '</section>',
  ].join('\n');
}

const STYLES = `
*{box-sizing:border-box}
body{margin:0;padding:24px 16px;background:var(--bg-primary);color:var(--text-primary);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto}
header{margin-bottom:20px}
h1{font-size:22px;margin:0 0 4px}
header p{margin:0;color:var(--text-muted);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
.tile{grid-column:1/-1;border:1px solid var(--border-primary);border-radius:8px;background:var(--bg-secondary);padding:12px 14px;min-width:0;break-inside:avoid}
.tile-small{grid-column:span 1}
.tile-medium{grid-column:span 2}
.tile h2{font-size:13px;margin:0 0 8px;text-transform:uppercase;letter-spacing:.04em;color:var(--text-secondary)}
.tile h3{font-size:15px;margin:10px 0 4px}
.tile p{margin:0 0 4px;overflow-wrap:anywhere}
.tile p.lead{font-size:24px;font-weight:600;color:var(--accent-text)}
.muted{color:var(--text-muted)}
.table-wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--border-primary);vertical-align:top}
th{color:var(--text-muted);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
figure{margin:0}
figure img{display:block;width:100%;height:auto}
@media (max-width:760px){.grid{grid-template-columns:minmax(0,1fr)}.tile-small,.tile-medium{grid-column:1/-1}}
@media print{body{padding:0}.tile{border-color:GrayText}}
`.trim();

export function buildReportHtml(doc: ReportDocument): string {
  const tokens = Object.entries(REPORT_TOKENS)
    .map(([name, fallback]) => `${name}:${safeTokenValue(doc.tokens[name] ?? '') ?? fallback}`)
    .join(';');
  const generated = doc.generatedAt.toLocaleString(undefined, {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
  const count = doc.sections.length;
  const facts = [
    doc.run ? `Run: ${doc.run}` : null,
    doc.scope,
    `${count} tile${count === 1 ? '' : 's'}`,
    `Exported ${generated}`,
  ].filter((fact): fact is string => Boolean(fact));
  return [
    '<!DOCTYPE html>',
    `<html lang="en" data-theme="${doc.theme}">`,
    '<head>',
    '<meta charset="utf-8">',
    '<meta name="viewport" content="width=device-width, initial-scale=1">',
    `<meta name="color-scheme" content="${doc.theme}">`,
    `<title>${escapeHtml(doc.title)}</title>`,
    `<style>:root{color-scheme:${doc.theme};${tokens}}\n${STYLES}</style>`,
    '</head>',
    '<body>',
    '<main>',
    '<header>',
    `<h1>${escapeHtml(doc.title)}</h1>`,
    `<p>${facts.map(escapeHtml).join(' &middot; ')}</p>`,
    '</header>',
    '<div class="grid">',
    ...doc.sections.map(sectionHtml),
    '</div>',
    '</main>',
    '</body>',
    '</html>',
    '',
  ].join('\n');
}

/** A file name for the report: its title in lower case with dashes, and the day. */
export function reportFileName(title: string, at: Date): string {
  const slug = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 60);
  const day = `${at.getFullYear()}-${String(at.getMonth() + 1).padStart(2, '0')}-${String(at.getDate()).padStart(2, '0')}`;
  return `${slug || 'report'}-${day}.html`;
}

// ---------------------------------------------------------------------------
// Reading the tiles from the page
// ---------------------------------------------------------------------------

/** Renders one chart element as an inline image, or rejects. */
export type ChartImager = (chart: HTMLElement) => Promise<string>;

const BLOCK_TAGS = new Set([
  'DIV', 'P', 'LI', 'UL', 'OL', 'DL', 'DT', 'DD', 'SECTION', 'ARTICLE', 'HEADER', 'FOOTER', 'FIGURE', 'FIGCAPTION',
  'BLOCKQUOTE', 'PRE', 'FIELDSET', 'FORM', 'BR', 'HR',
]);
const HEADING_TAGS = new Set(['H1', 'H2', 'H3', 'H4', 'H5', 'H6']);
const SKIPPED_TAGS = new Set(['BUTTON', 'SVG', 'SCRIPT', 'STYLE', 'TEMPLATE', 'CANVAS', 'IFRAME', 'OPTION']);

const tidy = (text: string): string => text.replace(/\s+/g, ' ').trim();

function tableBlock(table: HTMLTableElement): ReportBlock {
  const cells = (row: Element): string[] => Array.from(row.children).map((cell) => tidy(cell.textContent ?? ''));
  const head = table.tHead ? Array.from(table.tHead.rows) : [];
  const columns = head.length > 0 ? cells(head[head.length - 1]) : [];
  const rows = Array.from(table.tBodies).flatMap((body) => Array.from(body.rows).map(cells));
  return { type: 'table', columns, rows };
}

/** A label that wraps an unticked checkbox or radio describes an option that is off. */
function isUntickedOption(element: Element): boolean {
  if (element.tagName !== 'LABEL') return false;
  const box = element.querySelector('input[type="checkbox"], input[type="radio"]') as HTMLInputElement | null;
  return box !== null && !box.checked;
}

/**
 * One tile's content as blocks, in the order it reads on the page. Charts are
 * returned as placeholders holding their element; `captureReportSections`
 * turns them into images.
 */
export function tileBlocks(content: Element): Array<ReportBlock | { type: 'chart_pending'; element: HTMLElement; alt: string }> {
  const blocks: Array<ReportBlock | { type: 'chart_pending'; element: HTMLElement; alt: string }> = [];
  let lines: string[] = [];
  let line = '';
  const endLine = () => {
    const text = tidy(line);
    if (text) lines.push(text);
    line = '';
  };
  const endText = () => {
    endLine();
    if (lines.length > 0) blocks.push({ type: 'text', lines });
    lines = [];
  };

  const walk = (node: Node, chartLabel: string | null): void => {
    if (node.nodeType === 3) {
      line += node.textContent ?? '';
      return;
    }
    if (node.nodeType !== 1) return;
    const element = node as HTMLElement;
    const tag = element.tagName.toUpperCase();
    if (SKIPPED_TAGS.has(tag) || element.getAttribute('aria-hidden') === 'true' || element.hidden) return;
    if (element.classList.contains('sr-only') || isUntickedOption(element)) return;
    if (element.classList.contains('js-plotly-plot')) {
      endText();
      blocks.push({ type: 'chart_pending', element, alt: chartLabel ?? 'Chart' });
      return;
    }
    if (tag === 'TABLE') {
      endText();
      blocks.push(tableBlock(element as HTMLTableElement));
      return;
    }
    if (tag === 'SELECT') {
      const select = element as HTMLSelectElement;
      line += ` ${select.selectedOptions[0]?.textContent ?? ''} `;
      return;
    }
    if (tag === 'INPUT' || tag === 'TEXTAREA') {
      const input = element as HTMLInputElement;
      if (input.type !== 'checkbox' && input.type !== 'radio' && input.type !== 'range') line += ` ${input.value} `;
      return;
    }
    if (HEADING_TAGS.has(tag)) {
      endText();
      const text = tidy(element.textContent ?? '');
      if (text) blocks.push({ type: 'heading', text });
      return;
    }
    const isBlock = BLOCK_TAGS.has(tag);
    if (isBlock) endLine();
    // A chart is named by the figure that holds it.
    const label = element.getAttribute('aria-label') && tag === 'FIGURE' ? element.getAttribute('aria-label') : chartLabel;
    element.childNodes.forEach((child) => walk(child, label));
    if (isBlock) endLine();
  };

  content.childNodes.forEach((child) => walk(child, null));
  endText();
  return blocks;
}

export interface TileDescriptor {
  id: string;
  title: string;
  type: string;
  size: ReportSection['size'];
}

/**
 * The report's sections, read from the page: one per tile, in the report's
 * order. A tile that is not on the page is left out of nothing: it is given a
 * section that says it has nothing to show.
 */
export async function captureReportSections(
  root: ParentNode,
  tiles: TileDescriptor[],
  imageOf: ChartImager,
): Promise<ReportSection[]> {
  const sections: ReportSection[] = [];
  for (const tile of tiles) {
    const element = Array.from(root.querySelectorAll('[data-report-tile]')).find(
      (candidate) => candidate.getAttribute('data-report-tile') === tile.id,
    );
    const content = element?.querySelector('[data-report-tile-content]') ?? null;
    const blocks: ReportBlock[] = [];
    for (const block of content ? tileBlocks(content) : []) {
      if (block.type !== 'chart_pending') {
        blocks.push(block);
        continue;
      }
      try {
        blocks.push({ type: 'chart', src: await imageOf(block.element), alt: block.alt });
      } catch {
        blocks.push({ type: 'chart_missing', alt: block.alt });
      }
    }
    sections.push({ id: tile.id, title: tile.title, kind: tile.type, size: tile.size, blocks });
  }
  return sections;
}

/** The dashboard's values of the tokens the file uses. */
export function readThemeTokens(element: Element): Record<string, string> {
  const computed = getComputedStyle(element);
  const tokens: Record<string, string> = {};
  for (const name of Object.keys(REPORT_TOKENS)) tokens[name] = computed.getPropertyValue(name);
  return tokens;
}
