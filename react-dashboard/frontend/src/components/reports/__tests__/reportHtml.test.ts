/**
 * The HTML export is the report on screen: its tiles, in its order, read from
 * the page and written into one file with every piece of text escaped.
 */
import { describe, expect, it } from 'vitest';
import {
  buildReportHtml,
  captureReportSections,
  reportFileName,
  tileBlocks,
  type ReportDocument,
  type ReportSection,
} from '../reportHtml';

const IMAGE = 'data:image/svg+xml,%3Csvg%3E%3C/svg%3E';

function page(html: string): HTMLElement {
  const root = document.createElement('div');
  root.innerHTML = html;
  return root;
}

function doc(sections: ReportSection[], over: Partial<ReportDocument> = {}): ReportDocument {
  return {
    title: 'Executive Summary',
    run: 'Baseline linear · preem.csv · 3 Dec 2026, 10:15',
    scope: null,
    generatedAt: new Date(2026, 11, 3, 10, 30),
    theme: 'light',
    tokens: {},
    sections,
    ...over,
  };
}

describe('tileBlocks', () => {
  it('reads text, a table and a chart in the order they appear', () => {
    const content = page(`
      <div><p>Best model</p><p>linear_reg</p></div>
      <figure role="group" aria-label="Forecast vs Actuals"><div class="js-plotly-plot"><svg><text>axis</text></svg></div>
        <span class="sr-only">hidden summary</span></figure>
      <table><thead><tr><th>Model</th><th>RMSE</th></tr></thead>
        <tbody><tr><td>linear_reg</td><td>12.40</td></tr><tr><td>arima</td><td>15.02</td></tr></tbody></table>
      <p>Lower is better.</p>`);
    const blocks = tileBlocks(content);
    expect(blocks.map((b) => b.type)).toEqual(['text', 'chart_pending', 'table', 'text']);
    expect(blocks[0]).toEqual({ type: 'text', lines: ['Best model', 'linear_reg'] });
    expect(blocks[1]).toMatchObject({ alt: 'Forecast vs Actuals' });
    expect(blocks[2]).toEqual({
      type: 'table',
      columns: ['Model', 'RMSE'],
      rows: [
        ['linear_reg', '12.40'],
        ['arima', '15.02'],
      ],
    });
    expect(JSON.stringify(blocks)).not.toMatch(/hidden summary|axis/);
  });

  it('leaves out controls and options that are off, and keeps what is chosen', () => {
    const content = page(`
      <button>Remove tile</button>
      <label><input type="checkbox" checked> Algeria</label>
      <label><input type="checkbox"> Denmark</label>
      <div>Split <select><option>train</option><option selected>test</option></select></div>
      <span aria-hidden="true">decoration</span>
      <h4>Notes</h4><textarea>Reviewed with the desk.</textarea>`);
    const blocks = tileBlocks(content);
    const text = JSON.stringify(blocks);
    expect(text).toContain('Algeria');
    expect(text).toContain('Split test');
    expect(text).toContain('Reviewed with the desk.');
    expect(text).not.toMatch(/Denmark|Remove tile|decoration|train/);
    expect(blocks).toContainEqual({ type: 'heading', text: 'Notes' });
  });
});

describe('captureReportSections', () => {
  const root = page(`
    <div data-report-tile="b"><header>Title B</header><div data-report-tile-content><p>second</p></div></div>
    <div data-report-tile="a"><div data-report-tile-content>
      <p>first</p><div class="js-plotly-plot" id="ok"></div><div class="js-plotly-plot" id="bad"></div></div></div>`);
  const tiles = [
    { id: 'a', title: 'Tile A', type: 'chart', size: 'large' as const },
    { id: 'b', title: 'Tile B', type: 'text', size: 'small' as const },
    { id: 'gone', title: 'Tile C', type: 'table', size: 'full' as const },
  ];

  it('gives one section per tile in the report order, whatever the page order', async () => {
    const sections = await captureReportSections(root, tiles, async (chart) => {
      if (chart.id === 'bad') throw new Error('cannot draw');
      return IMAGE;
    });
    expect(sections.map((s) => s.title)).toEqual(['Tile A', 'Tile B', 'Tile C']);
    expect(sections[0].blocks).toEqual([
      { type: 'text', lines: ['first'] },
      { type: 'chart', src: IMAGE, alt: 'Chart' },
      { type: 'chart_missing', alt: 'Chart' },
    ]);
    expect(sections[1].blocks).toEqual([{ type: 'text', lines: ['second'] }]);
    expect(sections[2].blocks).toEqual([]);
  });
});

describe('buildReportHtml', () => {
  const sections: ReportSection[] = [
    { id: '1', title: 'Best Model', kind: 'metric_card', size: 'small', blocks: [{ type: 'text', lines: ['linear_reg', 'Test RMSE 12.40'] }] },
    { id: '2', title: 'Forecast', kind: 'scenario', size: 'large', blocks: [{ type: 'chart', src: IMAGE, alt: 'Forecast of refinery_kbd' }] },
    {
      id: '3',
      title: 'Comparison',
      kind: 'table',
      size: 'full',
      blocks: [{ type: 'table', columns: ['Model', 'RMSE'], rows: [['linear_reg', '12.40']] }],
    },
    { id: '4', title: 'Empty', kind: 'chart', size: 'medium', blocks: [] },
  ];

  it('writes the tiles under their titles in the given order, with the run and tile count', () => {
    const html = buildReportHtml(doc(sections, { scope: 'Group: Denmark' }));
    const at = (text: string) => html.indexOf(text);
    expect(at('<h1>Executive Summary</h1>')).toBeGreaterThan(0);
    expect(at('<h2>Best Model</h2>')).toBeLessThan(at('<h2>Forecast</h2>'));
    expect(at('<h2>Forecast</h2>')).toBeLessThan(at('<h2>Comparison</h2>'));
    expect(at('<h2>Comparison</h2>')).toBeLessThan(at('<h2>Empty</h2>'));
    expect(html).toContain('Run: Baseline linear · preem.csv · 3 Dec 2026, 10:15');
    expect(html).toContain('Group: Denmark');
    expect(html).toContain('4 tiles');
    expect(html).toContain('<p class="lead">linear_reg</p>');
    expect(html).toContain(`<img src="${IMAGE}" alt="Forecast of refinery_kbd">`);
    expect(html).toContain('<th scope="col">RMSE</th>');
    expect(html).toContain('<td>12.40</td>');
    expect(html).toContain('This tile has nothing to show.');
  });

  it('escapes every piece of text and refuses an image that is not inline', () => {
    const html = buildReportHtml(
      doc(
        [
          {
            id: 'x',
            title: '<script>alert(1)</script>',
            kind: 'text"><script>',
            size: 'small',
            blocks: [
              { type: 'text', lines: ['a < b & "c"'] },
              { type: 'table', columns: ['<b>h</b>'], rows: [['<img src=x onerror=1>']] },
              { type: 'chart', src: 'https://example.com/x.png', alt: 'Remote' },
              { type: 'chart', src: 'javascript:alert(1)', alt: 'Script' },
            ],
          },
        ],
        { title: 'T </title><script>', run: '<i>run</i>' },
      ),
    );
    expect(html).not.toMatch(/<script>|<img src=x|<i>run|<b>h/);
    expect(html).not.toMatch(/example\.com|javascript:/);
    expect(html).toContain('a &lt; b &amp; &quot;c&quot;');
    expect(html).toContain('Remote (the chart could not be captured)');
  });

  it('uses the dashboard colours it was given and system colours otherwise', () => {
    const html = buildReportHtml(
      doc(sections, {
        theme: 'dark',
        tokens: { '--bg-primary': ' rgb(10, 20, 30) ', '--text-primary': 'red;}</style><script>' },
      }),
    );
    expect(html).toContain('<html lang="en" data-theme="dark">');
    expect(html).toContain('--bg-primary:rgb(10, 20, 30)');
    expect(html).toContain('--text-primary:CanvasText');
    expect(html).toContain('--border-primary:GrayText');
    expect(html).not.toContain('</style><script>');
  });
});

describe('reportFileName', () => {
  it('is the title in lower case with dashes and the day', () => {
    expect(reportFileName('Executive Summary', new Date(2026, 11, 3))).toBe('executive-summary-2026-12-03.html');
    expect(reportFileName('../../etc/passwd', new Date(2026, 0, 9))).toBe('etc-passwd-2026-01-09.html');
    expect(reportFileName('???', new Date(2026, 0, 9))).toBe('report-2026-01-09.html');
  });
});
