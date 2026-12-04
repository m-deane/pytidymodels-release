/**
 * Exploratory profile of the active dataset: column summary, missingness,
 * a selectable histogram, correlation heatmap and VIF table, all over every
 * row of the file.
 *
 * On a phone (under 640px) the column profile starts collapsed behind a
 * Show button, so the method catalogue and Run are not 1,300px further down;
 * the row and column counts and any warnings stay in view.
 *
 * Each chart measures its own width and shortens long column names to fit
 * (hover keeps the full name). Its height is set on the plot element as well
 * as in the layout, so a window resize cannot collapse it to 0.
 */

import { useMemo, useState } from 'react';
import { SafePlot } from '../../components/charts/SafePlot';
import type { ColumnEda } from '../../api/featureSelection';
import { useContainerWidth } from '../../hooks/useContainerWidth';
import { useFeatureSelectionStore } from './featureSelectionStore';
import { CorrelationHeatmap } from '../../components/charts/FeatureCharts';
import {
  barPlotWidth,
  correlationPairs,
  fitAxisLabels,
  fitAxisTitle,
  fitCorrelationHeatmap,
  labelCharBudget,
} from './helpers';

const PLOT_CONFIG = { displayModeBar: false, responsive: true } as const;

/** Widths below this start with the column profile collapsed. */
const PHONE_QUERY = '(max-width: 639px)';

function startsCollapsed(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false;
  return window.matchMedia(PHONE_QUERY).matches;
}

const TOGGLE_CLASS =
  'shell-hit inline-flex items-center rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-3 py-1 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)]';

function fmt(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '-';
  if (Math.abs(value) >= 1e6 || (Math.abs(value) > 0 && Math.abs(value) < 1e-3)) {
    return value.toExponential(2);
  }
  return value.toFixed(digits).replace(/\.?0+$/, '') || '0';
}

const ROLE_STYLE: Record<ColumnEda['role'], string> = {
  numeric: 'text-[var(--accent-text)]',
  categorical: 'text-[var(--info-text)]',
  datetime: 'text-[var(--warning-text)]',
  other: 'text-[var(--text-muted)]',
};

function MissingnessChart({ columns }: { columns: ColumnEda[] }) {
  const { ref, width } = useContainerWidth<HTMLDivElement>();
  const rows = columns.filter((c) => c.n_missing > 0);
  // Reversed so the first column in the table sits at the top of the chart.
  const ordered = [...rows].reverse();
  const labels = fitAxisLabels(
    ordered.map((c) => c.name),
    labelCharBudget(width, 0.45),
  );
  const height = Math.max(160, rows.length * 22 + 60);
  return (
    <div ref={ref} className="min-w-0" data-testid="fs-missingness-chart">
      {rows.length === 0 ? (
        <p className="text-sm text-[var(--text-muted)]">No missing values in any column.</p>
      ) : (
        <SafePlot
          data={[
            {
              type: 'bar',
              orientation: 'h',
              x: ordered.map((c) => c.pct_missing),
              y: ordered.map((c) => c.name),
              hovertemplate: '%{y}: %{x:.1f}% missing<extra></extra>',
            },
          ]}
          layout={{
            margin: { l: 10, r: 10, t: 10, b: 30 },
            height,
            // automargin grows the bottom margin so the title sits below the tick labels.
            xaxis: {
              title: { text: fitAxisTitle('% missing', barPlotWidth(width, labels.px)) },
              range: [0, 100],
              automargin: true,
            },
            yaxis: { automargin: true, ...labels.axis },
          }}
          config={PLOT_CONFIG}
          style={{ width: '100%', height }}
          useResizeHandler
        />
      )}
    </div>
  );
}

const HISTOGRAM_HEIGHT = 240;

function HistogramChart({ column }: { column: ColumnEda }) {
  const { ref, width } = useContainerWidth<HTMLDivElement>();
  const hist = column.histogram;
  if (!hist || hist.counts.length === 0) {
    return <p className="text-sm text-[var(--text-muted)]">No histogram for this column.</p>;
  }
  const centers = hist.counts.map((_, i) => (hist.edges[i] + hist.edges[i + 1]) / 2);
  const widths = hist.counts.map((_, i) => hist.edges[i + 1] - hist.edges[i]);
  // The count axis takes about 50px (ticks and title); the column name gets the rest.
  const title = fitAxisTitle(column.name, width > 0 ? width - 70 : Infinity);
  return (
    <div ref={ref} className="min-w-0" data-testid="fs-histogram-chart">
      <SafePlot
        data={[
          {
            type: 'bar',
            x: centers,
            y: hist.counts,
            width: widths,
            hovertemplate: 'value ~ %{x:.3g}<br>count %{y}<extra></extra>',
          },
        ]}
        layout={{
          margin: { l: 40, r: 10, t: 10, b: 40 },
          height: HISTOGRAM_HEIGHT,
          xaxis: { title: { text: title } },
          yaxis: { title: { text: 'count' }, automargin: true },
          bargap: 0.05,
        }}
        config={PLOT_CONFIG}
        style={{ width: '100%', height: HISTOGRAM_HEIGHT }}
        useResizeHandler
      />
    </div>
  );
}

function EdaCorrelationHeatmap({
  columns,
  matrix,
}: {
  columns: string[];
  matrix: (number | null)[][];
}) {
  const { ref, width } = useContainerWidth<HTMLDivElement>();
  const pairs = useMemo(() => correlationPairs(columns, matrix), [columns, matrix]);
  const fit = fitCorrelationHeatmap(width, columns);
  return (
    <div ref={ref} className="min-w-0" data-testid="fs-correlation-chart">
      {/* The Data Exploration heatmap: blue is negative, red is positive. */}
      <CorrelationHeatmap
        data={pairs}
        title=""
        height={fit.height}
        showValues={fit.showValues}
        compact={fit.compact}
        showXLabels={fit.showXLabels}
      />
    </div>
  );
}

export function EdaPanel() {
  const eda = useFeatureSelectionStore((s) => s.eda);
  const edaLoading = useFeatureSelectionStore((s) => s.edaLoading);
  const edaError = useFeatureSelectionStore((s) => s.edaError);
  const fileId = useFeatureSelectionStore((s) => s.fileId);

  const numericColumns = useMemo(
    () => (eda ? eda.columns.filter((c) => c.role === 'numeric') : []),
    [eda],
  );
  const [histogramChoice, setHistogramChoice] = useState<string | null>(null);
  const [profileOpen, setProfileOpen] = useState<boolean>(() => !startsCollapsed());
  const activeHistogram =
    numericColumns.find((c) => c.name === histogramChoice) ?? numericColumns[0] ?? null;

  if (!fileId) {
    return (
      <div className="rounded-lg border border-dashed border-[var(--border-primary)] p-6 text-center text-sm text-[var(--text-muted)]">
        Load a dataset to see its profile.
      </div>
    );
  }
  if (edaLoading) {
    return <div className="text-sm text-[var(--text-muted)]">Profiling dataset...</div>;
  }
  if (edaError) {
    return (
      <div className="rounded-lg border border-[var(--destructive)] p-4 text-sm text-[var(--destructive-text)]">
        Profile failed: {edaError}
      </div>
    );
  }
  if (!eda) return null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap gap-4 text-sm text-[var(--text-secondary)]">
        <span>
          <strong className="text-[var(--text-primary)]">{eda.rows.toLocaleString()}</strong> rows
        </span>
        <span>
          <strong className="text-[var(--text-primary)]">{eda.columns.length}</strong> columns
        </span>
        {eda.n_groups != null && (
          <span data-testid="fs-eda-n-groups">
            <strong className="text-[var(--text-primary)]">{eda.n_groups.toLocaleString()}</strong>{' '}
            {eda.n_groups === 1 ? 'group' : 'groups'}
          </span>
        )}
        <span>
          <strong className="text-[var(--text-primary)]">{numericColumns.length}</strong> numeric
        </span>
        <button
          type="button"
          data-testid="fs-eda-toggle"
          aria-expanded={profileOpen}
          aria-controls="fs-eda-profile"
          onClick={() => setProfileOpen((open) => !open)}
          className={TOGGLE_CLASS}
        >
          {profileOpen ? 'Hide column profile' : 'Show column profile'}
        </button>
      </div>

      {eda.warnings.length > 0 && (
        <ul className="space-y-1 rounded-md border border-[var(--warning)] p-3 text-xs text-[var(--warning-text)]">
          {eda.warnings.map((w, i) => (
            <li key={i}>{w}</li>
          ))}
        </ul>
      )}

      {profileOpen && (
      <div id="fs-eda-profile" className="space-y-6">
      <section>
        <h4 className="mb-2 text-sm font-semibold text-[var(--text-primary)]">Columns</h4>
        <div className="overflow-x-auto rounded-lg border border-[var(--border-primary)]">
          <table data-testid="fs-eda-columns" className="min-w-full text-left text-xs">
            <thead className="bg-[var(--bg-tertiary)] text-[var(--text-secondary)]">
              <tr>
                <th className="px-3 py-2 font-medium">Column</th>
                <th className="px-3 py-2 font-medium">Role</th>
                <th className="px-3 py-2 font-medium text-right">Missing</th>
                <th className="px-3 py-2 font-medium text-right">Unique</th>
                <th className="px-3 py-2 font-medium text-right">Mean</th>
                <th className="px-3 py-2 font-medium text-right">Std</th>
                <th className="px-3 py-2 font-medium text-right">Min</th>
                <th className="px-3 py-2 font-medium text-right">Max</th>
                <th className="px-3 py-2 font-medium text-right">Skew</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-primary)] text-[var(--text-secondary)]">
              {eda.columns.map((c) => (
                <tr key={c.name}>
                  <td className="px-3 py-1.5 font-medium text-[var(--text-primary)]">
                    {/* Long names wrap inside 8rem or more, so the table fits a desktop card. */}
                    <span className="inline-block min-w-[8rem] [overflow-wrap:anywhere]">{c.name}</span>
                  </td>
                  <td className={`px-3 py-1.5 ${ROLE_STYLE[c.role]}`}>{c.role}</td>
                  <td className="px-3 py-1.5 text-right">{fmt(c.pct_missing, 1)}%</td>
                  <td className="px-3 py-1.5 text-right">{c.n_unique}</td>
                  <td className="px-3 py-1.5 text-right">{fmt(c.mean)}</td>
                  <td className="px-3 py-1.5 text-right">{fmt(c.std)}</td>
                  <td className="px-3 py-1.5 text-right">{fmt(c.min)}</td>
                  <td className="px-3 py-1.5 text-right">{fmt(c.max)}</td>
                  <td className="px-3 py-1.5 text-right">{fmt(c.skew)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section data-testid="fs-eda-missingness">
        <h4 className="mb-2 text-sm font-semibold text-[var(--text-primary)]">Missingness</h4>
        <MissingnessChart columns={eda.columns} />
      </section>

      {activeHistogram && (
        <section>
          <div className="mb-2 flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
            <h4 className="text-sm font-semibold text-[var(--text-primary)]">Histogram</h4>
            <select
              aria-label="Histogram column"
              className="form-hit min-w-0 max-w-full rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-2 py-1 text-xs text-[var(--text-primary)]"
              value={activeHistogram.name}
              onChange={(e) => setHistogramChoice(e.target.value)}
            >
              {numericColumns.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name}
                </option>
              ))}
            </select>
          </div>
          <HistogramChart column={activeHistogram} />
        </section>
      )}

      {eda.correlation && eda.correlation.columns.length > 1 && (
        <section>
          <h4 className="mb-2 text-sm font-semibold text-[var(--text-primary)]">
            Correlation (numeric columns)
          </h4>
          {eda.n_groups != null && eda.n_groups >= 2 && (
            <p
              role="status"
              data-testid="fs-eda-corr-pooled"
              className="mb-2 rounded-md border border-[var(--warning)] p-2 text-xs text-[var(--warning-text)]"
            >
              Pooled across {eda.n_groups.toLocaleString()} groups: differences in level between groups can hide a
              relationship that holds inside each one. Data Exploration shows the same matrix for one group at a time.
            </p>
          )}
          <EdaCorrelationHeatmap
            columns={eda.correlation.columns}
            matrix={eda.correlation.matrix}
          />
        </section>
      )}

      {eda.vif && eda.vif.length > 0 && (
        <section>
          <h4 className="mb-2 text-sm font-semibold text-[var(--text-primary)]">
            Variance inflation factor
          </h4>
          <div className="overflow-x-auto rounded-lg border border-[var(--border-primary)]">
            <table className="min-w-full text-left text-xs">
              <thead className="bg-[var(--bg-tertiary)] text-[var(--text-secondary)]">
                <tr>
                  <th className="px-3 py-2 font-medium">Column</th>
                  <th className="px-3 py-2 font-medium text-right">VIF</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-primary)] text-[var(--text-secondary)]">
                {[...eda.vif]
                  .sort((a, b) => (b.vif ?? -1) - (a.vif ?? -1))
                  .map((row) => (
                    <tr key={row.name}>
                      <td className="px-3 py-1.5 text-[var(--text-primary)] [overflow-wrap:anywhere]">{row.name}</td>
                      <td
                        className={`px-3 py-1.5 text-right ${
                          row.vif !== null && row.vif > 10 ? 'text-[var(--warning-text)]' : ''
                        }`}
                      >
                        {fmt(row.vif)}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
      </div>
      )}
    </div>
  );
}

export default EdaPanel;
