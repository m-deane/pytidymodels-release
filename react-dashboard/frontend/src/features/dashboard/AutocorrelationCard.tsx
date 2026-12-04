/**
 * Explore page: autocorrelation of one series, and the lead-lag correlation of
 * a predictor with the outcome. One group at a time on a panel, because lags
 * counted across stacked series mix one series' end with the next one's start.
 */
import { useMemo, useState } from 'react';
import { Activity, AlertTriangle } from 'lucide-react';
import { SafePlot as Plot } from '../../components/charts/SafePlot';
import { Card, CardHeader, CardContent } from '../../components/ui/Card';
import { Select } from '../../components/ui/Select';
import {
  getPlotlySemanticColors,
  getPlotlyThemeTokens,
  usePlotlyThemeLayout,
} from '../../components/charts/plotlyTheme';
import { CHART_TEXT_SIZE, cardPlotConfig } from '../../components/charts/plotTheme';
import {
  MIN_AUTOCORRELATION_VALUES,
  leadLagCorrelations,
  leadLagSentence,
  orderedSeries,
  seriesAutocorrelation,
  strongestLag,
  whiteNoiseBand,
} from '../../components/charts/autocorrelation';

type AutocorrelationView = 'acf' | 'leadlag';

const LAG_CHOICES = [12, 24, 36, 52];

export interface AutocorrelationCardProps {
  /** The rows on screen (the page's group filter already applied). */
  rows: Record<string, unknown>[];
  dateColumn: string | null;
  outcomeColumn: string | null;
  numericColumns: string[];
  groupColumn: string | null;
  /** The groups present in `rows`; empty when there is no group column. */
  groups: string[];
}

interface LagBarsProps {
  title: string;
  lags: number[];
  values: (number | null)[];
  band: number;
  xTitle: string;
  testId: string;
}

function LagBars({ title, lags, values, band, xTitle, testId }: LagBarsProps) {
  const { themeKey } = usePlotlyThemeLayout();
  const colors = useMemo(() => {
    const tokens = getPlotlyThemeTokens();
    const semantic = getPlotlySemanticColors();
    return { inside: tokens.textMuted, outside: tokens.accent, band: semantic.neutral };
    // Tokens are read off the live document, so the palette key is the trigger.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [themeKey]);
  const low = Math.min(...lags) - 1;
  const high = Math.max(...lags) + 1;
  const bandLine = (y: number): Plotly.Data => ({
    x: [low, high],
    y: [y, y],
    type: 'scatter',
    mode: 'lines',
    line: { color: colors.band, dash: 'dash', width: 1 },
    hoverinfo: 'skip',
    showlegend: false,
  });
  return (
    <div data-testid={testId}>
      <h4 className="mb-1 text-sm font-medium text-[var(--text-primary)]">{title}</h4>
      <Plot
        key={themeKey}
        data={[
          {
            x: lags,
            y: values,
            type: 'bar',
            marker: {
              color: values.map((v) => (v !== null && Math.abs(v) > band ? colors.outside : colors.inside)),
            },
            hovertemplate: `${xTitle} %{x}<br>Correlation %{y:.3f}<extra></extra>`,
            showlegend: false,
          },
          bandLine(band),
          bandLine(-band),
        ]}
        layout={{
          font: { size: CHART_TEXT_SIZE },
          xaxis: { title: { text: xTitle }, range: [low, high] },
          yaxis: { title: { text: 'Correlation' }, range: [-1, 1], zeroline: true },
          margin: { l: 50, r: 16, t: 36, b: 44 },
          height: 280,
          bargap: 0.3,
          showlegend: false,
        }}
        config={cardPlotConfig()}
        style={{ width: '100%' }}
        useResizeHandler
      />
    </div>
  );
}

export function AutocorrelationCard({
  rows,
  dateColumn,
  outcomeColumn,
  numericColumns,
  groupColumn,
  groups,
}: AutocorrelationCardProps) {
  const [view, setView] = useState<AutocorrelationView>('acf');
  const [columnChoice, setColumnChoice] = useState('');
  const [predictorChoice, setPredictorChoice] = useState('');
  const [groupChoice, setGroupChoice] = useState('');
  const [maxLag, setMaxLag] = useState(24);

  const hasGroups = Boolean(groupColumn) && groups.length > 0;
  const group = hasGroups ? (groups.includes(groupChoice) ? groupChoice : groups[0]) : null;
  const column = numericColumns.includes(columnChoice)
    ? columnChoice
    : outcomeColumn && numericColumns.includes(outcomeColumn)
      ? outcomeColumn
      : (numericColumns[0] ?? '');
  const outcomeIsNumeric = Boolean(outcomeColumn) && numericColumns.includes(outcomeColumn as string);
  const predictors = useMemo(
    () => numericColumns.filter((name) => name !== outcomeColumn),
    [numericColumns, outcomeColumn],
  );
  const predictor = predictors.includes(predictorChoice) ? predictorChoice : (predictors[0] ?? '');

  const series = useMemo(() => {
    if (!dateColumn) return null;
    const scoped =
      group !== null && groupColumn ? rows.filter((row) => String(row[groupColumn]) === group) : rows;
    const wanted = [column, predictor, outcomeIsNumeric ? (outcomeColumn as string) : ''].filter(Boolean);
    return orderedSeries(scoped, dateColumn, Array.from(new Set(wanted)));
  }, [rows, dateColumn, groupColumn, group, column, predictor, outcomeColumn, outcomeIsNumeric]);

  const auto = useMemo(
    () => (series && column ? seriesAutocorrelation(series.values[column] ?? [], maxLag) : null),
    [series, column, maxLag],
  );
  const leadLag = useMemo(() => {
    if (!series || !predictor || !outcomeIsNumeric) return [];
    return leadLagCorrelations(
      series.values[predictor] ?? [],
      series.values[outcomeColumn as string] ?? [],
      maxLag,
    );
  }, [series, predictor, outcomeColumn, outcomeIsNumeric, maxLag]);

  if (!dateColumn || numericColumns.length === 0) return null;

  const scopeText =
    group !== null
      ? `${groupColumn}: ${group}, ${series?.dates.length ?? 0} rows in date order.`
      : `${series?.dates.length ?? 0} rows in date order.`;
  const leadLagDefined = leadLag.some((point) => point.r !== null);
  const pairs = leadLag.find((point) => point.lag === 0)?.n ?? 0;

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center gap-2 flex-1">
          <Activity className="w-5 h-5" />
          Autocorrelation and lead-lag
        </div>
      </CardHeader>
      <CardContent>
        <div className="space-y-3" data-testid="autocorrelation-card">
          <div className="flex flex-wrap items-end gap-3">
            <div className="min-w-[150px]">
              <label className="text-xs text-[var(--text-muted)] mb-1 block">View</label>
              <Select
                value={view}
                onChange={(v) => setView(v as AutocorrelationView)}
                aria-label="Autocorrelation view"
                options={[
                  { value: 'acf', label: 'ACF and PACF of one series' },
                  { value: 'leadlag', label: 'Lead-lag with the outcome' },
                ]}
              />
            </div>
            {view === 'acf' ? (
              <div className="min-w-[150px]">
                <label className="text-xs text-[var(--text-muted)] mb-1 block">Series</label>
                <Select
                  value={column}
                  onChange={setColumnChoice}
                  aria-label="Autocorrelation series"
                  options={numericColumns.map((name) => ({ value: name, label: name }))}
                />
              </div>
            ) : (
              <div className="min-w-[150px]">
                <label className="text-xs text-[var(--text-muted)] mb-1 block">Predictor</label>
                <Select
                  value={predictor}
                  onChange={setPredictorChoice}
                  aria-label="Lead-lag predictor"
                  options={predictors.map((name) => ({ value: name, label: name }))}
                />
              </div>
            )}
            {hasGroups && (
              <div className="min-w-[150px]">
                <label className="text-xs text-[var(--text-muted)] mb-1 block">Group ({groupColumn})</label>
                <Select
                  value={group ?? ''}
                  onChange={setGroupChoice}
                  aria-label="Autocorrelation group"
                  options={groups.map((name) => ({ value: name, label: name }))}
                />
              </div>
            )}
            <div className="w-28">
              <label className="text-xs text-[var(--text-muted)] mb-1 block">Lags up to</label>
              <Select
                value={String(maxLag)}
                onChange={(v) => setMaxLag(Number(v))}
                aria-label="Largest lag"
                options={LAG_CHOICES.map((lag) => ({ value: String(lag), label: String(lag) }))}
              />
            </div>
          </div>

          <p className="text-xs text-[var(--text-muted)]" data-testid="autocorrelation-scope">
            {scopeText} A lag is one row, so the rows should be evenly spaced in time.
          </p>
          {series && series.repeatedDates > 0 && (
            <p
              className="flex items-start gap-2 text-xs text-[var(--warning-text)]"
              data-testid="autocorrelation-repeated-dates"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>
                {series.repeatedDates} {series.repeatedDates === 1 ? 'date appears' : 'dates appear'} on more
                than one row, so these rows are not a single series and the lags below are not reliable.
                {hasGroups ? '' : ' Set the group column on the Data page to see one series at a time.'}
              </span>
            </p>
          )}

          {view === 'acf' &&
            (auto ? (
              <>
                <p className="text-xs text-[var(--text-muted)]" data-testid="autocorrelation-summary">
                  {column}: {auto.n} values
                  {auto.nMissing > 0
                    ? `, ${auto.nMissing} missing left out (the rest are treated as consecutive)`
                    : ''}
                  . Bars outside the dashed lines (±{auto.band.toFixed(3)}) differ from zero at the 95% level.
                </p>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <LagBars
                    title="Autocorrelation (ACF)"
                    lags={auto.lags}
                    values={auto.acf}
                    band={auto.band}
                    xTitle="Lag"
                    testId="autocorrelation-acf"
                  />
                  <LagBars
                    title="Partial autocorrelation (PACF)"
                    lags={auto.lags}
                    values={auto.pacf}
                    band={auto.band}
                    xTitle="Lag"
                    testId="autocorrelation-pacf"
                  />
                </div>
              </>
            ) : (
              <p className="text-sm text-[var(--text-muted)]" data-testid="autocorrelation-empty">
                {column} needs at least {MIN_AUTOCORRELATION_VALUES} values that vary to draw its
                autocorrelation.
              </p>
            ))}

          {view === 'leadlag' &&
            (!outcomeIsNumeric ? (
              <p className="text-sm text-[var(--text-muted)]" data-testid="leadlag-empty">
                Set a numeric outcome column on the Data page to compare a predictor with it.
              </p>
            ) : !predictor ? (
              <p className="text-sm text-[var(--text-muted)]" data-testid="leadlag-empty">
                There is no numeric predictor to compare with {outcomeColumn}.
              </p>
            ) : !leadLagDefined ? (
              <p className="text-sm text-[var(--text-muted)]" data-testid="leadlag-empty">
                {leadLagSentence(null, predictor, outcomeColumn as string)}
              </p>
            ) : (
              <>
                <p className="text-xs text-[var(--text-muted)]" data-testid="leadlag-summary">
                  {leadLagSentence(strongestLag(leadLag), predictor, outcomeColumn as string)} At a positive
                  lag k, {predictor} from k rows earlier is compared with {outcomeColumn}; at a negative lag,{' '}
                  {outcomeColumn} comes first. Both series are autocorrelated, so the dashed lines are only a
                  rough guide.
                </p>
                <LagBars
                  title={`${predictor} against ${outcomeColumn}`}
                  lags={leadLag.map((point) => point.lag)}
                  values={leadLag.map((point) => point.r)}
                  band={whiteNoiseBand(pairs)}
                  xTitle={`Lag of ${predictor}`}
                  testId="leadlag-chart"
                />
              </>
            ))}
        </div>
      </CardContent>
    </Card>
  );
}
