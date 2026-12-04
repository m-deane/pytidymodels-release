/**
 * WinnerBanner - Shows the top 3 models with trophy/medal/award icons.
 * Animated entrance via Framer Motion. Theme-aware styling.
 * Enhanced: shows WHY the best model won with key metric advantages.
 */

import { useMemo } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Trophy, Medal, Award } from 'lucide-react';
import type { RankedModel } from '../../types/modelResults';
import { formatMda, isMdaMetric } from '../../utils/metricCalculations';
import { rankingBasisFromKey } from '../../utils/modelRanking';

interface WinnerBannerProps {
  models: RankedModel[];
  /**
   * Metric shown on each card (e.g. 'test_rmse'). Defaults to the field the
   * models were ranked on, so the figure on the podium is the one that put
   * the model there.
   */
  metric?: string;
  /** Callback when a model is clicked */
  onModelClick?: (modelId: string) => void;
}

/** Map metric key to display label */
function metricLabel(key: string): string {
  const map: Record<string, string> = {
    test_rmse: 'RMSE',
    test_mae: 'MAE',
    test_smape: 'SMAPE',
    test_mape: 'MAPE',
    test_rsq: 'R\u00B2',
    test_mda: 'MDA',
    cv_rmse: 'CV RMSE',
    cv_rsq: 'CV R\u00B2',
    cv_mae: 'CV MAE',
    cv_smape: 'CV SMAPE',
  };
  return rankingBasisFromKey(key)?.label ?? map[key] ?? key;
}

/** Format a metric value for compact display */
function formatValue(val: number | undefined, metric: string): string {
  if (val === undefined || val === null) return '-';
  if (isMdaMetric(metric)) return formatMda(val);
  if (Math.abs(val) >= 1000) return val.toFixed(0);
  if (Math.abs(val) >= 10) return val.toFixed(1);
  return val.toFixed(3);
}

/** Build a short reason string for why a model is ranked best */
function buildWinReason(model: RankedModel, allModels: RankedModel[], metric: string): string {
  if (allModels.length <= 1) return 'Only model';

  const advantages: string[] = [];

  // Check if best on key metrics
  const metricChecks: Array<{ key: keyof RankedModel; label: string; lowerIsBetter: boolean }> = [
    { key: 'test_rmse', label: 'lowest RMSE', lowerIsBetter: true },
    { key: 'test_mae', label: 'lowest MAE', lowerIsBetter: true },
    { key: 'test_mape', label: 'lowest MAPE', lowerIsBetter: true },
  ];

  for (const check of metricChecks) {
    const val = model[check.key] as number | null | undefined;
    if (typeof val !== 'number' || !Number.isFinite(val)) continue;

    const allVals = allModels
      .map((m) => m[check.key] as number | null | undefined)
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    if (allVals.length === 0) continue;

    const best = check.lowerIsBetter ? Math.min(...allVals) : Math.max(...allVals);
    if (val === best) {
      advantages.push(check.label);
    }
  }

  if (advantages.length > 0) {
    return advantages.slice(0, 2).join(', ');
  }

  return `Ranked on ${metricLabel(metric)}`;
}

const PODIUM = [
  {
    // 1st = gold: maps to the theme-adaptive --warning (amber family).
    icon: Trophy,
    gradient: 'from-[color-mix(in_srgb,var(--warning)_20%,transparent)] to-[color-mix(in_srgb,var(--warning)_10%,transparent)]',
    border: 'border-[color-mix(in_srgb,var(--warning)_40%,transparent)]',
    iconColor: 'text-[var(--warning-text)]',
    label: '1st',
    delay: 0,
  },
  {
    // 2nd = silver: maps to the neutral muted-text token (slate family).
    icon: Medal,
    gradient: 'from-[color-mix(in_srgb,var(--on-surface-muted)_15%,transparent)] to-[color-mix(in_srgb,var(--on-surface-muted)_5%,transparent)]',
    border: 'border-[color-mix(in_srgb,var(--on-surface-muted)_30%,transparent)]',
    iconColor: 'text-[var(--on-surface-muted)]',
    label: '2nd',
    delay: 0.1,
  },
  {
    // 3rd = bronze: FIXED ordinal-medal hue (no bronze token exists); kept as a
    // raw orange so the gold→silver→bronze ordinal scale stays distinguishable.
    // The overlaid text uses --text-primary / --text-muted tokens, so it reads
    // on every palette.
    icon: Award,
    gradient: 'from-orange-600/15 to-orange-500/5',
    border: 'border-orange-600/30',
    iconColor: 'text-orange-400',
    label: '3rd',
    delay: 0.2,
  },
];

export function WinnerBanner({ models, metric: metricProp, onModelClick }: WinnerBannerProps) {
  const metric = metricProp ?? models.find((m) => m.rank_metric)?.rank_metric ?? 'test_rmse';
  const topModels = useMemo(() => {
    // The first 3 ranked models (the parent passes them in rank order). A
    // model with no value for the ranking metric has no place on the podium.
    return models.filter((m) => m.rank > 0).slice(0, 3);
  }, [models]);

  // Build win reasons for each top model
  const winReasons = useMemo(() => {
    const reasons: Record<string, string> = {};
    for (const model of topModels) {
      reasons[model.model_id] = buildWinReason(model, models, metric);
    }
    return reasons;
  }, [topModels, models, metric]);

  if (topModels.length === 0) return null;

  return (
    <AnimatePresence>
      <motion.div
        initial={{ opacity: 0, y: -16 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -16 }}
        transition={{ duration: 0.35, ease: 'easeOut' }}
        className="flex flex-col items-stretch gap-3 sm:flex-row"
        data-testid="winner-banner"
      >
        {topModels.map((model, idx) => {
          const podium = PODIUM[idx];
          const Icon = podium.icon;
          // The rank score when the podium shows what the rank was computed on.
          const metricVal =
            metric === model.rank_metric
              ? model.rank_score
              : (model as unknown as Record<string, number>)[metric];
          const reason = winReasons[model.model_id];

          return (
            <motion.div
              key={model.group ? `${model.model_id}::${model.group}` : model.model_id}
              initial={{ opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.3, delay: podium.delay, ease: 'easeOut' }}
              onClick={() => onModelClick?.(model.model_id)}
              data-testid="winner-card"
              className={`
                flex-1 min-w-0 rounded-lg border bg-gradient-to-br ${podium.gradient} ${podium.border}
                px-4 py-3 cursor-pointer
                hover:scale-[1.02] transition-transform
              `}
            >
              <div className="flex items-center gap-3">
                <div className={`flex-shrink-0 ${podium.iconColor}`}>
                  <Icon className="w-6 h-6" />
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex items-baseline gap-2">
                    <span className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider">
                      {podium.label}
                    </span>
                  </div>
                  <div className="text-sm font-semibold text-[var(--text-primary)] truncate" title={model.model}>
                    {model.model}
                  </div>
                  <div className="text-xs text-[var(--text-muted)] truncate" title={model.wflow_id}>
                    {model.wflow_id}
                  </div>
                  {reason && (
                    <div className="text-xs text-[var(--text-muted)] italic mt-0.5 truncate" title={reason}>
                      {reason}
                    </div>
                  )}
                </div>
                <div className="flex-shrink-0 text-right">
                  <div className="text-lg font-bold text-[var(--text-primary)] tabular-nums">
                    {formatValue(metricVal, metric)}
                  </div>
                  <div className="text-xs text-[var(--text-muted)] uppercase tracking-wider">
                    {metricLabel(metric)}
                  </div>
                </div>
              </div>
            </motion.div>
          );
        })}
      </motion.div>
    </AnimatePresence>
  );
}
