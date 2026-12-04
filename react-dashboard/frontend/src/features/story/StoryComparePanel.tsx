/**
 * Story Compare Panel
 * Multi-model comparison view showing rankings, feature agreement,
 * recommendations, and consensus analysis.
 */

import { useState, useEffect } from 'react';
import { Trophy, AlertCircle, Loader2, Star, BarChart3, MessageSquare } from 'lucide-react';
import { clsx } from 'clsx';
import { Card, CardHeader, CardContent } from '../../components/ui/Card';
import { compareStories } from '../../api/story';
import type { ComparisonResult } from '../../types';

// ============================================
// Component Props
// ============================================

export interface StoryComparePanelProps {
  storyIds: string[];
  className?: string;
}

// ============================================
// Component
// ============================================

export function StoryComparePanel({ storyIds, className }: StoryComparePanelProps) {
  const [result, setResult] = useState<ComparisonResult | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (storyIds.length < 2) {
      setResult(null);
      return;
    }

    let cancelled = false;

    const fetchComparison = async () => {
      setIsLoading(true);
      setError(null);
      try {
        const data = await compareStories({ story_ids: storyIds });
        if (!cancelled) {
          setResult(data);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to compare stories');
        }
      } finally {
        if (!cancelled) {
          setIsLoading(false);
        }
      }
    };

    void fetchComparison();
    return () => { cancelled = true; };
  }, [storyIds]);

  // Loading state
  if (isLoading) {
    return (
      <div
        className={clsx(
          'flex flex-col items-center justify-center py-16',
          className
        )}
      >
        <Loader2 className="h-8 w-8 animate-spin text-[var(--accent-text)] mb-3" />
        <p className="text-sm text-[var(--text-muted)]">
          Comparing {storyIds.length} models...
        </p>
      </div>
    );
  }

  // Error state
  if (error) {
    return (
      <div
        className={clsx(
          'flex flex-col items-center justify-center py-16 px-4',
          className
        )}
      >
        <AlertCircle className="h-8 w-8 text-[var(--destructive)] mb-3" />
        <p className="text-sm font-medium text-[var(--text-primary)] mb-1">Comparison Failed</p>
        <p className="text-xs text-[var(--text-muted)] text-center max-w-md">{error}</p>
      </div>
    );
  }

  // No result yet
  if (!result) {
    return (
      <div
        className={clsx(
          'flex flex-col items-center justify-center py-16 px-4 text-center',
          className
        )}
      >
        <BarChart3 className="h-8 w-8 text-[var(--text-muted)] mb-3" />
        <p className="text-sm text-[var(--text-muted)]">
          Select 2 or more stories to compare.
        </p>
      </div>
    );
  }

  // Extract extended fields from the result
  const consensusStory = result.consensus_story;
  const stableFeatures = result.stable_features;

  // Sort feature agreement entries by score descending
  const featureEntries = Object.entries(result.feature_agreement).sort(
    ([, a], [, b]) => b - a
  );

  return (
    <div className={clsx('space-y-4', className)}>
      {/* Winner Badge */}
      {result.winner && (
        <Card>
          <CardHeader>
            <Trophy className="h-4 w-4 text-[var(--warning)]" />
            <span>Winner</span>
          </CardHeader>
          <CardContent>
            <div className="flex items-center gap-3">
              <div className="flex items-center justify-center h-10 w-10 rounded-full bg-[color-mix(in_srgb,var(--warning)_20%,transparent)]">
                <Star className="h-5 w-5 text-[var(--warning)]" />
              </div>
              <div>
                <p className="text-sm font-semibold text-[var(--text-primary)]">
                  {result.winner}
                </p>
                <p className="text-xs text-[var(--text-muted)]">
                  Best overall model based on comparison analysis
                </p>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Rankings Table */}
      {result.rankings.length > 0 && (
        <Card title="Rankings">
          <CardContent className="p-0">
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-[var(--border-primary)]">
                    <th className="px-4 py-2 text-left text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider">
                      Rank
                    </th>
                    <th className="px-4 py-2 text-left text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider">
                      Model
                    </th>
                    {/* Render additional metric columns dynamically */}
                    {result.rankings.length > 0 &&
                      Object.keys(result.rankings[0] ?? {})
                        .filter((k) => k !== 'rank' && k !== 'model' && k !== 'story_id')
                        .map((key) => (
                          <th
                            key={key}
                            className="px-4 py-2 text-right text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider"
                          >
                            {key.replace(/_/g, ' ')}
                          </th>
                        ))}
                  </tr>
                </thead>
                <tbody>
                  {result.rankings.map((row, idx) => {
                    const rank = (row['rank'] as number) ?? idx + 1;
                    const model = (row['model'] as string) ?? (row['story_id'] as string) ?? `Model ${idx + 1}`;
                    const metricKeys = Object.keys(row).filter(
                      (k) => k !== 'rank' && k !== 'model' && k !== 'story_id'
                    );

                    return (
                      <tr
                        key={idx}
                        className={clsx(
                          'border-b border-[var(--border-primary)] last:border-b-0',
                          idx === 0 && 'bg-[color-mix(in_srgb,var(--success)_5%,transparent)]'
                        )}
                      >
                        <td className="px-4 py-2">
                          <span
                            className={clsx(
                              'inline-flex items-center justify-center h-6 w-6 rounded-full text-xs font-bold',
                              rank === 1
                                ? 'bg-[color-mix(in_srgb,var(--warning)_20%,transparent)] text-[var(--warning-text)]'
                                : rank === 2
                                  ? 'bg-[color-mix(in_srgb,var(--text-muted)_20%,transparent)] text-[var(--text-muted)]'
                                  : rank === 3
                                    ? 'bg-[color-mix(in_srgb,var(--series-6)_20%,transparent)] text-[var(--series-6)]'
                                    : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)]'
                            )}
                          >
                            {rank}
                          </span>
                        </td>
                        <td className="px-4 py-2 font-medium text-[var(--text-primary)]">
                          {model}
                        </td>
                        {metricKeys.map((key) => (
                          <td
                            key={key}
                            className="px-4 py-2 text-right font-mono text-xs text-[var(--text-muted)]"
                          >
                            {typeof row[key] === 'number'
                              ? (row[key] as number).toFixed(4)
                              : String(row[key] ?? '-')}
                          </td>
                        ))}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Feature Agreement */}
      {featureEntries.length > 0 && (
        <Card title="Feature Agreement">
          <CardContent>
            <p className="text-xs text-[var(--text-muted)] mb-3">
              How consistently each feature is ranked as important across models.
            </p>
            <div className="space-y-2">
              {featureEntries.map(([feature, score]) => (
                <div key={feature} className="flex items-center gap-3">
                  <span className="text-xs text-[var(--text-primary)] w-32 truncate flex-shrink-0" title={feature}>
                    {feature}
                  </span>
                  <div className="flex-1 h-2 bg-[var(--bg-tertiary)] rounded-full overflow-hidden">
                    <div
                      className={clsx(
                        'h-full rounded-full transition-[width] duration-300',
                        score >= 0.8
                          ? 'bg-[var(--success)]'
                          : score >= 0.5
                            ? 'bg-[var(--warning)]'
                            : 'bg-[var(--destructive)]'
                      )}
                      style={{ width: `${Math.min(score * 100, 100)}%` }}
                    />
                  </div>
                  <span className="text-xs font-mono text-[var(--text-muted)] w-12 text-right flex-shrink-0">
                    {(score * 100).toFixed(0)}%
                  </span>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      )}

      {/* Recommendation */}
      {result.recommendation && (
        <Card>
          <CardHeader>
            <MessageSquare className="h-4 w-4 text-[var(--accent-text)]" />
            <span>Recommendation</span>
          </CardHeader>
          <CardContent>
            <p className="text-sm text-[var(--text-primary)] leading-relaxed whitespace-pre-line">
              {result.recommendation}
            </p>
          </CardContent>
        </Card>
      )}

      {/* Consensus Story */}
      {consensusStory && (
        <Card title="Consensus Story">
          <CardContent>
            <p className="text-sm text-[var(--text-primary)] leading-relaxed whitespace-pre-line">
              {consensusStory}
            </p>
          </CardContent>
        </Card>
      )}

      {/* Stable Features */}
      {stableFeatures && stableFeatures.length > 0 && (
        <Card title="Stable Features">
          <CardContent>
            <p className="text-xs text-[var(--text-muted)] mb-3">
              Features consistently identified as important across all compared models.
            </p>
            <div className="flex flex-wrap gap-2">
              {stableFeatures.map((entry, idx) => {
                const featureName = String(entry['feature'] ?? entry['name'] ?? `Feature ${idx + 1}`);
                return (
                  <span
                    key={featureName}
                    className="inline-flex items-center px-2.5 py-1 rounded-full text-xs font-medium bg-[color-mix(in_srgb,var(--accent-text)_15%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]"
                  >
                    {featureName}
                  </span>
                );
              })}
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
