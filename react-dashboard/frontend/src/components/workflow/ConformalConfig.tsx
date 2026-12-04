/**
 * Conformal Prediction Configuration Component
 * Configure uncertainty quantification with finite-sample coverage guarantees
 */

import { useState } from 'react';
import { ChevronDown, Shield, Info, Target, Layers, Zap, Clock, Wand2 } from 'lucide-react';
import { clsx } from 'clsx';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { Switch } from '../ui/Switch';
import { Badge } from '../ui/Badge';
import { HelpTooltip } from '../ui/Tooltip';

export interface ConformalMethod {
  id: string;
  name: string;
  description: string;
  complexity: string;
  bestFor: string[];
  icon: React.ComponentType<{ className?: string }>;
}

// CONFORMAL_METHODS is the catalog backing this panel; it is exported for the
// dashboard's calibration picker / code generator. This single value export
// alongside the component trips the fast-refresh rule, but the constant is
// stable data (not a component) so the disable is safe.
// eslint-disable-next-line react-refresh/only-export-components
export const CONFORMAL_METHODS: ConformalMethod[] = [
  {
    id: 'auto',
    name: 'Auto',
    description: 'Automatically select the best method based on model type and data size',
    complexity: 'Varies',
    bestFor: ['Default choice', 'When unsure'],
    icon: Wand2,
  },
  {
    id: 'split',
    name: 'Split Conformal',
    description: 'Fastest method. Uses a holdout calibration set.',
    complexity: 'O(1)',
    bestFor: ['Large datasets', 'Speed priority', 'Simple models'],
    icon: Zap,
  },
  {
    id: 'cv+',
    name: 'CV+ (Cross-Validation)',
    description: 'Uses cross-validation for better data efficiency. Tighter intervals than split.',
    complexity: 'O(K)',
    bestFor: ['Medium datasets', 'Better data utilization'],
    icon: Layers,
  },
  {
    id: 'jackknife+',
    name: 'Jackknife+',
    description: 'Leave-one-out approach. Tightest intervals but computationally expensive.',
    complexity: 'O(n)',
    bestFor: ['Small datasets', 'Tightest intervals needed'],
    icon: Target,
  },
  {
    id: 'enbpi',
    name: 'EnbPI',
    description: 'Ensemble batch prediction intervals. Designed for time series.',
    complexity: 'O(B)',
    bestFor: ['Time series forecasting', 'Sequential data'],
    icon: Clock,
  },
];

export type ConformalMethodId = 'auto' | 'split' | 'cv+' | 'jackknife+' | 'enbpi';

export interface ConformalConfig {
  enabled: boolean;
  method: ConformalMethodId | string;
  alpha: number;
  symmetry: boolean;
}

export interface ConformalConfigProps {
  config: ConformalConfig;
  onChange: (config: ConformalConfig) => void;
  compact?: boolean;
}

export function ConformalConfigPanel({
  config,
  onChange,
  compact = false,
}: ConformalConfigProps) {
  const [isExpanded, setIsExpanded] = useState(!compact);

  const selectedMethod = CONFORMAL_METHODS.find((m) => m.id === config.method);
  const coveragePercent = ((1 - config.alpha) * 100).toFixed(0);

  const updateConfig = (updates: Partial<ConformalConfig>) => {
    onChange({ ...config, ...updates });
  };

  if (compact) {
    return (
      <div className="flex items-center gap-3 p-3 rounded-lg bg-[var(--bg-secondary)]">
        <Switch
          checked={config.enabled}
          onChange={(checked) => updateConfig({ enabled: checked })}
          size="sm"
          aria-label="Enable conformal prediction"
        />
        <div className="flex-1">
          <span className="text-sm text-[var(--text-primary)]">Prediction Intervals</span>
          {config.enabled && (
            <span className="text-xs text-[var(--text-muted)] ml-2">
              {coveragePercent}% coverage
            </span>
          )}
        </div>
        <HelpTooltip content="Enable conformal prediction intervals for uncertainty quantification" />
      </div>
    );
  }

  return (
    <Card>
      <CardHeader
        onClick={() => setIsExpanded(!isExpanded)}
        className="cursor-pointer hover:bg-[var(--bg-tertiary)] transition-colors"
      >
        <div className="flex items-center gap-2 flex-1">
          <Shield className="w-4 h-4" />
          <span>Conformal Prediction Intervals</span>
          {config.enabled && (
            <Badge variant="success" size="sm">
              {coveragePercent}% Coverage
            </Badge>
          )}
        </div>
        <div className="flex items-center gap-2">
          <Switch
            checked={config.enabled}
            onChange={(checked) => {
              updateConfig({ enabled: checked });
            }}
            size="sm"
            aria-label="Enable conformal prediction"
          />
          <ChevronDown
            className={clsx('w-4 h-4 transition-transform', isExpanded && 'rotate-180')}
          />
        </div>
      </CardHeader>

      {isExpanded && config.enabled && (
        <CardContent className="space-y-4">
          {/* Description */}
          <div className="p-3 rounded-lg bg-[color-mix(in_srgb,var(--info)_10%,transparent)] border border-[color-mix(in_srgb,var(--info)_20%,transparent)]">
            <div className="flex items-start gap-2">
              <Info className="w-4 h-4 text-[var(--info)] mt-0.5" />
              <div className="text-sm text-[var(--info-text)]">
                Conformal prediction provides distribution-free uncertainty quantification with
                finite-sample coverage guarantees. The intervals are valid regardless of the
                model used.
              </div>
            </div>
          </div>

          {/* Alpha (Confidence Level) */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1">
                <label className="text-sm text-[var(--text-secondary)]">Coverage Level</label>
                <HelpTooltip content="The probability that the true value falls within the interval. Higher = wider intervals." />
              </div>
              <span className="text-sm font-medium text-[var(--accent-text)] num">{coveragePercent}%</span>
            </div>
            <input
              type="range"
              min="0.8"
              max="0.99"
              step="0.01"
              value={1 - config.alpha}
              onChange={(e) => updateConfig({ alpha: 1 - Number(e.target.value) })}
              className="w-full h-2 bg-[var(--bg-tertiary)] rounded-lg appearance-none cursor-pointer"
            />
            <div className="flex justify-between text-xs text-[var(--text-muted)]">
              <span>80%</span>
              <span>90%</span>
              <span>95%</span>
              <span>99%</span>
            </div>
          </div>

          {/* Method Selection */}
          <div className="space-y-2">
            <div className="flex items-center gap-1">
              <label className="text-sm text-[var(--text-secondary)]">Method</label>
              <HelpTooltip content="Different methods trade off between computation cost and interval tightness." />
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {CONFORMAL_METHODS.map((method) => {
                const Icon = method.icon;
                const isSelected = config.method === method.id;
                return (
                  <button
                    key={method.id}
                    onClick={() => updateConfig({ method: method.id })}
                    className={clsx(
                      'p-3 rounded-lg border text-left transition-colors',
                      isSelected
                        ? 'bg-[color-mix(in_srgb,var(--primary)_10%,transparent)] border-[color-mix(in_srgb,var(--primary)_30%,transparent)]'
                        : 'bg-[var(--bg-secondary)] border-[var(--border-primary)] hover:border-[var(--border-secondary)]'
                    )}
                  >
                    <div className="flex items-center gap-2">
                      <Icon className="w-4 h-4 text-[var(--accent-text)]" />
                      <span className="font-medium text-[var(--text-primary)]">{method.name}</span>
                      <Badge variant="outline" size="sm">
                        {method.complexity}
                      </Badge>
                    </div>
                    <p className="text-xs text-[var(--text-muted)] mt-1 line-clamp-2">
                      {method.description}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Symmetry Option */}
          <div className="flex items-center justify-between p-3 rounded-lg bg-[var(--bg-tertiary)]">
            <div className="flex items-center gap-2">
              <label className="text-sm text-[var(--text-secondary)]">Symmetric Intervals</label>
              <HelpTooltip content="If enabled, upper and lower bounds are equidistant from the prediction. Disable for asymmetric intervals." />
            </div>
            <Switch
              checked={config.symmetry}
              onChange={(checked) => updateConfig({ symmetry: checked })}
              size="sm"
              aria-label="Symmetric intervals"
            />
          </div>

          {/* Method Details */}
          {selectedMethod && (
            <div className="p-3 rounded-lg bg-[var(--bg-tertiary)] space-y-2">
              <div className="text-xs text-[var(--text-muted)]">Best For</div>
              <div className="flex flex-wrap gap-1">
                {selectedMethod.bestFor.map((use) => (
                  <Badge key={use} variant="outline" size="sm">
                    {use}
                  </Badge>
                ))}
              </div>
            </div>
          )}
        </CardContent>
      )}
    </Card>
  );
}
