/**
 * Story Tab - Model storytelling and stakeholder explanations
 * Generates narrative explanations, feature importance, and relationship visualizations
 *
 * Displays rich narratives from py_story's FeatureNarrator and ModelNarrator:
 * - HOW THE MODEL WORKS section (model mechanism)
 * - Percentage-based KEY DRIVERS with importance shares
 * - Shape characterization (diminishing returns, U-shaped, etc.)
 * - ICE heterogeneity descriptions
 * - Residual patterns and strengths/limitations
 * - feature_units configuration for domain-specific unit labels
 */

import { useState, useCallback, useMemo, useEffect } from 'react';
import {
  BookOpen, Download, Loader2, AlertTriangle, ChevronDown, ChevronRight,
  Lightbulb, BarChart3, TrendingUp, AlertCircle, Info, CheckCircle2, XCircle,
  Cog, Zap, Activity, MessageSquare, GitBranch,
} from 'lucide-react';
import { SafePlot as Plot } from '../../components/charts/SafePlot';
import { Card, CardHeader, CardContent } from '../../components/ui/Card';
import { Button } from '../../components/ui/Button';
import { Select } from '../../components/ui/Select';
import { Tooltip } from '../../components/ui/Tooltip';
import { useResultsStore } from '../../store/resultsStore';
import { useThemeStore } from '../../store/themeStore';
import { toast } from '../../components/ui/toastStore';
import {
  createStoryFromJob,
  getStorySummary,
  getFeatureImportance,
  getFeatureRelationships,
  getFeatureStories,
  getInteractionEffects,
  exportStory,
  getLlmStatus,
  getCausalClassification,
} from '../../api/story';
import type { StorySummary, FeatureImportance, FeatureRelationship, FeatureStory, InteractionEffect, CausalClassification } from '../../types';
import type { LlmStatus } from '../../api/story';
import NarrativeText from './NarrativeText';

type Audience = 'executive' | 'analyst' | 'technical';
type ExportFormat = 'html' | 'pdf' | 'pptx';
type RelationshipPlotType = 'PDP' | 'ICE' | 'ALE';

const AUDIENCE_OPTIONS = [
  { value: 'executive', label: 'Executive' },
  { value: 'analyst', label: 'Analyst' },
  { value: 'technical', label: 'Technical' },
];

/** Format shape_type into a human-readable label */
function formatShapeType(shapeType: string): string {
  const labels: Record<string, string> = {
    diminishing_returns: 'Diminishing Returns',
    accelerating: 'Accelerating',
    u_shaped: 'U-Shaped',
    inverted_u: 'Inverted U-Shape',
    s_curve: 'S-Curve',
    step_function: 'Step Function',
    linear: 'Linear',
    complex: 'Complex Nonlinear',
  };
  return labels[shapeType] || shapeType;
}

export interface StoryTabProps {
  /** `model_id` of the model the story is written for. */
  modelId?: string;
  /** Group of the selected entry of a grouped run. */
  group?: string;
}

export default function StoryTab({ modelId, group }: StoryTabProps = {}) {
  const { getActiveResult } = useResultsStore();
  const { theme } = useThemeStore();
  const isDark = theme === 'dark';
  const activeResult = getActiveResult();
  const jobId = activeResult?.jobId;

  // Configuration
  const [audience, setAudience] = useState<Audience>('executive');
  const [includeShap, setIncludeShap] = useState(true);
  const [includePdp, setIncludePdp] = useState(true);
  const [enhanceLlm, setEnhanceLlm] = useState(false);
  const [featureUnitsText, setFeatureUnitsText] = useState('');
  const [showUnitsInput, setShowUnitsInput] = useState(false);

  // Story results
  const [storyId, setStoryId] = useState<string | null>(null);
  const [summary, setSummary] = useState<StorySummary | null>(null);
  const [features, setFeatures] = useState<FeatureImportance[]>([]);
  const [relationships, setRelationships] = useState<FeatureRelationship[]>([]);
  const [selectedFeature, setSelectedFeature] = useState<string>('');
  const [plotType, setPlotType] = useState<RelationshipPlotType>('PDP');
  const [featureStories, setFeatureStories] = useState<FeatureStory[]>([]);
  const [featureStoriesLoading, setFeatureStoriesLoading] = useState(false);
  const [featureStoriesError, setFeatureStoriesError] = useState<string | null>(null);
  const [expandedStory, setExpandedStory] = useState<string | null>(null);
  const [interactions, setInteractions] = useState<InteractionEffect[]>([]);
  const [interactionsLoading, setInteractionsLoading] = useState(false);
  const [interactionsError, setInteractionsError] = useState<string | null>(null);
  const [causalClassifications, setCausalClassifications] = useState<CausalClassification[]>([]);

  // Loading states
  const [generating, setGenerating] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [llmStatus, setLlmStatus] = useState<LlmStatus | null>(null);

  // Export dropdown
  const [exportOpen, setExportOpen] = useState(false);

  const isDisabled = !jobId;

  // A story belongs to the model and group it was written for.
  useEffect(() => {
    setStoryId(null);
    setSummary(null);
    setFeatures([]);
    setRelationships([]);
    setFeatureStories([]);
    setFeatureStoriesError(null);
    setInteractions([]);
    setInteractionsError(null);
    setCausalClassifications([]);
    setExpandedStory(null);
    setSelectedFeature('');
    setError(null);
  }, [jobId, modelId, group]);

  // Check LLM status on mount
  useEffect(() => {
    getLlmStatus()
      .then(setLlmStatus)
      .catch(() => setLlmStatus({ available: false, backend: null, message: 'Could not check LLM status' }));
  }, []);

  /** Parse feature_units from comma-separated "feature:unit" pairs */
  const parseFeatureUnits = useCallback((): Record<string, string> | undefined => {
    if (!featureUnitsText.trim()) return undefined;
    const units: Record<string, string> = {};
    for (const pair of featureUnitsText.split(',')) {
      const parts = pair.trim().split(':');
      if (parts.length === 2 && parts[0].trim() && parts[1].trim()) {
        units[parts[0].trim()] = parts[1].trim();
      }
    }
    return Object.keys(units).length > 0 ? units : undefined;
  }, [featureUnitsText]);

  const handleGenerate = useCallback(async () => {
    if (!jobId) return;
    setGenerating(true);
    setError(null);
    setSummary(null);
    setFeatures([]);
    setRelationships([]);
    setFeatureStories([]);
    setFeatureStoriesError(null);
    setInteractions([]);
    setInteractionsError(null);
    setCausalClassifications([]);
    setExpandedStory(null);
    setStoryId(null);

    try {
      // Create story using the simplified create-from-job endpoint
      // which automatically resolves data file, target column, etc.
      const result = await createStoryFromJob({
        job_id: jobId,
        model_id: modelId || undefined,
        group: group || undefined,
        importance_method: includeShap ? 'shap' : 'auto',
        top_features: 10,
        generate_narratives: true,
        enhance_llm: enhanceLlm,
        audience,
        name: `Story - ${audience}`,
        feature_units: parseFeatureUnits(),
      });

      const sid = result.story_id;
      setStoryId(sid);

      // Fetch summary and features in parallel
      const [summaryData, featureData] = await Promise.all([
        getStorySummary(sid),
        getFeatureImportance(sid, 10),
      ]);

      setSummary(summaryData);
      setFeatures(featureData);

      // Set default selected feature
      if (featureData.length > 0) {
        setSelectedFeature(featureData[0].feature);
      }

      // Fetch relationships if PDP enabled
      if (includePdp && featureData.length > 0) {
        try {
          const relData = await getFeatureRelationships(sid, featureData.slice(0, 5).map(f => f.feature));
          setRelationships(relData);
        } catch {
          // Relationships are optional, don't fail the whole story
        }
      }

      // Auto-fetch interaction effects
      try {
        setInteractionsLoading(true);
        const interactionData = await getInteractionEffects(sid);
        setInteractions(interactionData);
      } catch {
        // Interactions are optional
      } finally {
        setInteractionsLoading(false);
      }

      // Fetch causal classifications
      try {
        const causalData = await getCausalClassification(sid);
        setCausalClassifications(causalData);
      } catch {
        // Causal classification is optional
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to generate story';
      setError(msg);
      toast.error('Story Generation Failed', msg);
    } finally {
      setGenerating(false);
    }
  }, [jobId, modelId, group, audience, includeShap, includePdp, enhanceLlm, parseFeatureUnits]);

  const handleExport = useCallback(async (format: ExportFormat) => {
    if (!storyId) return;
    setExporting(true);
    setExportOpen(false);

    try {
      const result = await exportStory(storyId, format);
      if (result.path) {
        // Backend provides a download path
        setError(null);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : `Export to ${format} failed`;
      setError(msg);
      toast.error('Export Failed', msg);
    } finally {
      setExporting(false);
    }
  }, [storyId]);

  const handleGenerateFeatureStories = useCallback(async () => {
    if (!storyId) return;
    setFeatureStoriesLoading(true);
    setFeatureStoriesError(null);
    try {
      const stories = await getFeatureStories(storyId, 10);
      setFeatureStories(stories);
      if (stories.length > 0) {
        setExpandedStory(stories[0].feature);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to generate feature stories';
      setFeatureStoriesError(msg);
    } finally {
      setFeatureStoriesLoading(false);
    }
  }, [storyId]);

  /** Strip sections from executive summary that have their own dedicated cards */
  const cleanedExecutiveSummary = useMemo(() => {
    if (!summary?.executive_summary) return '';
    let text = summary.executive_summary;

    // Remove sections that are rendered as separate cards below
    const sectionsToRemove = [
      'HOW THE MODEL WORKS:',
      'HOW THE MODEL WORKS',
      'RESIDUAL PATTERNS:',
      'RESIDUAL PATTERNS',
      'MODEL STRENGTHS & LIMITATIONS:',
      'MODEL STRENGTHS & LIMITATIONS',
      'STRENGTHS & LIMITATIONS:',
      'STRENGTHS & LIMITATIONS',
    ];

    for (const header of sectionsToRemove) {
      const headerIndex = text.indexOf(header);
      if (headerIndex === -1) continue;

      // Find the next section header (all-caps line followed by colon or end of text)
      const afterHeader = text.substring(headerIndex + header.length);
      // Look for the next uppercase section header pattern
      const nextSectionMatch = afterHeader.match(/\n\s*\n[A-Z][A-Z &]+:/);
      if (nextSectionMatch && nextSectionMatch.index != null) {
        // Remove from this header to the next section header
        text = text.substring(0, headerIndex) + afterHeader.substring(nextSectionMatch.index);
      } else {
        // This is the last section; remove from header to end
        text = text.substring(0, headerIndex);
      }
    }

    // Clean up extra whitespace
    return text.replace(/\n{3,}/g, '\n\n').trim();
  }, [summary?.executive_summary]);

  // Build feature importance chart data - use percentage importance when available
  const importanceChartData = useMemo(() => {
    if (features.length === 0) return null;

    const sorted = [...features].sort((a, b) => b.importance - a.importance);
    const colors = 'var(--primary-hover)';
    const hasPercentages = sorted.some(f => f.percentage_importance != null);

    return {
      data: [{
        type: 'bar' as const,
        orientation: 'h' as const,
        y: sorted.map(f => f.feature),
        x: hasPercentages
          ? sorted.map(f => f.percentage_importance ?? 0)
          : sorted.map(f => f.importance),
        marker: { color: colors },
        hovertemplate: hasPercentages
          ? '%{y}: %{x:.1f}%<extra></extra>'
          : '%{y}: %{x:.4f}<extra></extra>',
      }],
      layout: {
        margin: { l: 120, r: 20, t: 10, b: 40 },
        height: Math.max(200, sorted.length * 30 + 60),
        yaxis: { autorange: 'reversed' } as never,
        xaxis: { title: hasPercentages ? 'Importance (%)' : 'Importance' },
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        font: { color: 'var(--on-surface)', size: 11 },
      },
    };
  }, [features, isDark]);

  // Build relationship chart data for selected feature
  const relationshipChartData = useMemo(() => {
    if (!selectedFeature || relationships.length === 0) return null;

    const rel = relationships.find(r => r.feature === selectedFeature);
    if (!rel || !rel.data_points || rel.data_points.length === 0) return null;

    const xVals = rel.data_points.map(p => p.feature_value);
    const yVals = rel.data_points.map(p => p.effect);

    return {
      data: [{
        type: 'scatter' as const,
        mode: 'lines+markers' as const,
        x: xVals,
        y: yVals,
        line: { color: 'var(--primary-hover)', width: 2 },
        marker: { size: 4 },
        hovertemplate: `${selectedFeature}: %{x:.2f}<br>Effect: %{y:.4f}<extra></extra>`,
      }],
      layout: {
        margin: { l: 60, r: 20, t: 10, b: 50 },
        height: 300,
        xaxis: { title: selectedFeature },
        yaxis: { title: `${plotType} Effect` },
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        font: { color: 'var(--on-surface)', size: 11 },
      },
    };
  }, [selectedFeature, relationships, plotType, isDark]);

  // Get selected relationship for shape/ICE display
  const selectedRelationship = useMemo(() =>
    relationships.find(r => r.feature === selectedFeature),
    [selectedFeature, relationships]
  );

  const featureOptions = useMemo(() =>
    features.map(f => ({ value: f.feature, label: f.feature })),
    [features]
  );

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <BookOpen className="w-5 h-5 text-[var(--accent-text)]" />
          <h3 className="text-lg font-semibold text-[var(--text-primary)]">Model Story</h3>
        </div>
        <div className="flex items-center gap-2">
          <Button
            onClick={handleGenerate}
            disabled={isDisabled || generating}
          >
            {generating ? (
              <>
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                Generating...
              </>
            ) : (
              'Generate'
            )}
          </Button>

          {/* Export Dropdown */}
          <div className="relative">
            <Button
              variant="outline"
              onClick={() => setExportOpen(!exportOpen)}
              disabled={!storyId || exporting}
            >
              {exporting ? (
                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
              ) : (
                <Download className="w-4 h-4 mr-2" />
              )}
              Export
              <ChevronDown className="w-3 h-3 ml-1" />
            </Button>
            {exportOpen && (
              <div className="absolute right-0 mt-1 z-[var(--z-dropdown)] w-36 bg-[var(--bg-primary)] border border-[var(--border-primary)] rounded-lg shadow-lg py-1">
                {(['html', 'pdf', 'pptx'] as ExportFormat[]).map(fmt => (
                  <button
                    key={fmt}
                    onClick={() => handleExport(fmt)}
                    className="w-full text-left px-3 py-2 text-sm text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors"
                  >
                    {fmt.toUpperCase()}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {isDisabled && (
        <div className="flex items-center gap-2 p-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] text-[var(--warning-text)] text-sm">
          <AlertCircle className="w-4 h-4 flex-shrink-0" />
          <span>Run a workflow first to enable storytelling.</span>
        </div>
      )}

      {/* Configuration Bar */}
      <div className="space-y-2">
        <div className="flex flex-wrap items-center gap-4 p-3 rounded-lg bg-[var(--bg-secondary)] border border-[var(--border-primary)]">
          <div className="flex items-center gap-2">
            <label className="text-xs font-medium text-[var(--text-muted)]">Audience:</label>
            <Tooltip content={
              <div className="space-y-1 text-xs">
                <p><span className="font-semibold">Executive:</span> High-level insights, business impact focus</p>
                <p><span className="font-semibold">Analyst:</span> Detailed statistical analysis, methodology</p>
                <p><span className="font-semibold">Technical:</span> Full technical details, model internals</p>
              </div>
            }>
              <Info className="w-3.5 h-3.5 text-[var(--text-muted)] cursor-help" />
            </Tooltip>
            <div className="w-32">
              <Select
                aria-label="Narrative audience"
                options={AUDIENCE_OPTIONS}
                value={audience}
                onChange={v => setAudience(v as Audience)}
              />
            </div>
          </div>
          <label className="flex items-center gap-1.5 text-sm text-[var(--text-secondary)] cursor-pointer">
            <input
              type="checkbox"
              checked={includeShap}
              onChange={e => setIncludeShap(e.target.checked)}
              className="accent-[var(--primary)]"
            />
            SHAP
          </label>
          <label className="flex items-center gap-1.5 text-sm text-[var(--text-secondary)] cursor-pointer">
            <input
              type="checkbox"
              checked={includePdp}
              onChange={e => setIncludePdp(e.target.checked)}
              className="accent-[var(--primary)]"
            />
            PDP
          </label>
          <Tooltip content={
            llmStatus?.available
              ? `LLM enhancement via ${llmStatus.backend}`
              : 'Set ANTHROPIC_API_KEY or OPENAI_API_KEY env var on the backend to enable'
          }>
            <label className="flex items-center gap-1.5 text-sm text-[var(--text-secondary)] cursor-pointer">
              <input
                type="checkbox"
                checked={enhanceLlm}
                onChange={e => setEnhanceLlm(e.target.checked)}
                className="accent-[var(--primary)]"
              />
              LLM
              {llmStatus?.available ? (
                <CheckCircle2 className="w-3 h-3 text-[var(--success)]" />
              ) : (
                <XCircle className="w-3 h-3 text-[var(--text-muted)]" />
              )}
            </label>
          </Tooltip>

          {/* Feature Units toggle */}
          <Tooltip content="Specify domain-specific units for features (e.g., temperature:degree, price:dollar)">
            <button
              onClick={() => setShowUnitsInput(!showUnitsInput)}
              className={`flex items-center gap-1 text-xs px-2 py-1 rounded transition-colors ${
                showUnitsInput
                  ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)]'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
              }`}
            >
              <Cog className="w-3 h-3" />
              Units
            </button>
          </Tooltip>
        </div>

        {/* Feature Units Input (collapsible) */}
        {showUnitsInput && (
          <div className="flex items-center gap-2 p-3 rounded-lg bg-[var(--bg-secondary)] border border-[var(--border-primary)]">
            <label className="text-xs font-medium text-[var(--text-muted)] whitespace-nowrap">Feature Units:</label>
            <input
              type="text"
              value={featureUnitsText}
              onChange={e => setFeatureUnitsText(e.target.value)}
              placeholder="temperature:degree, price:dollar, distance:mile"
              className="flex-1 text-xs px-2 py-1.5 rounded border border-[var(--border-primary)] bg-[var(--bg-primary)] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]"
            />
            <span className="text-xs text-[var(--text-muted)]">Comma-separated feature:unit pairs</span>
          </div>
        )}
      </div>

      {/* Error */}
      {error && (
        <div className="flex items-center gap-2 p-3 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] text-[var(--destructive-text)] text-sm">
          <AlertCircle className="w-4 h-4 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* LLM Notice when enabled but not available */}
      {enhanceLlm && llmStatus && !llmStatus.available && (
        <div className="flex items-center gap-2 p-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] text-[var(--warning-text)] text-sm">
          <Info className="w-4 h-4 flex-shrink-0" />
          <span>
            LLM enhancement requires an API key. Set <code className="font-mono text-xs bg-[var(--bg-tertiary)] px-1 py-0.5 rounded">ANTHROPIC_API_KEY</code> or <code className="font-mono text-xs bg-[var(--bg-tertiary)] px-1 py-0.5 rounded">OPENAI_API_KEY</code> environment variable on the backend server.
          </span>
        </div>
      )}

      {/* Story Content */}
      {summary && (
        <div className="space-y-4">
          {summary.model_id && (
            <p className="text-xs text-[var(--text-muted)]" data-testid="story-scope">
              Story of <span className="font-mono text-[var(--text-secondary)]">{summary.model_id}</span>
              {summary.group ? ` (${summary.group})` : ''}. Choose another entry in Selected Model
              and generate again for a different model.
            </p>
          )}
          {(summary.notices ?? []).map((notice) => (
            <div
              key={notice}
              role="note"
              data-testid="story-notice"
              className="flex items-center gap-2 p-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] text-[var(--warning-text)] text-sm"
            >
              <Info className="w-4 h-4 flex-shrink-0" />
              <span>{notice}</span>
            </div>
          ))}
          {/* Executive Summary */}
          <Card>
            <CardHeader>
              <div className="flex items-center gap-2">
                <Lightbulb className="w-4 h-4 text-[var(--accent-text)]" />
                <h4 className="text-sm font-semibold text-[var(--text-primary)]">Executive Summary</h4>
              </div>
            </CardHeader>
            <CardContent className="p-4">
              <NarrativeText text={cleanedExecutiveSummary || 'No executive summary available.'} />
              {summary.performance && Object.keys(summary.performance).length > 0 && (
                <div className="mt-3 flex flex-wrap gap-3">
                  {Object.entries(summary.performance).map(([metric, value]) => (
                    <div key={metric} className="px-3 py-1.5 rounded-full bg-[var(--bg-tertiary)] text-xs">
                      <span className="text-[var(--text-muted)]">{metric}: </span>
                      <span className="font-medium text-[var(--text-primary)]">
                        {typeof value === 'number' ? value.toFixed(4) : value}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>

          {/* HOW THE MODEL WORKS */}
          {summary.model_mechanism && (
            <Card>
              <CardHeader>
                <div className="flex items-center gap-2">
                  <Cog className="w-4 h-4 text-[var(--accent-text)]" />
                  <h4 className="text-sm font-semibold text-[var(--text-primary)]">How the Model Works</h4>
                </div>
              </CardHeader>
              <CardContent className="p-4">
                <NarrativeText text={summary.model_mechanism} />
              </CardContent>
            </Card>
          )}

          {/* Key Drivers + Feature Importance */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {/* Key Drivers with Percentages */}
            <Card>
              <CardHeader>
                <div className="flex items-center gap-2">
                  <TrendingUp className="w-4 h-4 text-[var(--accent-text)]" />
                  <h4 className="text-sm font-semibold text-[var(--text-primary)]">Key Drivers</h4>
                </div>
              </CardHeader>
              <CardContent className="p-4">
                {summary.key_drivers && summary.key_drivers.length > 0 ? (
                  <ul className="space-y-2">
                    {summary.key_drivers.map((driver, i) => {
                      const pct = summary.key_driver_percentages?.[driver];
                      const causalInfo = causalClassifications.find(c => c.feature === driver);
                      return (
                        <li key={i} className="flex items-center gap-2 text-sm text-[var(--text-secondary)]">
                          <span className="mt-0.5 w-1.5 h-1.5 rounded-full bg-[var(--accent-text)] flex-shrink-0" />
                          <span className="flex-1">
                            {driver}
                            {causalInfo?.classification === 'causal' && (
                              <span className="ml-1.5 inline-block px-1.5 py-0.5 rounded-full text-xs font-semibold bg-[color-mix(in_srgb,var(--success)_15%,transparent)] text-[var(--success-text)]">
                                CAUSAL
                              </span>
                            )}
                            {causalInfo?.classification === 'predictive' && (
                              <span className="ml-1.5 inline-block px-1.5 py-0.5 rounded-full text-xs font-semibold bg-[color-mix(in_srgb,var(--info)_15%,transparent)] text-[var(--info-text)]">
                                PREDICTIVE
                              </span>
                            )}
                          </span>
                          {pct != null && (
                            <span className="text-xs font-mono px-2 py-0.5 rounded-full bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] text-[var(--accent-text)]">
                              {pct.toFixed(1)}%
                            </span>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                ) : (
                  <p className="text-sm text-[var(--text-muted)]">No key drivers available.</p>
                )}
              </CardContent>
            </Card>

            {/* Feature Importance Chart */}
            <Card>
              <CardHeader>
                <div className="flex items-center gap-2">
                  <BarChart3 className="w-4 h-4 text-[var(--accent-text)]" />
                  <h4 className="text-sm font-semibold text-[var(--text-primary)]">Feature Importance</h4>
                </div>
              </CardHeader>
              <CardContent className="p-4">
                {importanceChartData ? (
                  <Plot
                    data={importanceChartData.data}
                    layout={importanceChartData.layout}
                    config={{ responsive: true, displayModeBar: false }}
                    style={{ width: '100%' }}
                  />
                ) : (
                  <div className="flex items-center justify-center py-8 text-[var(--text-muted)] text-sm">
                    No feature importance data available.
                  </div>
                )}

                {/* Feature table below chart */}
                {features.length > 0 && (
                  <div className="mt-3 overflow-x-auto max-h-48 overflow-y-auto">
                    <table className="w-full text-xs">
                      <thead>
                        <tr className="border-b border-[var(--border-primary)]">
                          <th className="text-left py-1.5 px-2 text-[var(--text-muted)]">Feature</th>
                          <th className="text-right py-1.5 px-2 text-[var(--text-muted)]">Importance (%)</th>
                          <th className="text-center py-1.5 px-2 text-[var(--text-muted)]">Category</th>
                        </tr>
                      </thead>
                      <tbody>
                        {features.map(f => (
                          <tr key={f.feature} className="border-b border-[var(--border-primary)] last:border-0">
                            <td className="py-1 px-2 text-[var(--text-primary)]">
                              {f.feature}
                              {f.is_binary && (
                                <span className="ml-1.5 inline-block px-1 py-0.5 rounded text-xs font-medium bg-[color-mix(in_srgb,var(--info)_10%,transparent)] text-[var(--info-text)]">
                                  0/1
                                </span>
                              )}
                            </td>
                            <td className="py-1 px-2 text-right font-mono text-[var(--text-secondary)]">
                              {f.percentage_importance != null
                                ? `${f.percentage_importance.toFixed(1)}%`
                                : f.importance.toFixed(4)
                              }
                            </td>
                            <td className="py-1 px-2 text-center">
                              <span className={`inline-block px-1.5 py-0.5 rounded-full text-xs ${
                                f.category === 'critical'
                                  ? 'bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] text-[var(--destructive-text)]'
                                  : f.category === 'moderate'
                                  ? 'bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] text-[var(--warning-text)]'
                                  : 'bg-[color-mix(in_srgb,var(--success)_10%,transparent)] text-[var(--success-text)]'
                              }`}>
                                {f.category}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          {/* Feature Stories Accordion */}
          {storyId && (
            <Card>
              <CardHeader>
                <div className="flex items-center justify-between w-full">
                  <div className="flex items-center gap-2">
                    <MessageSquare className="w-4 h-4 text-[var(--accent-text)]" />
                    <h4 className="text-sm font-semibold text-[var(--text-primary)]">Feature Stories</h4>
                  </div>
                  {featureStories.length === 0 && !featureStoriesLoading && (
                    <Button
                      variant="outline"
                      onClick={handleGenerateFeatureStories}
                      disabled={featureStoriesLoading}
                    >
                      {featureStoriesLoading ? (
                        <>
                          <Loader2 className="w-3 h-3 mr-1.5 animate-spin" />
                          Loading...
                        </>
                      ) : (
                        'Generate Feature Stories'
                      )}
                    </Button>
                  )}
                </div>
              </CardHeader>
              <CardContent className="p-4">
                {featureStoriesLoading && (
                  <div className="flex items-center justify-center py-6">
                    <Loader2 className="w-5 h-5 animate-spin text-[var(--accent-text)] mr-2" />
                    <span className="text-sm text-[var(--text-muted)]">Generating feature stories...</span>
                  </div>
                )}
                {featureStoriesError && (
                  <div className="flex items-center gap-2 p-3 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] text-[var(--destructive-text)] text-sm">
                    <AlertCircle className="w-4 h-4 flex-shrink-0" />
                    <span>{featureStoriesError}</span>
                  </div>
                )}
                {!featureStoriesLoading && !featureStoriesError && featureStories.length === 0 && (
                  <p className="text-sm text-[var(--text-muted)] text-center py-4">
                    Click &quot;Generate Feature Stories&quot; to create narrative explanations for each feature.
                  </p>
                )}
                {featureStories.length > 0 && (
                  <div className="divide-y divide-[var(--border-primary)]">
                    {featureStories.map(story => (
                      <div key={story.feature}>
                        <button
                          onClick={() => setExpandedStory(
                            expandedStory === story.feature ? null : story.feature
                          )}
                          className="flex items-center gap-2 w-full text-left py-3 px-1 hover:bg-[var(--bg-hover)] rounded transition-colors"
                        >
                          {expandedStory === story.feature ? (
                            <ChevronDown className="w-4 h-4 text-[var(--accent-text)] flex-shrink-0" />
                          ) : (
                            <ChevronRight className="w-4 h-4 text-[var(--text-muted)] flex-shrink-0" />
                          )}
                          <span className="text-sm font-medium text-[var(--text-primary)]">
                            {story.feature}
                          </span>
                        </button>
                        {expandedStory === story.feature && (
                          <div className="pl-7 pb-3">
                            <NarrativeText text={story.narrative} />
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          )}

          {/* Feature Interactions */}
          {storyId && (
            <Card>
              <CardHeader>
                <div className="flex items-center gap-2">
                  <GitBranch className="w-4 h-4 text-[var(--accent-text)]" />
                  <h4 className="text-sm font-semibold text-[var(--text-primary)]">Feature Interactions</h4>
                </div>
              </CardHeader>
              <CardContent className="p-4">
                {interactionsLoading && (
                  <div className="flex items-center justify-center py-6">
                    <Loader2 className="w-5 h-5 animate-spin text-[var(--accent-text)] mr-2" />
                    <span className="text-sm text-[var(--text-muted)]">Loading interactions...</span>
                  </div>
                )}
                {interactionsError && (
                  <div className="flex items-center gap-2 p-3 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] text-[var(--destructive-text)] text-sm">
                    <AlertCircle className="w-4 h-4 flex-shrink-0" />
                    <span>{interactionsError}</span>
                  </div>
                )}
                {!interactionsLoading && !interactionsError && interactions.length === 0 && (
                  <div className="flex items-center justify-center py-6 text-[var(--text-muted)] text-sm">
                    No significant interactions detected.
                  </div>
                )}
                {interactions.length > 0 && (
                  <div className="space-y-4">
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm">
                        <thead>
                          <tr className="border-b border-[var(--border-primary)]">
                            <th className="text-left py-2 px-3 text-[var(--text-muted)] text-xs font-medium">Feature 1</th>
                            <th className="text-left py-2 px-3 text-[var(--text-muted)] text-xs font-medium">Feature 2</th>
                            <th className="text-left py-2 px-3 text-[var(--text-muted)] text-xs font-medium min-w-[120px]">Strength</th>
                            <th className="text-center py-2 px-3 text-[var(--text-muted)] text-xs font-medium">Type</th>
                          </tr>
                        </thead>
                        <tbody>
                          {interactions.map((ix, i) => (
                            <tr key={i} className="border-b border-[var(--border-primary)] last:border-0">
                              <td className="py-2 px-3 text-[var(--text-primary)]">{ix.feature1}</td>
                              <td className="py-2 px-3 text-[var(--text-primary)]">{ix.feature2}</td>
                              <td className="py-2 px-3">
                                <div className="flex items-center gap-2">
                                  <div className="flex-1 h-2 rounded-full bg-[var(--bg-tertiary)] overflow-hidden">
                                    <div
                                      className="h-full rounded-full bg-[var(--accent-text)]"
                                      style={{ width: `${Math.min(Math.abs(ix.interaction_strength) * 100, 100)}%` }}
                                    />
                                  </div>
                                  <span className="text-xs font-mono text-[var(--text-secondary)] w-12 text-right">
                                    {ix.interaction_strength.toFixed(2)}
                                  </span>
                                </div>
                              </td>
                              <td className="py-2 px-3 text-center">
                                {ix.interaction_type ? (
                                  <span className={`inline-block px-2 py-0.5 rounded-full text-xs font-medium ${
                                    ix.interaction_type === 'amplifying'
                                      ? 'bg-[color-mix(in_srgb,var(--success)_10%,transparent)] text-[var(--success-text)]'
                                      : ix.interaction_type === 'dampening'
                                      ? 'bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] text-[var(--warning-text)]'
                                      : 'bg-[color-mix(in_srgb,var(--info)_10%,transparent)] text-[var(--info-text)]'
                                  }`}>
                                    {ix.interaction_type}
                                  </span>
                                ) : (
                                  <span className="text-xs text-[var(--text-muted)]">--</span>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    {/* Show narratives below the table if any exist */}
                    {interactions.some(ix => ix.narrative) && (
                      <div className="space-y-2 pt-2 border-t border-[var(--border-primary)]">
                        {interactions.filter(ix => ix.narrative).map((ix, i) => (
                          <p key={i} className="text-sm text-[var(--text-secondary)] italic leading-relaxed">
                            <span className="font-medium not-italic text-[var(--text-primary)]">
                              {ix.feature1} + {ix.feature2}:
                            </span>{' '}
                            {ix.narrative}
                          </p>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </CardContent>
            </Card>
          )}

          {/* Residual Patterns & Strengths/Limitations */}
          {(summary.residual_patterns || summary.strengths_limitations) && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {summary.residual_patterns && (
                <Card>
                  <CardHeader>
                    <div className="flex items-center gap-2">
                      <Activity className="w-4 h-4 text-[var(--accent-text)]" />
                      <h4 className="text-sm font-semibold text-[var(--text-primary)]">Residual Patterns</h4>
                    </div>
                  </CardHeader>
                  <CardContent className="p-4">
                    <NarrativeText text={summary.residual_patterns} />
                  </CardContent>
                </Card>
              )}
              {summary.strengths_limitations && (
                <Card>
                  <CardHeader>
                    <div className="flex items-center gap-2">
                      <Zap className="w-4 h-4 text-[var(--accent-text)]" />
                      <h4 className="text-sm font-semibold text-[var(--text-primary)]">Strengths & Limitations</h4>
                    </div>
                  </CardHeader>
                  <CardContent className="p-4">
                    <NarrativeText text={summary.strengths_limitations} />
                  </CardContent>
                </Card>
              )}
            </div>
          )}

          {/* Feature Relationships */}
          {relationships.length > 0 && (
            <Card>
              <CardHeader>
                <div className="flex items-center justify-between w-full">
                  <div className="flex items-center gap-2">
                    <TrendingUp className="w-4 h-4 text-[var(--accent-text)]" />
                    <h4 className="text-sm font-semibold text-[var(--text-primary)]">Feature Relationships</h4>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="w-40">
                      <Select
                        aria-label="Feature for relationship plot"
                        options={featureOptions}
                        value={selectedFeature}
                        onChange={v => setSelectedFeature(v)}
                      />
                    </div>
                    <div className="flex rounded-lg overflow-hidden border border-[var(--border-primary)]">
                      {(['PDP', 'ICE', 'ALE'] as RelationshipPlotType[]).map(type => (
                        <button
                          key={type}
                          onClick={() => setPlotType(type)}
                          className={`px-3 py-1.5 text-xs font-medium transition-colors ${
                            plotType === type
                              ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                              : 'bg-[var(--bg-tertiary)] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                          }`}
                        >
                          {type}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </CardHeader>
              <CardContent className="p-4">
                {relationshipChartData ? (
                  <Plot
                    data={relationshipChartData.data}
                    layout={relationshipChartData.layout}
                    config={{ responsive: true, displayModeBar: false }}
                    style={{ width: '100%' }}
                  />
                ) : (
                  <div className="flex items-center justify-center py-8 text-[var(--text-muted)] text-sm">
                    Select a feature to view its relationship plot.
                  </div>
                )}

                {/* Shape type and ICE heterogeneity badges */}
                {selectedRelationship && (selectedRelationship.shape_type || selectedRelationship.ice_description) && (
                  <div className="mt-3 flex flex-wrap gap-2">
                    {selectedRelationship.shape_type && (
                      <span className="inline-flex items-center gap-1 px-2 py-1 rounded-full text-xs bg-[color-mix(in_srgb,var(--info)_10%,transparent)] text-[var(--info-text)]">
                        Shape: {formatShapeType(selectedRelationship.shape_type)}
                      </span>
                    )}
                    {selectedRelationship.ice_description && selectedRelationship.ice_description !== 'homogeneous' && (
                      <span className={`inline-flex items-center gap-1 px-2 py-1 rounded-full text-xs ${
                        selectedRelationship.ice_description === 'highly heterogeneous'
                          ? 'bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] text-[var(--destructive-text)]'
                          : 'bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] text-[var(--warning-text)]'
                      }`}>
                        ICE: {selectedRelationship.ice_description}
                      </span>
                    )}
                  </div>
                )}

                {/* Narrative for selected feature */}
                {selectedRelationship?.narrative && (
                  <p className="mt-3 text-sm text-[var(--text-secondary)] italic">
                    {selectedRelationship.narrative}
                  </p>
                )}
              </CardContent>
            </Card>
          )}

          {/* Causal Disclaimer */}
          {summary.causal_features !== undefined && (
            <div className="flex items-start gap-3 p-4 rounded-lg bg-[color-mix(in_srgb,var(--warning)_5%,transparent)] border border-[color-mix(in_srgb,var(--warning)_20%,transparent)]">
              <AlertTriangle className="w-5 h-5 text-[var(--warning)] flex-shrink-0 mt-0.5" />
              <div>
                <p className="text-sm font-medium text-[var(--warning-text)] mb-1">
                  Causal Disclaimer
                </p>
                <p className="text-sm text-[var(--text-muted)] italic leading-relaxed">
                  Feature importance and relationship plots show statistical associations, not causal effects.
                  Observed correlations may be driven by confounders, reverse causality, or coincidence.
                  Exercise caution when interpreting these results for decision-making.
                </p>
                {summary.causal_features && summary.causal_features.length > 0 && (
                  <p className="mt-2 text-xs text-[var(--text-muted)]">
                    Potentially causal features (user-specified): {summary.causal_features.join(', ')}
                  </p>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Empty State */}
      {!summary && !generating && !error && (
        <Card>
          <CardContent className="p-8">
            <div className="flex flex-col items-center justify-center text-center text-[var(--text-muted)]">
              <BookOpen className="w-12 h-12 mb-4 opacity-30" />
              <p className="text-sm font-medium mb-1">No story generated yet</p>
              <p className="text-xs max-w-sm">
                Configure your audience and analysis options, then click "Generate" to create
                a stakeholder-friendly explanation of your model.
              </p>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
