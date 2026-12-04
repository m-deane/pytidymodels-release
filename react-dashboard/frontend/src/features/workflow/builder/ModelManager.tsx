import { useState, useMemo } from 'react';
import {
  Cpu,
  Plus,
  Trash2,
  ChevronDown,
  ChevronRight,
  Sliders,
  Search,
  } from 'lucide-react';
import { clsx } from 'clsx';
import { Card, CardHeader, CardContent } from '../../../components/ui/Card';
import { Button } from '../../../components/ui/Button';
import { Input } from '../../../components/ui/Input';
import { Select } from '../../../components/ui/Select';
import { Switch } from '../../../components/ui/Switch';
import { Modal } from '../../../components/ui/Modal';
import { Badge } from '../../../components/ui/Badge';
import { GuidedEmptyState } from '../../../components/ui/GuidedEmptyState';

import { toast } from '../../../components/ui/toastStore';

import { useWorkflowStore } from '../../../store/workflowStore';

import { MODEL_CATEGORIES, ALL_MODELS, getModelDefinition, type ModelDefinition } from '../../../data/modelDefinitions';
import { MODEL_TUNE_PRESETS, TUNE_PRESET_OPTIONS } from '../../../data/tunePresets';

import { useOnboardingStore } from '../../../store/onboardingStore';

import { QuickDocsModal, DocsTriggerButton } from '../../../components/workflow/QuickDocsModal';

import { buildModelConfig } from './modelFactory';
import { QuickAddModelChips } from './QuickAddModelChips';
import { useModelAvailability, missingPackagesNote } from './useModelAvailability';
import { toastWithUndo } from './sections';
import { recommendedModelTypes } from './recommendedModels';
import { ModelCompatibilityWarnings } from './ModelCompatibilityWarnings';
import { PredictionAdjustments } from './PredictionAdjustments';

export function ModelManager({
  sheetRequest,
}: {
  /** H-P1-25: opens the gallery as a sheet, leaving the panel as it is. */
  sheetRequest?: number;
} = {}) {
  const { models, addModel, updateModel, removeModel, getAvailableColumns, dataConfig } = useWorkflowStore();
  // 04-H4: column choices for column-valued model params (treatment_col).
  const availableColumns = getAvailableColumns();

  const [showModelPalette, setShowModelPalette] = useState(false);
  const [selectedCategory, setSelectedCategory] = useState<string | null>('__recommended__');
  // H-P1-25: the headline "+ Add model" opens the gallery as a sheet on the
  // Recommended subset. A new request value opens it (derive-during-render, no
  // effect); the user closes it.
  const [showGallerySheet, setShowGallerySheet] = useState(false);
  const [seenSheetRequest, setSeenSheetRequest] = useState(sheetRequest);
  if (sheetRequest !== seenSheetRequest) {
    setSeenSheetRequest(sheetRequest);
    if (sheetRequest != null && sheetRequest > 0 && !showGallerySheet) {
      // Recommended is the first-open default (initial state); a filter the user
      // changed is kept across reopens.
      setShowGallerySheet(true);
    }
  }
  const [modelSearch, setModelSearch] = useState('');
  const availability = useModelAvailability(showModelPalette || showGallerySheet);
  // Model rows start collapsed so the decision (which models, presets) leads;
  // a row's parameters open from its own chevron.
  const [expandedModelId, setExpandedModelId] = useState<string | null>(null);
  const [modelTunePresets, setModelTunePresets] = useState<Record<string, string>>({});
  const [quickDocs, setQuickDocs] = useState<{ type: 'model' | 'step'; itemType: string } | null>(null);

  const applyTunePreset = (modelId: string, modelType: string, presetId: string) => {
    const presetConfig = MODEL_TUNE_PRESETS[modelType];
    if (!presetConfig) return;

    const modelDef = getModelDefinition(modelType);
    if (!modelDef) return;

    const model = models.find(m => m.id === modelId);
    if (!model) return;

    const newParams = modelDef.params.map(paramDef => {
      const existingParam = model.params.find(p => p.name === paramDef.name);
      if (presetId === 'none') {
        return {
          name: paramDef.name,
          value: existingParam?.value ?? paramDef.default,
          tune: false,
          tuneRange: paramDef.tuneRange,
          tuneScale: paramDef.tuneScale,
        };
      }
      const enabledParams = presetConfig[presetId as 'quick' | 'full'] || [];
      const shouldTune = enabledParams.includes(paramDef.name) && !!paramDef.tunable;
      return {
        name: paramDef.name,
        value: existingParam?.value ?? paramDef.default,
        tune: shouldTune,
        tuneRange: existingParam?.tuneRange ?? paramDef.tuneRange,
        tuneScale: existingParam?.tuneScale ?? paramDef.tuneScale,
      };
    });

    updateModel(modelId, { params: newParams });
    // A preset that marks params to tune is a no-op while tuning is off, so turn
    // tuning on with the same defaults the tuning panel's "Turn on tuning" uses.
    const { workflowSetConfig, setWorkflowSetConfig } = useWorkflowStore.getState();
    if (workflowSetConfig.tuningMethod === 'none' && newParams.some((p) => p.tune)) {
      setWorkflowSetConfig({ tuningMethod: 'bayes', tuningMaxIterations: 25 });
    }
    setModelTunePresets(prev => ({ ...prev, [modelId]: presetId }));
  };

  const handleAddModel = (modelDef: ModelDefinition) => {
    const newModel = buildModelConfig(modelDef, models);

    addModel(newModel);
    // addModel re-mints a colliding id, so expand whatever id the store kept.
    const added = useWorkflowStore.getState().models.at(-1);
    if (added) setExpandedModelId(added.id);
    useOnboardingStore.getState().completeMilestone('model_selected');
    setShowModelPalette(false);
    setShowGallerySheet(false);
    setModelSearch('');
  };

  // P1-3: resolve a model slug to its definition and add it via the existing
  // handleAddModel path (used by the empty-state quick-add chips). Falls back to
  // opening the gallery if the model is unavailable, so the chip never dead-ends.
  const quickAddModel = (modelType: string) => {
    const modelDef = getModelDefinition(modelType);
    if (modelDef) {
      handleAddModel(modelDef);
    } else {
      setShowModelPalette(true);
    }
  };

  const hasDate = Boolean(
    dataConfig.columnRoles.some((role) => role.role === 'date') || dataConfig.dateColumn
  );
  const recommendedTypes = recommendedModelTypes(hasDate);

  const filteredModels = useMemo(() => {
    let modelsList = ALL_MODELS;

    // A search term looks across every category; the filter only narrows browsing.
    if (!modelSearch) {
      if (selectedCategory === '__recommended__') {
        modelsList = modelsList.filter((m) => recommendedTypes.includes(m.type));
      } else if (selectedCategory) {
        modelsList = modelsList.filter(m => m.category === selectedCategory);
      }
    }

    if (modelSearch) {
      const search = modelSearch.toLowerCase();
      modelsList = modelsList.filter(m =>
        m.name.toLowerCase().includes(search) ||
        m.type.toLowerCase().includes(search) ||
        m.description.toLowerCase().includes(search)
      );
    }

    return modelsList;
  }, [selectedCategory, modelSearch, recommendedTypes]);

  // Bulk operations
  const handleEnableAllModels = () => {
    models.forEach(m => updateModel(m.id, { enabled: true }));
    toast.success(`Enabled all ${models.length} models`);
  };

  const handleDisableAllModels = () => {
    models.forEach(m => updateModel(m.id, { enabled: false }));
    toast.info(`Disabled all ${models.length} models`);
  };

  // Gallery contents, shared by the inline card and the sheet.
  const galleryBody = (
    <>
            {/* Search and Filter */}
            <div className="space-y-2 mb-4">
              <div className="relative">
                <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-[var(--text-muted)]" />
                <Input
                  placeholder="Search models..."
                  value={modelSearch}
                  onChange={(e) => setModelSearch(e.target.value)}
                  className="pl-10"
                  aria-label="Search models"
                />
              </div>
              <Select
                value={selectedCategory || ''}
                onChange={(value) => setSelectedCategory(value || null)}
                options={[
                  { value: '__recommended__', label: `Recommended (${recommendedTypes.length})` },
                  { value: '', label: 'All categories' },
                  ...MODEL_CATEGORIES.map(c => ({ value: c.name, label: `${c.name} (${c.models.length})` })),
                ]}
                aria-label="Filter models by category"
              />
              {selectedCategory === '__recommended__' && (
                <p className="text-xs text-[var(--muted)]">
                  {hasDate
                    ? 'Matched to this file: a date column and a numeric outcome.'
                    : 'A short set for tabular data. Choose All categories to see the full catalog.'}
                </p>
              )}
            </div>

            {/* Model Grid */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 pb-28 md:pb-0">
              {filteredModels.map(model => {
                const addedCount = models.filter(m => m.type === model.type).length;
                return (
                  <div key={model.type} className="relative">
                    <button
                      onClick={() => handleAddModel(model)}
                      className="w-full flex items-start gap-3 p-3 pr-8 rounded-lg text-left transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] bg-[var(--bg-tertiary)] hover:bg-[var(--bg-hover)]"
                      aria-label={`Add ${model.name} - ${model.description}`}
                    >
                      <Plus className="w-4 h-4 text-[var(--accent-text)] mt-0.5 flex-shrink-0" />
                      <div className="flex-1 min-w-0">
                        <p className="text-sm font-medium text-[var(--text-primary)]">{model.name}</p>
                        <p className="text-xs text-[var(--text-muted)] truncate">{model.description}</p>
                        <div className="flex gap-1 mt-1 flex-wrap">
                          <Badge variant="outline" size="sm">{model.category}</Badge>
                          {model.engines.length > 1 && (
                            <Badge variant="secondary" size="sm">{model.engines.length} engines</Badge>
                          )}
                          {addedCount > 0 && (
                            <Badge variant="default" size="sm" className="bg-[color-mix(in_srgb,var(--success)_20%,transparent)] text-[var(--success-text)]">{addedCount} added</Badge>
                          )}
                          {missingPackagesNote(availability[model.type]) && (
                            <span title="This runtime lacks the package; the model stays selectable but a run may fail until it is installed.">
                              <Badge variant="warning" size="sm">
                                {missingPackagesNote(availability[model.type])}
                              </Badge>
                            </span>
                          )}
                          {model.deprecated && (
                            <span title={model.deprecationMessage}>
                              <Badge
                                variant="default"
                                size="sm"
                                className="bg-[var(--warning)] text-[var(--on-warning)] border border-[var(--warning)]"
                              >
                                Deprecated
                              </Badge>
                            </span>
                          )}
                        </div>
                      </div>
                    </button>
                    {model.deprecated && model.replacedBy && (
                      <div
                        className="px-3 pb-2 text-xs text-[var(--warning-text)] flex items-center gap-1"
                        role="note"
                      >
                        <span>Replaced by</span>
                        <button
                          type="button"
                          className="underline hover:text-[var(--warning-text)]"
                          aria-label={`Switch to ${model.replacedBy}`}
                          onClick={() => {
                            const replacement = ALL_MODELS.find(
                              (m) => m.type === model.replacedBy
                            );
                            if (replacement) handleAddModel(replacement);
                          }}
                        >
                          Switch to {model.replacedBy}
                        </button>
                      </div>
                    )}
                    <div className="absolute top-1.5 right-1.5">
                      <DocsTriggerButton
                        type="model"
                        itemType={model.type}
                        itemName={model.name}
                        onOpen={(t, it) => setQuickDocs({ type: t, itemType: it })}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
            {filteredModels.length === 0 && (
              <p className="mt-3 text-sm text-[var(--on-surface-muted)]">
                No models match. Switch to All categories to see the full catalog.
              </p>
            )}
    </>
  );

  return (
    <div className="space-y-4">
      {/* Toolbar with Add Model and Bulk Operations */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-sm text-[var(--text-muted)]">
          <span className="num">{models.filter(m => m.enabled).length}</span> of <span className="num">{models.length}</span> models enabled
        </p>
        <div className="flex items-center gap-2">
          {models.length > 0 && (
            <>
              <Button
                variant="ghost"
                size="sm"
                onClick={handleEnableAllModels}
                disabled={models.every(m => m.enabled)}
                aria-label="Enable all models"
              >
                Enable All
              </Button>
              <Button
                variant="ghost"
                size="sm"
                onClick={handleDisableAllModels}
                disabled={models.every(m => !m.enabled)}
                aria-label="Disable all models"
              >
                Disable All
              </Button>
            </>
          )}
          <QuickAddModelChips models={models} onAdd={quickAddModel} scope="panel" />
          <Button
            variant={showModelPalette ? 'primary' : 'outline'}
            size="sm"
            onClick={() => setShowModelPalette(!showModelPalette)}
            aria-expanded={showModelPalette}
            aria-label={showModelPalette ? 'Close model gallery' : 'Open model gallery to add models'}
          >
            <Plus className="w-4 h-4 mr-2" />
            {showModelPalette ? 'Close' : 'Add Model'}
          </Button>
        </div>
      </div>

      {/* I8: Model Compatibility Warnings */}
      <ModelCompatibilityWarnings />

      {/* Model Palette */}
      {showModelPalette && (
        <Card>
          <CardHeader>
            <Cpu className="w-5 h-5" />
            Model Gallery
            <Badge variant="info" size="sm" className="ml-auto">
              {selectedCategory === '__recommended__'
                ? `${recommendedTypes.length} recommended`
                : `${ALL_MODELS.length} models`}
            </Badge>
          </CardHeader>
          <CardContent>
            {galleryBody}
          </CardContent>
        </Card>
      )}

      {/* Selected Models List */}
      <div className="space-y-2">
        {/* P1-3: guided empty state — three 1-click quick-adds wired to the
            existing handleAddModel path (no dead-end centred icon card). */}
        {models.length === 0 && (
          <GuidedEmptyState
            icon={<Cpu className="w-4 h-4" />}
            message="No models selected yet. Add a quick starter, or open the gallery above."
            actions={[
              { label: 'Naive baseline', variant: 'outline', onClick: () => quickAddModel('naive_reg') },
              { label: 'XGBoost', variant: 'outline', onClick: () => quickAddModel('boost_tree') },
              { label: 'ARIMA', variant: 'outline', onClick: () => quickAddModel('arima_reg') },
            ]}
          />
        )}
        {models.map(model => {
          const modelDef = getModelDefinition(model.type);
          const isExpanded = expandedModelId === model.id;
          const tunableParams = model.params.filter(p => p.tune);

          return (
            <div
              key={model.id}
              className={`
                rounded-lg border transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]
                ${model.enabled
                  ? 'border-[var(--border-primary)] bg-[var(--bg-secondary)]'
                  : 'border-[var(--border-secondary)] bg-[var(--bg-tertiary)] opacity-60'
                }
              `}
            >
              {/* Model Header */}
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 p-3">
                <button
                  onClick={() => setExpandedModelId(isExpanded ? null : model.id)}
                  className="shell-hit inline-flex items-center justify-center p-1"
                  aria-label={`${isExpanded ? 'Collapse' : 'Expand'} ${model.name} parameters`}
                  aria-expanded={isExpanded}
                >
                  {isExpanded ? <ChevronDown className="w-4 h-4" aria-hidden="true" /> : <ChevronRight className="w-4 h-4" aria-hidden="true" />}
                </button>

                <Cpu className={`w-5 h-5 ${model.enabled ? 'text-[var(--accent-text)]' : 'text-[var(--text-muted)]'}`} />

                <div className="flex-1 min-w-[10rem]">
                  <div className="flex flex-wrap items-center gap-2">
                    <p className="font-medium text-[var(--text-primary)]">{model.name}</p>
                    <Badge variant="outline" size="sm">{model.engine}</Badge>
                    {tunableParams.length > 0 && (
                      <Badge variant="warning" size="sm">
                        <Sliders className="w-3 h-3 mr-1" />
                        {tunableParams.length} tunable
                      </Badge>
                    )}
                    <DocsTriggerButton
                      type="model"
                      itemType={model.type}
                      itemName={model.name}
                      onOpen={(t, it) => setQuickDocs({ type: t, itemType: it })}
                    />
                  </div>
                  {/* P1-8: plain-English description as the subtitle; the raw
                      model.type slug is demoted to a mono badge in the expanded
                      row (below) so it stays reachable without dominating. */}
                  <p className="text-xs text-[var(--text-muted)]">
                    {modelDef?.description ?? model.type}
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  <Switch
                    checked={model.enabled}
                    onChange={(checked) => updateModel(model.id, { enabled: checked })}
                    size="sm"
                  />
                  <button
                    onClick={() => {
                      // H-P1-23: keep the single tap, add Undo (restores position).
                      const snapshot = models;
                      removeModel(model.id);
                      toastWithUndo(`Removed ${model.name}`, () => useWorkflowStore.getState().setModels(snapshot));
                    }}
                    className="shell-hit inline-flex items-center justify-center p-1.5 rounded hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--text-muted)] hover:text-[var(--destructive-text)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
                    aria-label={`Remove ${model.name} model`}
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              </div>

              {/* Model Parameters (expanded) */}
              {isExpanded && modelDef && (
                <div className="px-4 pb-4 pt-2 border-t border-[var(--border-secondary)]">
                  {/* P1-8: the raw model.type slug, demoted here as a mono badge
                      (the subtitle now carries the plain-English description). */}
                  <div className="mb-3 flex items-center gap-2">
                    <span className="text-xs uppercase tracking-wider text-[var(--text-muted)]">Type</span>
                    <Badge variant="outline" size="sm" className="font-mono">{model.type}</Badge>
                  </div>
                  {/* H-P1-22: tune presets live in the expanded row, not the header, so the
                    name column keeps its width in the half-width Code pane. */}
                {MODEL_TUNE_PRESETS[model.type] && (
                  <div className="flex items-center gap-0.5">
                    {TUNE_PRESET_OPTIONS.map(preset => {
                      const activePreset = modelTunePresets[model.id] || 'none';
                      const isActive = activePreset === preset.id;
                      return (
                        <button
                          key={preset.id}
                          onClick={() => applyTunePreset(model.id, model.type, preset.id)}
                          className={`shell-hit px-2 py-0.5 rounded text-xs font-medium border transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] ${
                            isActive
                              ? 'bg-[color-mix(in_srgb,var(--primary)_20%,transparent)] border-[color-mix(in_srgb,var(--primary)_50%,transparent)] text-[var(--accent-text)]'
                              : 'bg-[var(--bg-tertiary)] border-[var(--border-secondary)] text-[var(--text-muted)] hover:border-[var(--border-primary)] hover:text-[var(--text-secondary)]'
                          }`}
                          title={preset.description}
                          aria-label={`${preset.label} tuning for ${model.name}`}
                          aria-pressed={isActive}
                        >
                          {preset.label}
                        </button>
                      );
                    })}
                  </div>
                )}
                  {/* Engine Selection */}
                  {modelDef.engines.length > 1 && (
                    <div className="mb-4">
                      <label className="text-xs text-[var(--text-muted)] mb-1 block">Engine</label>
                      <Select
                        value={model.engine}
                        onChange={(value) => updateModel(model.id, { engine: value })}
                        options={modelDef.engines.map(e => ({ value: e.name, label: `${e.label} (${e.package})` }))}
                        className="w-full"
                      />
                    </div>
                  )}

                  {/* Parameters */}
                  {modelDef.params.length > 0 && (
                    <div className="space-y-3">
                      <p className="text-xs text-[var(--text-muted)] font-medium uppercase tracking-wider">Parameters</p>
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                        {modelDef.params
                          .filter(
                            (paramDef) =>
                              !(paramDef.unsupportedEngines || []).includes(model.engine),
                          )
                          .map(paramDef => {
                          const param = model.params.find(p => p.name === paramDef.name);
                          const value = param?.value ?? paramDef.default;
                          const isTuning = param?.tune ?? false;

                          // Hide tune toggle for ARIMA order params when auto_arima engine is selected
                          const ARIMA_ORDER_PARAMS = ['non_seasonal_ar', 'non_seasonal_differences', 'non_seasonal_ma', 'seasonal_ar', 'seasonal_differences', 'seasonal_ma'];
                          const isAutoArimaOrderParam = model.engine.includes('auto_arima') && ARIMA_ORDER_PARAMS.includes(paramDef.name);
                          const showTuneToggle = paramDef.tunable && !isAutoArimaOrderParam;

                          return (
                            <div key={paramDef.name} className="space-y-1">
                              <div className="flex items-center justify-between">
                                <label className="text-xs text-[var(--text-secondary)]">{paramDef.label}</label>
                                {showTuneToggle && (
                                  <div className="flex items-center gap-1">
                                    <span className="text-xs text-[var(--text-muted)]">Tune</span>
                                    <Switch
                                      checked={isTuning}
                                      onChange={(checked) => {
                                        const newParams = model.params.map(p =>
                                          p.name === paramDef.name ? { ...p, tune: checked } : p
                                        );
                                        if (!param) {
                                          newParams.push({
                                            name: paramDef.name,
                                            value: paramDef.default,
                                            tune: checked,
                                            tuneRange: paramDef.tuneRange,
                                            tuneScale: paramDef.tuneScale,
                                          });
                                        }
                                        updateModel(model.id, { params: newParams });
                                      }}
                                      size="sm"
                                    />
                                  </div>
                                )}
                              </div>

                              {isTuning ? (() => {
                                // R-2: live cross-field validation + on-blur clamp.
                                const tuneMin = param?.tuneRange?.[0] ?? paramDef.tuneRange?.[0] ?? 0;
                                const tuneMax = param?.tuneRange?.[1] ?? paramDef.tuneRange?.[1] ?? 1;
                                const rangeInvalid = Number.isFinite(tuneMin) && Number.isFinite(tuneMax) && tuneMin > tuneMax;
                                const rangeErrorId = `tune-range-error-${model.id}-${paramDef.name}`;
                                const writeRange = (next: [number, number]) => {
                                  const newParams = model.params.map(p =>
                                    p.name === paramDef.name ? { ...p, tuneRange: next } : p
                                  );
                                  if (!param) {
                                    newParams.push({
                                      name: paramDef.name,
                                      value: paramDef.default,
                                      tune: true,
                                      tuneRange: next,
                                      tuneScale: paramDef.tuneScale,
                                    });
                                  }
                                  updateModel(model.id, { params: newParams });
                                };
                                return (
                                <div className="space-y-1">
                                <div className={clsx(
                                  'flex items-center gap-1.5 px-2 py-1.5 rounded border',
                                  rangeInvalid
                                    ? 'bg-[color-mix(in_srgb,var(--destructive)_12%,transparent)] border-[color-mix(in_srgb,var(--destructive)_45%,transparent)]'
                                    : 'bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border-[color-mix(in_srgb,var(--warning)_20%,transparent)]',
                                )}>
                                  <Sliders className="w-3 h-3 text-[var(--warning)] flex-shrink-0" />
                                  <input
                                    type="number"
                                    value={tuneMin}
                                    onChange={(e) => writeRange([parseFloat(e.target.value), tuneMax] as [number, number])}
                                    onBlur={(e) => {
                                      // Clamp: min may not exceed max.
                                      const v = parseFloat(e.target.value);
                                      if (Number.isFinite(v) && Number.isFinite(tuneMax) && v > tuneMax) {
                                        writeRange([tuneMax, tuneMax] as [number, number]);
                                      }
                                    }}
                                    step={paramDef.step ?? (paramDef.tuneScale === 'log' ? 0.001 : 1)}
                                    className="num shell-hit w-16 px-1.5 py-0.5 text-xs rounded bg-[color-mix(in_srgb,var(--warning)_15%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)] text-[var(--warning-text)] focus:outline-none focus:ring-1 focus:ring-[var(--warning)] [appearance:textfield] [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none"
                                    aria-label={`${paramDef.label} tune min`}
                                    aria-invalid={rangeInvalid || undefined}
                                    aria-describedby={rangeInvalid ? rangeErrorId : undefined}
                                  />
                                  <span className="text-xs text-[var(--warning-text)]">&ndash;</span>
                                  <input
                                    type="number"
                                    value={tuneMax}
                                    onChange={(e) => writeRange([tuneMin, parseFloat(e.target.value)] as [number, number])}
                                    onBlur={(e) => {
                                      // Clamp: max may not fall below min.
                                      const v = parseFloat(e.target.value);
                                      if (Number.isFinite(v) && Number.isFinite(tuneMin) && v < tuneMin) {
                                        writeRange([tuneMin, tuneMin] as [number, number]);
                                      }
                                    }}
                                    step={paramDef.step ?? (paramDef.tuneScale === 'log' ? 0.001 : 1)}
                                    className="num shell-hit w-16 px-1.5 py-0.5 text-xs rounded bg-[color-mix(in_srgb,var(--warning)_15%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)] text-[var(--warning-text)] focus:outline-none focus:ring-1 focus:ring-[var(--warning)] [appearance:textfield] [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none"
                                    aria-label={`${paramDef.label} tune max`}
                                    aria-invalid={rangeInvalid || undefined}
                                    aria-describedby={rangeInvalid ? rangeErrorId : undefined}
                                  />
                                  {paramDef.tuneScale && (
                                    <span className="text-xs px-1 py-0.5 rounded bg-[color-mix(in_srgb,var(--warning)_20%,transparent)] text-[var(--warning-text)] flex-shrink-0">{paramDef.tuneScale}</span>
                                  )}
                                </div>
                                {rangeInvalid && (
                                  <p id={rangeErrorId} className="text-xs text-[var(--destructive-text)]" role="alert">
                                    Min must be ≤ max
                                  </p>
                                )}
                                </div>
                                );
                              })() : paramDef.type === 'select' ? (
                                <Select
                                  value={value as string}
                                  onChange={(v) => {
                                    const newParams = model.params.map(p =>
                                      p.name === paramDef.name ? { ...p, value: v } : p
                                    );
                                    if (!param) {
                                      newParams.push({ name: paramDef.name, value: v, tune: false });
                                    }
                                    updateModel(model.id, { params: newParams });
                                  }}
                                  options={paramDef.options || []}
                                  className="w-full text-xs"
                                />
                              ) : paramDef.type === 'boolean' ? (
                                // Overfit-relevant booleans (e.g. exp_smoothing damping)
                                // ship with NO static default: when untouched, `value` is
                                // undefined → the config omits the param → the executor sends
                                // None → the library resolves a length-adaptive value at fit
                                // time. The "Auto" tag advertises that state; once the user
                                // toggles, an explicit true/false overrides the resolver.
                                <div className="flex items-center gap-2">
                                  <Switch
                                    checked={(value ?? false) as boolean}
                                    onChange={(v) => {
                                      const newParams = model.params.map(p =>
                                        p.name === paramDef.name ? { ...p, value: v } : p
                                      );
                                      if (!param) {
                                        newParams.push({ name: paramDef.name, value: v, tune: false });
                                      }
                                      updateModel(model.id, { params: newParams });
                                    }}
                                    size="sm"
                                  />
                                  {value === undefined && paramDef.default === undefined && (
                                    <span className="text-xs px-1 py-0.5 rounded bg-[var(--bg-tertiary)] text-[var(--text-muted)]">Auto</span>
                                  )}
                                </div>
                              ) : paramDef.name === 'treatment_col' ? (
                                // 04-H4: treatment column picker for causal
                                // models — choose from the uploaded data's
                                // columns instead of free-typing a name.
                                <Select
                                  value={(value as string) ?? ''}
                                  onChange={(v) => {
                                    const newParams = model.params.map(p =>
                                      p.name === paramDef.name ? { ...p, value: v } : p
                                    );
                                    if (!param) {
                                      newParams.push({ name: paramDef.name, value: v, tune: false });
                                    }
                                    updateModel(model.id, { params: newParams });
                                  }}
                                  options={[
                                    { value: '', label: 'Select column…' },
                                    ...availableColumns
                                      .filter(c => c.name !== dataConfig.outcomeColumn && c.name !== dataConfig.dateColumn)
                                      .map(c => ({ value: c.name, label: c.name })),
                                  ]}
                                  className="w-full text-xs"
                                />
                              ) : paramDef.type === 'string' ? (
                                <Input
                                  type="text"
                                  value={(value as string) ?? ''}
                                  onChange={(e) => {
                                    const v = e.target.value;
                                    const newParams = model.params.map(p =>
                                      p.name === paramDef.name ? { ...p, value: v } : p
                                    );
                                    if (!param) {
                                      newParams.push({ name: paramDef.name, value: v, tune: false });
                                    }
                                    updateModel(model.id, { params: newParams });
                                  }}
                                  className="w-full text-xs"
                                />
                              ) : (
                                <Input
                                  type="number"
                                  value={value as number}
                                  onChange={(e) => {
                                    const v = paramDef.type === 'integer' ? parseInt(e.target.value, 10) : parseFloat(e.target.value);
                                    const newParams = model.params.map(p =>
                                      p.name === paramDef.name ? { ...p, value: v } : p
                                    );
                                    if (!param) {
                                      newParams.push({ name: paramDef.name, value: v, tune: false });
                                    }
                                    updateModel(model.id, { params: newParams });
                                  }}
                                  min={paramDef.min}
                                  max={paramDef.max}
                                  step={paramDef.type === 'integer' ? (paramDef.step ?? 1) : paramDef.step}
                                  // Overfit-relevant params ship with NO static default so a blank
                                  // field sends None to the library, which resolves a
                                  // frequency/length-aware conservative value at fit time
                                  // (single source of truth = py_parsnip resolve_default_params).
                                  // The placeholder advertises that auto behaviour; the description
                                  // states the conservative baseline the resolver targets.
                                  placeholder={paramDef.default === undefined ? 'Auto' : undefined}
                                  className="w-full text-xs"
                                />
                              )}

                              {paramDef.description && (
                                <p className="text-xs text-[var(--text-muted)]">{paramDef.description}</p>
                              )}
                              {isAutoArimaOrderParam && (
                                <p className="text-xs text-[var(--info-text)] italic">Auto ARIMA will search up to this value</p>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Expected signs and post-processing come AFTER the model list so the
          common path (which models) leads; both sit in one collapsible group. */}
      <PredictionAdjustments />

      {/* H-P1-25: gallery sheet. */}
      <Modal
        isOpen={showGallerySheet}
        onClose={() => setShowGallerySheet(false)}
        title="Add a model"
        size="lg"
      >
        {galleryBody}
      </Modal>

      {/* Quick Docs Modal */}
      {quickDocs && (
        <QuickDocsModal
          type={quickDocs.type}
          itemType={quickDocs.itemType}
          isOpen={true}
          onClose={() => setQuickDocs(null)}
        />
      )}
    </div>
  );
}

// ============================================
// WorkflowSet Configuration Component
// ============================================

