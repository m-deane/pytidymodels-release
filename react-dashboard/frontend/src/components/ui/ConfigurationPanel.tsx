/**
 * Configuration Import/Export Panel
 * Allows expert users to save and load workflow configurations
 */

import { useState, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { sheetSpring } from '../../motion/springs';
import {
  Download,
  Upload,
  FileJson,
  X,
  Check,
  AlertTriangle,
  Copy,
  FileText,
  Settings2,
} from 'lucide-react';
import { useWorkflowStore } from '../../store/workflowStore';
import { useDialogA11y } from '../../hooks/useDialogA11y';
import {
  exportConfig,
  downloadConfig,
  readConfigFile,
  getCuratedPresetTemplates,
  type ExportedConfig,
  type ImportResult,
  type CuratedPresetTemplate,
} from '../../utils/configExport';

interface ConfigurationPanelProps {
  isOpen: boolean;
  onClose: () => void;
}

export function ConfigurationPanel({ isOpen, onClose }: ConfigurationPanelProps) {
  const [activeTab, setActiveTab] = useState<'export' | 'import' | 'templates'>('export');
  const [exportName, setExportName] = useState('');
  const [exportDescription, setExportDescription] = useState('');
  const [importResult, setImportResult] = useState<ImportResult | null>(null);
  const [importPreview, setImportPreview] = useState<ExportedConfig | null>(null);
  const [copied, setCopied] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Accessible-dialog behaviour: focus trap + restore + Escape (roadmap Phase 4 #6).
  const { dialogRef } = useDialogA11y<HTMLDivElement>({ isOpen, onClose });

  // Get current configuration from store
  const {
    recipes,
    models,
    workflowSetConfig,
    cvConfig,
    timeSeriesSplitConfig,
    conformalConfig,
    metricWeights,
    dataConfig,
    // Setters for import
    addRecipe,
    removeRecipe,
    addModel,
    removeModel,
    setWorkflowSetConfig,
    setCVConfig,
    setTimeSeriesSplitConfig,
    setConformalConfig,
    setMetricWeights,
    setDataConfig,
  } = useWorkflowStore();

  // Export current configuration
  const handleExport = () => {
    const config = exportConfig({
      recipes,
      models,
      workflowSetConfig,
      cvConfig,
      timeSeriesSplitConfig,
      conformalConfig,
      metricWeights,
      columnRoles: dataConfig.columnRoles,
      trainTestSplit: dataConfig.trainTestSplit,
      splitType: dataConfig.splitType,
      asOf: dataConfig.asOf,
      name: exportName || workflowSetConfig.name,
      description: exportDescription,
    });
    downloadConfig(config);
  };

  // Copy configuration to clipboard
  const handleCopyToClipboard = async () => {
    const config = exportConfig({
      recipes,
      models,
      workflowSetConfig,
      cvConfig,
      timeSeriesSplitConfig,
      conformalConfig,
      metricWeights,
      columnRoles: dataConfig.columnRoles,
      trainTestSplit: dataConfig.trainTestSplit,
      splitType: dataConfig.splitType,
      asOf: dataConfig.asOf,
      name: exportName || workflowSetConfig.name,
      description: exportDescription,
    });
    await navigator.clipboard.writeText(JSON.stringify(config, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  // Handle file selection for import
  const handleFileSelect = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const result = await readConfigFile(file);
    setImportResult(result);
    if (result.success && result.config) {
      setImportPreview(result.config);
    } else {
      setImportPreview(null);
    }

    // Reset file input
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  // Apply imported configuration
  const handleApplyImport = () => {
    if (!importPreview) return;

    // Clear existing recipes and models (except defaults)
    recipes.forEach((r) => removeRecipe(r.id));
    models.forEach((m) => removeModel(m.id));

    // Add imported recipes
    importPreview.recipes.forEach((recipe) => addRecipe(recipe));

    // Add imported models
    importPreview.models.forEach((model) => addModel(model));

    // Set configurations
    setWorkflowSetConfig(importPreview.workflowSetConfig);
    setCVConfig(importPreview.cvConfig);
    setTimeSeriesSplitConfig(importPreview.timeSeriesSplitConfig);
    setConformalConfig(importPreview.conformalConfig);
    setMetricWeights(importPreview.metricWeights);

    // Set data config if available
    if (importPreview.columnRoles || importPreview.trainTestSplit || importPreview.splitType || importPreview.asOf) {
      setDataConfig({
        ...(importPreview.columnRoles && { columnRoles: importPreview.columnRoles }),
        ...(importPreview.trainTestSplit && { trainTestSplit: importPreview.trainTestSplit }),
        ...(importPreview.splitType && { splitType: importPreview.splitType }),
        ...(importPreview.asOf && { asOf: importPreview.asOf }),
      });
    }

    // Reset state and close
    setImportResult(null);
    setImportPreview(null);
    onClose();
  };

  // C3: curated presets are now sourced THROUGH the unified template store
  // (getCuratedPresetTemplates projects CONFIG_TEMPLATES into the same
  // `{type:'preset'}` entries the unified read folds in), so the curated presets
  // and user-saved templates coexist under one schema with no preset lost. The
  // apply path is unchanged — it reads only `template.config`.
  const curatedPresets = getCuratedPresetTemplates();

  // Apply template configuration. Accepts the curated-preset shape (structurally
  // compatible with the old CONFIG_TEMPLATES entry: same `{name, description,
  // config}` fields); the apply behavior is identical.
  const handleApplyTemplate = (template: CuratedPresetTemplate) => {
    const config = template.config;

    // Clear existing recipes and models
    recipes.forEach((r) => removeRecipe(r.id));
    models.forEach((m) => removeModel(m.id));

    // Add template recipes
    if (config.recipes) {
      config.recipes.forEach((recipe) => addRecipe(recipe));
    }

    // Add template models
    if (config.models) {
      config.models.forEach((model) => addModel(model));
    }

    // Set configurations
    if (config.workflowSetConfig) {
      setWorkflowSetConfig(config.workflowSetConfig);
    }
    if (config.conformalConfig) {
      setConformalConfig(config.conformalConfig);
    }

    onClose();
  };

  return (
    <AnimatePresence>
      {isOpen && (
        <>
          {/* Backdrop */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
            transition={sheetSpring}
            className="fixed inset-0 z-[var(--z-modal)] bg-[var(--scrim)] backdrop-blur-sm"
            aria-hidden="true"
          />

          {/* Panel */}
          <div className="fixed inset-0 z-[var(--z-modal)] overflow-y-auto">
            <div className="overlay-safe-pad flex min-h-full items-center justify-center">
              <motion.div
                ref={dialogRef}
                role="dialog"
                aria-modal="true"
                aria-labelledby="config-panel-title"
                tabIndex={-1}
                initial={{ opacity: 0, scale: 0.96, y: 0 }}
                animate={{ opacity: 1, scale: 1, y: 0 }}
                exit={{ opacity: 0, scale: 0.96, y: 0 }}
                transition={sheetSpring}
                className="glass-modal relative w-full max-w-[40rem] rounded-[var(--radius-sheet,20px)] focus:outline-none"
              >
                {/* Header */}
                <div className="flex items-center justify-between px-6 py-4 border-b border-[var(--border-primary)]">
                  <div className="flex items-center gap-3">
                    <div className="p-2 rounded-lg bg-[color-mix(in_srgb,var(--info)_20%,transparent)]">
                      <Settings2 className="w-5 h-5 text-[var(--info)]" />
                    </div>
                    <h2
                      id="config-panel-title"
                      className="text-lg font-semibold text-[var(--text-primary)]"
                    >
                      Configuration Manager
                    </h2>
                  </div>
                  <button
                    onClick={onClose}
                    className="shell-hit inline-flex items-center justify-center p-2 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)] transition-colors"
                    aria-label="Close"
                  >
                    <X className="w-5 h-5" />
                  </button>
                </div>

                {/* Tabs */}
                <div className="flex border-b border-[var(--border-primary)]">
                  {(['export', 'import', 'templates'] as const).map((tab) => (
                    <button
                      key={tab}
                      onClick={() => setActiveTab(tab)}
                      className={`flex-1 px-4 py-3 text-sm font-medium transition-colors ${
                        activeTab === tab
                          ? 'text-[var(--accent-text)] border-b-2 border-[var(--accent-text)] bg-[color-mix(in_srgb,var(--accent-text)_5%,transparent)]'
                          : 'text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)]'
                      }`}
                    >
                      {tab === 'export' && <Download className="w-4 h-4 inline mr-2" />}
                      {tab === 'import' && <Upload className="w-4 h-4 inline mr-2" />}
                      {tab === 'templates' && <FileText className="w-4 h-4 inline mr-2" />}
                      {tab.charAt(0).toUpperCase() + tab.slice(1)}
                    </button>
                  ))}
                </div>

                {/* Content */}
                <div className="p-6">
                  {/* Export Tab */}
                  {activeTab === 'export' && (
                    <div className="space-y-4">
                      <p className="text-sm text-[var(--text-secondary)]">
                        Export your current workflow configuration to share with others or save for later use.
                      </p>

                      <div className="space-y-3">
                        <div>
                          <label className="block text-sm font-medium text-[var(--text-primary)] mb-1">
                            Configuration Name
                          </label>
                          <input
                            type="text"
                            value={exportName}
                            onChange={(e) => setExportName(e.target.value)}
                            placeholder={workflowSetConfig.name}
                            className="w-full px-3 py-2 rounded-lg bg-[var(--bg-primary)] border border-[var(--border-primary)] text-[var(--text-primary)] placeholder-[var(--text-muted)] focus:outline-none focus:ring-2 focus:ring-[color-mix(in_srgb,var(--ring)_50%,transparent)]"
                          />
                        </div>

                        <div>
                          <label className="block text-sm font-medium text-[var(--text-primary)] mb-1">
                            Description (optional)
                          </label>
                          <textarea
                            value={exportDescription}
                            onChange={(e) => setExportDescription(e.target.value)}
                            placeholder="Describe this configuration..."
                            rows={2}
                            className="w-full px-3 py-2 rounded-lg bg-[var(--bg-primary)] border border-[var(--border-primary)] text-[var(--text-primary)] placeholder-[var(--text-muted)] focus:outline-none focus:ring-2 focus:ring-[color-mix(in_srgb,var(--ring)_50%,transparent)] resize-none"
                          />
                        </div>
                      </div>

                      {/* Summary */}
                      <div className="p-4 rounded-lg bg-[var(--bg-tertiary)] space-y-2">
                        <h4 className="text-sm font-medium text-[var(--text-primary)]">Configuration Summary</h4>
                        <ul className="text-sm text-[var(--text-secondary)] space-y-1">
                          <li>{recipes.length} recipe{recipes.length !== 1 ? 's' : ''}</li>
                          <li>{models.filter(m => m.enabled).length} active model{models.filter(m => m.enabled).length !== 1 ? 's' : ''}</li>
                          <li>Tuning: {workflowSetConfig.tuningMethod}</li>
                          <li>CV: {workflowSetConfig.cvFolds} fold{workflowSetConfig.cvFolds !== 1 ? 's' : ''}</li>
                        </ul>
                      </div>

                      {/* Actions */}
                      <div className="flex gap-3">
                        <button
                          onClick={handleExport}
                          className="flex-1 flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-[var(--primary)] hover:bg-[var(--primary-hover)] text-[var(--on-primary)] font-medium transition-colors"
                        >
                          <Download className="w-4 h-4" />
                          Download JSON
                        </button>
                        <button
                          onClick={handleCopyToClipboard}
                          className="flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-[var(--bg-tertiary)] hover:bg-[var(--border-primary)] text-[var(--text-primary)] font-medium transition-colors"
                        >
                          {copied ? <Check className="w-4 h-4 text-[var(--success)]" /> : <Copy className="w-4 h-4" />}
                          {copied ? 'Copied!' : 'Copy'}
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Import Tab */}
                  {activeTab === 'import' && (
                    <div className="space-y-4">
                      <p className="text-sm text-[var(--text-secondary)]">
                        Import a configuration file to load recipes, models, and settings.
                      </p>

                      {/* File Upload — a real keyboard-operable button so Enter/Space
                          open the file picker (roadmap Phase 4 #15, doc 04 A8). */}
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        className="block w-full border-2 border-dashed border-[var(--border-primary)] rounded-lg p-8 text-center cursor-pointer hover:border-[color-mix(in_srgb,var(--primary)_50%,transparent)] hover:bg-[color-mix(in_srgb,var(--primary)_5%,transparent)] transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
                        aria-label="Upload JSON configuration file"
                      >
                        <FileJson className="w-12 h-12 mx-auto text-[var(--text-muted)] mb-3" aria-hidden="true" />
                        <span className="block text-sm text-[var(--text-primary)] font-medium">
                          Click to upload JSON configuration
                        </span>
                        <span className="block text-xs text-[var(--text-muted)] mt-1">
                          or drag and drop a file here
                        </span>
                        <input
                          ref={fileInputRef}
                          type="file"
                          accept=".json"
                          onChange={handleFileSelect}
                          className="hidden"
                        />
                      </button>

                      {/* Import Result */}
                      {importResult && (
                        <div className={`p-4 rounded-lg ${
                          importResult.success
                            ? 'bg-[color-mix(in_srgb,var(--success)_10%,transparent)] border border-[color-mix(in_srgb,var(--success)_30%,transparent)]'
                            : 'bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)]'
                        }`}>
                          {importResult.success ? (
                            <div className="flex items-start gap-3">
                              <Check className="w-5 h-5 text-[var(--success)] flex-shrink-0 mt-0.5" />
                              <div className="flex-1">
                                <p className="text-sm font-medium text-[var(--success-text)]">Configuration valid</p>
                                {importPreview && (
                                  <p className="text-xs text-[var(--text-secondary)] mt-1">
                                    "{importPreview.name}" - {importPreview.recipes.length} recipe{importPreview.recipes.length !== 1 ? 's' : ''}, {importPreview.models.length} model{importPreview.models.length !== 1 ? 's' : ''}
                                  </p>
                                )}
                              </div>
                            </div>
                          ) : (
                            <div className="flex items-start gap-3">
                              <AlertTriangle className="w-5 h-5 text-[var(--destructive)] flex-shrink-0 mt-0.5" />
                              <div className="flex-1">
                                <p className="text-sm font-medium text-[var(--destructive-text)]">Import failed</p>
                                <ul className="text-xs text-[var(--destructive-text)] mt-1 space-y-0.5">
                                  {importResult.errors.map((error, i) => (
                                    <li key={i}>{error}</li>
                                  ))}
                                </ul>
                              </div>
                            </div>
                          )}

                          {importResult.warnings.length > 0 && (
                            <div className="mt-3 pt-3 border-t border-[var(--border-primary)]">
                              <p className="text-xs text-[var(--warning-text)] font-medium">Warnings:</p>
                              <ul className="text-xs text-[var(--warning-text)] mt-1 space-y-0.5">
                                {importResult.warnings.map((warning, i) => (
                                  <li key={i}>{warning}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                        </div>
                      )}

                      {/* Apply Button */}
                      {importResult?.success && importPreview && (
                        <button
                          onClick={handleApplyImport}
                          className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-[var(--primary)] hover:bg-[var(--primary-hover)] text-[var(--on-primary)] font-medium transition-colors"
                        >
                          <Check className="w-4 h-4" />
                          Apply Configuration
                        </button>
                      )}
                    </div>
                  )}

                  {/* Templates Tab */}
                  {activeTab === 'templates' && (
                    <div className="space-y-4">
                      <p className="text-sm text-[var(--text-secondary)]">
                        Start with a pre-configured template for common use cases.
                      </p>

                      <div className="space-y-3">
                        {curatedPresets.map((template) => (
                          <div
                            key={template.id}
                            className="p-4 rounded-lg bg-[var(--bg-tertiary)] border border-[var(--border-primary)] hover:border-[color-mix(in_srgb,var(--primary)_50%,transparent)] transition-colors"
                          >
                            <div className="flex items-start justify-between gap-4">
                              <div>
                                <h4 className="text-sm font-medium text-[var(--text-primary)]">
                                  {template.name}
                                </h4>
                                <p className="text-xs text-[var(--text-secondary)] mt-1">
                                  {template.description}
                                </p>
                                <div className="flex items-center gap-3 mt-2 text-xs text-[var(--text-muted)]">
                                  <span>{template.config.recipes?.length || 0} recipes</span>
                                  <span>{template.config.models?.length || 0} models</span>
                                  {template.config.workflowSetConfig?.tuningMethod && (
                                    <span>{template.config.workflowSetConfig.tuningMethod} tuning</span>
                                  )}
                                </div>
                              </div>
                              <button
                                onClick={() => handleApplyTemplate(template)}
                                className="shell-hit px-3 py-1.5 rounded-md bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] hover:bg-[color-mix(in_srgb,var(--accent-text)_30%,transparent)] text-[var(--accent-text)] text-sm font-medium transition-colors"
                              >
                                Apply
                              </button>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {/* Footer */}
                <div className="px-6 py-4 border-t border-[var(--border-primary)] bg-[var(--bg-tertiary)] rounded-b-xl">
                  <p className="text-xs text-[var(--text-muted)] text-center">
                    Configuration files can be shared between py-tidymodels dashboard instances
                  </p>
                </div>
              </motion.div>
            </div>
          </div>
        </>
      )}
    </AnimatePresence>
  );
}

// Button to open the configuration panel
export function ConfigurationButton({ onClick }: { onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      className="shell-hit flex items-center justify-center gap-2 px-3 py-2 rounded-lg bg-[var(--bg-tertiary)] hover:bg-[var(--border-primary)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] text-sm font-medium transition-colors"
      title="Import/Export Configuration"
    >
      <FileJson className="w-4 h-4" />
      <span className="hidden sm:inline">Config</span>
    </button>
  );
}
