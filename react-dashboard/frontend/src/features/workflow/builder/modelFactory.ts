import type { ModelConfig } from '../../../store/workflowStore';
import type { ModelDefinition } from '../../../data/modelDefinitions';
import { nextId } from './ids';

/**
 * Build the ModelConfig for a model definition, with the definition's default
 * params and an auto-suffixed name ("Random Forest 2") so adding the same type
 * twice never clashes on wflow_id. The single construction path for the gallery
 * Add buttons and the one-tap quick-add chips.
 */
export function buildModelConfig(modelDef: ModelDefinition, existing: ReadonlyArray<ModelConfig>): ModelConfig {
  const existingCount = existing.filter((m) => m.type === modelDef.type).length;
  return {
    id: nextId('model'),
    name: existingCount === 0 ? modelDef.name : `${modelDef.name} ${existingCount + 1}`,
    type: modelDef.type,
    engine: modelDef.defaultEngine,
    params: modelDef.params.map((p) => ({
      name: p.name,
      value: p.default,
      tune: false,
      tuneRange: p.tuneRange,
      tuneScale: p.tuneScale,
    })),
    enabled: true,
  };
}
