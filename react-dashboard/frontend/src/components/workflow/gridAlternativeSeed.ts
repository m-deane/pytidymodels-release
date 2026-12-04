import { getStepDefinition, type StepParam } from '../../data/recipeSteps';
import type { GridAlternative, GridParam, ParamValue } from './recipeGridTypes';

export function defaultParamValue(param: StepParam): ParamValue {
  if (param.default !== undefined) return param.default as ParamValue;
  if (param.type === 'boolean') return false;
  if (param.type === 'number' || param.type === 'integer') return param.min ?? 0;
  if (param.type === 'select') return (param.options?.[0]?.value ?? '') as ParamValue;
  return '';
}

export function seedGridParams(stepType: string): GridParam[] {
  const def = getStepDefinition(stepType);
  if (!def) return [];
  return def.params.map((p) => ({
    name: p.name,
    mode: 'single' as const,
    value: defaultParamValue(p),
    values: [defaultParamValue(p)],
  }));
}

export function columnsForStep(stepType: string): GridAlternative['columns'] {
  const def = getStepDefinition(stepType);
  switch (def?.columnSelector) {
    case 'all_numeric':
      return 'all_numeric';
    case 'all_predictors':
      return 'all_predictors';
    case 'all_nominal':
      return 'all_nominal';
    case 'all_outcomes':
      return 'all_outcomes';
    case 'all_numeric_predictors':
      return 'all_numeric_predictors';
    default:
      // 'custom' / undefined → leave the leak-safe predictors default in place.
      return 'all_numeric_predictors';
  }
}
