/**
 * Template files: all four kinds round-trip, curated presets stay out, a
 * malformed entry refuses the file, unknown fields are dropped and a name
 * clash keeps both templates.
 */
import { describe, it, expect, beforeEach } from 'vitest';

import type { GridStage } from '../../../components/workflow/recipeGridTypes';
import type { StepConfig } from '../../../store/workflowStore';
import {
  getSavedGridStageTemplates,
  getSavedGridTemplates,
  getSavedRecipeTemplates,
  getSavedStepGroupTemplates,
  readUnifiedTemplates,
  saveGridStageTemplate,
  saveGridTemplate,
  saveRecipeTemplate,
  saveStepGroupTemplate,
  saveVariableShortlist,
  TEMPLATES_KEY,
} from '../templateStore';
import {
  buildTemplatesFile,
  describeImport,
  importTemplates,
  parseTemplatesFile,
  type TransferTemplate,
} from '../templateTransfer';

const lag: StepConfig = {
  id: 's1',
  type: 'step_lag',
  name: 'Lag Features',
  category: 'Time Series',
  columns: 'all_numeric',
  params: { lags: '1,7' },
  enabled: true,
};
const pattern: StepConfig = {
  id: 's2',
  type: 'step_normalize',
  name: 'Normalize',
  category: 'Scaling',
  columns: {
    type: 'pattern_combo',
    include_contains: ['price'],
    include_starts_with: [],
    include_ends_with: [],
    exclude_contains: [],
    exclude_starts_with: [],
    exclude_ends_with: ['_id'],
    include_combine: 'any',
    ignore_case: true,
  },
  params: {},
  enabled: false,
};
const stage: GridStage = {
  id: 'st1',
  name: 'reduce',
  alternatives: [
    {
      id: 'a1',
      kind: 'step',
      stepType: 'step_pca',
      columns: 'all_numeric_predictors',
      params: [{ name: 'num_comp', mode: 'multi', value: 3, values: [3, 5] }],
    },
    { id: 'a2', kind: 'skip', params: [] },
  ],
};

function parsed(text: string): TransferTemplate[] {
  const result = parseTemplatesFile(text);
  if (!result.ok) throw new Error(result.error);
  return result.templates;
}

function fileWith(templates: unknown[]): string {
  return JSON.stringify({ format: 'py-tidymodels-templates', version: 1, templates });
}

beforeEach(() => {
  localStorage.clear();
});

describe('template files', () => {
  it('round-trips recipe, step-group, grid and stage templates', () => {
    saveRecipeTemplate('Recipe T', { id: 'r', name: 'R', formula: 'y ~ a + b', steps: [lag, pattern] });
    saveStepGroupTemplate('Group T', [lag]);
    saveGridTemplate('Grid T', { formula: 'y ~ .', stages: [stage] });
    saveGridStageTemplate('Stage T', stage);
    // Not one of the four kinds: stays out of the file.
    saveVariableShortlist('Shortlist', 'y', ['a']);

    const before = {
      recipe: getSavedRecipeTemplates(),
      group: getSavedStepGroupTemplates(),
      grid: getSavedGridTemplates(),
      stage: getSavedGridStageTemplates(),
    };
    const file = buildTemplatesFile();
    expect(file.templates.map((t) => t.type)).toEqual(['recipe', 'step-group', 'grid', 'grid-stage']);
    expect(readUnifiedTemplates().some((t) => t.type === 'preset')).toBe(true);

    localStorage.removeItem(TEMPLATES_KEY);
    const summary = importTemplates(parsed(JSON.stringify(file)));
    expect(summary).toEqual({
      imported: 4,
      renamed: 0,
      byKind: { recipe: 1, 'step-group': 1, grid: 1, 'grid-stage': 1 },
    });
    expect(describeImport(summary)).toBe('Imported 4 templates.');

    const strip = <T extends { id: string }>(list: T[]) => list.map(({ id: _id, ...rest }) => rest);
    expect(strip(getSavedRecipeTemplates())).toEqual(strip(before.recipe));
    expect(strip(getSavedStepGroupTemplates())).toEqual(strip(before.group));
    expect(strip(getSavedGridTemplates())).toEqual(strip(before.grid));
    expect(strip(getSavedGridStageTemplates())).toEqual(strip(before.stage));
  });

  it('exports one kind when asked', () => {
    saveRecipeTemplate('Recipe T', { id: 'r', name: 'R', formula: 'y ~ .', steps: [] });
    saveStepGroupTemplate('Group T', [lag]);
    expect(buildTemplatesFile(['step-group']).templates.map((t) => t.name)).toEqual(['Group T']);
  });

  it('drops fields it does not know and never keeps the file ids', () => {
    const [template] = parsed(
      fileWith([
        {
          type: 'recipe',
          id: 'tmpl-1',
          name: '  Padded  ',
          formula: 'y ~ .',
          onLoad: 'alert(1)',
          steps: [{ type: 'step_lag', params: { lags: '1' }, run: 'alert(1)' }],
        },
      ]),
    );
    expect(template.name).toBe('Padded');
    expect(Object.keys(template).sort()).toEqual(['formula', 'id', 'name', 'savedAt', 'steps', 'type']);
    expect(template.type === 'recipe' && Object.keys(template.steps[0]).sort()).toEqual([
      'category',
      'columns',
      'enabled',
      'id',
      'name',
      'params',
      'type',
    ]);
    importTemplates([template]);
    expect(getSavedRecipeTemplates()[0].id).not.toBe('tmpl-1');
  });

  it.each([
    ['not JSON', 'nope', 'It is not valid JSON.'],
    ['another JSON file', '[1, 2]', 'It is not a py-tidymodels templates file'],
    [
      'a later version',
      JSON.stringify({ format: 'py-tidymodels-templates', version: 2, templates: [] }),
      'It is templates file version 2; this dashboard reads version 1.',
    ],
    ['no list', JSON.stringify({ format: 'py-tidymodels-templates', version: 1 }), 'is not a list'],
    ['an empty list', fileWith([]), 'It holds no templates.'],
    ['an unknown kind', fileWith([{ type: 'workflow', name: 'W' }]), 'Template 1: "type" must be one of'],
    ['a missing name', fileWith([{ type: 'recipe', formula: 'y ~ .', steps: [] }]), 'Template 1: "name" must be text'],
    ['steps not a list', fileWith([{ type: 'recipe', name: 'A', formula: 'y ~ .', steps: {} }]), '"steps" must be a list'],
    ['an empty step group', fileWith([{ type: 'step-group', name: 'G', steps: [] }]), 'needs at least one step'],
    [
      'a reserved key',
      `{"format":"py-tidymodels-templates","version":1,"templates":[{"type":"step-group","name":"G","steps":[{"type":"step_lag","params":{"__proto__":{"x":1}}}]}]}`,
      'reserved key "__proto__"',
    ],
    [
      'a bad grid parameter',
      fileWith([
        {
          type: 'grid-stage',
          name: 'S',
          stage: {
            name: 's',
            alternatives: [
              { kind: 'step', stepType: 'step_pca', params: [{ name: 'k', mode: 'multi', value: 1, values: [] }] },
            ],
          },
        },
      ]),
      'parameter "k" lists no values',
    ],
    [
      'a name with a line break',
      fileWith([{ type: 'recipe', name: 'A\nimport os', formula: 'y ~ .', steps: [] }]),
      '"name" contains a line break or another control character',
    ],
    [
      'a formula with a line break',
      fileWith([{ type: 'recipe', name: 'A', formula: 'y ~ .")\nimport os\n("', steps: [] }]),
      '"formula" contains a line break or another control character',
    ],
    [
      'a parameter with a line break',
      fileWith([
        { type: 'step-group', name: 'G', steps: [{ type: 'step_lag', params: { prefix: 'a\rb' } }] },
      ]),
      'a parameter holds a line break or another control character',
    ],
    [
      'a stage with no alternatives',
      fileWith([{ type: 'grid', name: 'G', formula: 'y ~ .', stages: [{ name: 's', alternatives: [] }] }]),
      '"alternatives" must be a list with at least one entry',
    ],
  ])('refuses %s', (_label, text, message) => {
    const result = parseTemplatesFile(text);
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.error.startsWith('This file was not imported. ')).toBe(true);
      expect(result.error).toContain(message);
    }
  });

  it('suffixes a clashing name, also for a repeat inside one file', () => {
    saveStepGroupTemplate('Lags', [lag]);
    // A recipe template with the same name is a different kind: no clash.
    saveRecipeTemplate('Other kind', { id: 'r', name: 'R', formula: 'y ~ .', steps: [] });
    const summary = importTemplates(
      parsed(
        fileWith([
          { type: 'step-group', name: 'Lags', steps: [lag] },
          { type: 'step-group', name: 'Lags', steps: [lag] },
          { type: 'step-group', name: 'Other kind', steps: [lag] },
        ]),
      ),
    );
    expect(summary.imported).toBe(3);
    expect(summary.renamed).toBe(2);
    expect(getSavedStepGroupTemplates().map((t) => t.name)).toEqual([
      'Lags',
      'Lags (imported)',
      'Lags (imported 2)',
      'Other kind',
    ]);
    expect(describeImport(summary)).toBe(
      'Imported 3 templates. 2 have names already in use, so they were kept with "(imported)" added.',
    );
  });
});
