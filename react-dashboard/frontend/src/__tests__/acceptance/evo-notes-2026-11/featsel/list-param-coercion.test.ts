/**
 * F2 review: a comma-separated numeric list typed into the parameter editor is
 * sent as strings. step_select_ccm(lib_sizes=["10", "20"]) then fails on the
 * backend with "'>' not supported between instances of 'str' and 'int'", while
 * lib_sizes=[10, 20] runs. The ParamInfo below is the row GET
 * /api/feature-selection/steps returns for step_select_ccm.lib_sizes.
 */
import { describe, expect, it } from 'vitest';
import type { ParamInfo } from '../../../../api/featureSelection';
import { coerceParamValue } from '../../../../features/featureSelection/helpers';

const LIB_SIZES: ParamInfo = { name: 'lib_sizes', kind: 'list', default: null, required: false };
const MUST_KEEP: ParamInfo = { name: 'must_keep', kind: 'list', default: null, required: false };

describe('coerceParamValue for list parameters', () => {
  it('parses a numeric list as numbers and keeps column names as strings', () => {
    expect(coerceParamValue(LIB_SIZES, '10, 20')).toEqual({ ok: true, value: [10, 20] });
    expect(coerceParamValue(LIB_SIZES, '0.5,1.5')).toEqual({ ok: true, value: [0.5, 1.5] });
    expect(coerceParamValue(MUST_KEEP, 'brent, dubai')).toEqual({ ok: true, value: ['brent', 'dubai'] });
  });
});
