import type { CompareConformalRequest } from '../../types';

export type CalibrationStrategy = 'last_20' | 'first_20' | 'custom';

/** Build a `CompareConformalRequest` from the picker state. Exported so
 *  tests can assert the payload shape without mounting the component. */
export function buildComparePayload(args: {
  workflowId: string;
  alpha: number;
  methods: string[];
  modelId?: string;
  group?: string;
  strategy: CalibrationStrategy;
  customStart?: number;
  customEnd?: number;
}): CompareConformalRequest {
  const {
    workflowId,
    alpha,
    methods,
    modelId,
    group,
    strategy,
    customStart,
    customEnd,
  } = args;

  const payload: CompareConformalRequest = {
    workflow_id: workflowId,
    alpha,
    methods,
    calibration_slice: strategy,
  };
  if (modelId) payload.model_id = modelId;
  if (group) payload.group = group;
  if (strategy === 'custom') {
    if (customStart !== undefined) payload.calibration_start = customStart;
    if (customEnd !== undefined) payload.calibration_end = customEnd;
  }
  return payload;
}
