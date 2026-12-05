/**
 * useWhatIfPrediction Hook
 * Manages feature values state and debounced API calls for what-if predictions.
 */

import { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import {
  getFeatureMetadata,
  whatIfPredict,
  type FeatureInfo,
} from '../api/whatif';
import { useWorkflowStore } from '../store/workflowStore';
import { asOfBody } from '../services/asOf';
import {
  applyRetainedValues,
  scoringKey,
  useScenarioSessionStore,
} from '../store/scenarioSessionStore';

function activeAsOf() {
  const data = useWorkflowStore.getState().dataConfig;
  return asOfBody(data.asOf, data.dateColumn, data.groupColumn);
}

export interface UseWhatIfPredictionOptions {
  workflowId: string | null;
  modelId?: string;
  groupVal?: string;
  debounceMs?: number;
  /**
   * False loads the feature metadata and defaults only and never scores a
   * prediction (the Optimise tab needs the features and their baseline values,
   * not a What-If prediction). Default true.
   */
  predict?: boolean;
  /**
   * True keeps the values that differ from the baseline per run, model and
   * group in the scenario session store and restores them when the features
   * load, so they survive a visit to another tab. Default false.
   */
  retain?: boolean;
}

export interface UseWhatIfPredictionResult {
  /** Feature metadata from backend */
  features: FeatureInfo[];
  /** Current feature values (user-adjusted) */
  featureValues: Record<string, unknown>;
  /** Default/baseline feature values (from training data medians/modes) */
  defaults: Record<string, unknown>;
  /** Current prediction */
  prediction: number | null;
  /** Prediction lower bound (conformal interval) */
  predictionLower: number | null;
  /** Prediction upper bound (conformal interval) */
  predictionUpper: number | null;
  /** Baseline prediction (all defaults) */
  baseline: number | null;
  /** Delta from baseline */
  delta: number | null;
  /**
   * Set when the last successful predict response reported that computing
   * the baseline prediction itself failed (delta/baseline are null in that
   * case for a reason, not because the impact is genuinely zero). Consumers
   * must check this before rendering a "no change" state for a null delta.
   */
  baselineError: string | null;
  /** Outcome variable name */
  outcome: string;
  /** Model ID used for predictions */
  modelId: string | null;
  /** Whether metadata is loading */
  isLoadingMeta: boolean;
  /** Whether prediction is loading */
  isLoadingPrediction: boolean;
  /** Error message, if any */
  error: string | null;
  /** Set a single feature value */
  setFeature: (name: string, value: unknown) => void;
  /** Reset all features to defaults */
  resetFeatures: () => void;
  /** Reset a single feature to its default */
  resetFeature: (name: string) => void;
  /** Set of feature names that have been changed from defaults */
  changedFeatures: Set<string>;
  /** Retry the last prediction call */
  retryPrediction: () => void;
}

/** The baseline value of one feature: its median, mean or most frequent category. */
export function getDefaultValue(feature: FeatureInfo): unknown {
  if (feature.type === 'numeric') {
    // Use median (p50) if available, then mean, then midpoint
    if (feature.percentiles?.p50 != null) return feature.percentiles.p50;
    if (feature.mean != null) return feature.mean;
    if (feature.min != null && feature.max != null) return (feature.min + feature.max) / 2;
    return 0;
  }
  if (feature.type === 'categorical') {
    // Use the most frequent category
    if (feature.distribution) {
      const entries = Object.entries(feature.distribution);
      if (entries.length > 0) {
        entries.sort((a, b) => b[1] - a[1]);
        return entries[0][0];
      }
    }
    if (feature.categories && feature.categories.length > 0) {
      return feature.categories[0];
    }
    return '';
  }
  return 0;
}

export function useWhatIfPrediction({
  workflowId,
  modelId,
  groupVal,
  debounceMs = 100,
  predict = true,
  retain = false,
}: UseWhatIfPredictionOptions): UseWhatIfPredictionResult {
  const retainKey = retain && workflowId ? scoringKey(workflowId, modelId, groupVal) : null;
  const [features, setFeatures] = useState<FeatureInfo[]>([]);
  const [featureValues, setFeatureValues] = useState<Record<string, unknown>>({});
  const [defaults, setDefaults] = useState<Record<string, unknown>>({});
  const [prediction, setPrediction] = useState<number | null>(null);
  const [predictionLower, setPredictionLower] = useState<number | null>(null);
  const [predictionUpper, setPredictionUpper] = useState<number | null>(null);
  const [baseline, setBaseline] = useState<number | null>(null);
  const [delta, setDelta] = useState<number | null>(null);
  const [baselineError, setBaselineError] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<string>('y');
  const [resolvedModelId, setResolvedModelId] = useState<string | null>(null);
  const [isLoadingMeta, setIsLoadingMeta] = useState(false);
  const [isLoadingPrediction, setIsLoadingPrediction] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [metaNonce, setMetaNonce] = useState(0);

  const debounceTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Timestamp of the last throttled fire (leading edge of the next window).
  const lastFireRef = useRef(0);
  // Each request takes a number; only the latest one may set state, so a slow
  // earlier response (the defaults' first prediction) never overwrites a newer one.
  const requestSeqRef = useRef(0);
  // Bug 7 fix: track whether we've fired the initial prediction so we can
  // bypass the debounce on first render and avoid showing "--" until the
  // user moves a slider.
  const initialPredictionFiredRef = useRef(false);
  // Tracks how many times the debounced effect has run since the initial
  // fire — the first run after the immediate fire is a no-op so we don't
  // double-fire the same default-values prediction.
  const debouncedSkippedInitialRef = useRef(false);
  // When the backend returns a "no fitted workflow" 404, stop auto-firing
  // predictions until the user manually retries (prevents 404 spam).
  const noFittedWorkflowRef = useRef(false);

  // Fetch feature metadata on mount / when workflowId changes
  useEffect(() => {
    /* eslint-disable react-hooks/set-state-in-effect */
    if (!workflowId) {
      setFeatures([]);
      setFeatureValues({});
      setDefaults({});
      setPrediction(null);
      setBaseline(null);
      setDelta(null);
      setBaselineError(null);
      setError(null);
      return;
    }
    /* eslint-enable react-hooks/set-state-in-effect */

    let cancelled = false;
    setIsLoadingMeta(true);
    setError(null);
    setBaselineError(null);
    // Reset initial-prediction tracking when workflow/model changes so the
    // next metadata-load → defaults-populated cycle fires immediately.
    initialPredictionFiredRef.current = false;
    debouncedSkippedInitialRef.current = false;
    // Reset the no-fitted-workflow guard so a fresh workflowId gets a clean try.
    noFittedWorkflowRef.current = false;

    const snapshot = activeAsOf();
    const metadata = snapshot
      ? getFeatureMetadata(workflowId, modelId, groupVal, snapshot)
      : getFeatureMetadata(workflowId, modelId, groupVal);
    metadata
      .then((resp) => {
        if (cancelled) return;

        const filteredFeatures = resp.features.filter((f) => f.type !== 'datetime');
        setFeatures(filteredFeatures);
        setOutcome(resp.outcome);
        setResolvedModelId(resp.model_id);

        const defaultValues: Record<string, unknown> = {};
        for (const f of filteredFeatures) {
          defaultValues[f.name] = getDefaultValue(f);
        }
        setDefaults(defaultValues);
        const retained = retainKey
          ? useScenarioSessionStore.getState().whatIf[retainKey]
          : undefined;
        setFeatureValues(applyRetainedValues(defaultValues, retained));
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : 'Failed to load feature metadata');
      })
      .finally(() => {
        if (!cancelled) setIsLoadingMeta(false);
      });

    return () => {
      cancelled = true;
    };
    // retainKey is derived from workflowId, modelId and groupVal.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [workflowId, modelId, groupVal, metaNonce]);

  // Core prediction function (extracted for reuse by retry)
  const firePrediction = useCallback((isManualRetry = false) => {
    if (!predict) return;
    if (!workflowId || features.length === 0 || Object.keys(featureValues).length === 0) {
      return;
    }
    // If the backend previously returned "no fitted workflow found" (a 404 that
    // is not a routing error but a missing pkl), stop auto-firing to avoid
    // hammering the endpoint. Manual retry via retryPrediction() resets the guard.
    if (noFittedWorkflowRef.current && !isManualRetry) {
      return;
    }

    const seq = ++requestSeqRef.current;
    const isLatest = () => seq === requestSeqRef.current;

    setIsLoadingPrediction(true);
    setError(null);
    setBaselineError(null);

    whatIfPredict({
      workflow_id: workflowId,
      model_id: modelId || null,
      // E5: forward the selected group so nested/grouped fits score against the
      // right per-group sub-model (was previously only sent on the metadata call).
      group_val: groupVal || null,
      features: featureValues,
      baseline_features: defaults,
      include_intervals: true,
      alpha: 0.05,
      ...(activeAsOf() ?? {}),
    })
      .then((resp) => {
        if (!isLatest()) return;
        setPrediction(resp.prediction);
        setPredictionLower(resp.prediction_lower);
        setPredictionUpper(resp.prediction_upper);
        setBaseline(resp.baseline_prediction);
        setDelta(resp.delta);
        setBaselineError(resp.baseline_error ?? null);
        setResolvedModelId(resp.model_id);
        setError(null);
        noFittedWorkflowRef.current = false;
      })
      .catch((err) => {
        if (!isLatest()) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        const msg = err instanceof Error ? err.message : 'Prediction failed';
        // Detect "no fitted workflow" 404 responses so subsequent auto-fires are
        // suppressed until the user explicitly clicks Retry.
        if (msg.toLowerCase().includes('no fitted workflow')) {
          noFittedWorkflowRef.current = true;
        }
        setError(msg);
      })
      .finally(() => {
        if (isLatest()) setIsLoadingPrediction(false);
      });
  }, [predict, workflowId, modelId, groupVal, featureValues, defaults, features.length]);

  // Bug 7 fix: fire the initial prediction immediately (bypassing debounce)
  // once features + defaults are populated, so the prediction display shows
  // a value on mount instead of "--" until the first slider move.
  // Note: `firePrediction` is safe in the dep array here — the ref guard
  // (`initialPredictionFiredRef.current`) ensures it only fires once, so
  // a new `firePrediction` identity after a re-render does NOT cause a
  // second call.
  useEffect(() => {
    if (initialPredictionFiredRef.current) return;
    if (!workflowId || features.length === 0 || Object.keys(featureValues).length === 0) {
      return;
    }
    initialPredictionFiredRef.current = true;
    // eslint-disable-next-line react-hooks/set-state-in-effect
    firePrediction();
  }, [workflowId, features.length, featureValues, firePrediction]);

  // Debounced prediction call (subsequent slider changes)
  useEffect(() => {
    if (!workflowId || features.length === 0 || Object.keys(featureValues).length === 0) {
      return;
    }
    // Skip the very first run after the immediate-fire effect already
    // dispatched a prediction with default values — otherwise we'd double-fire.
    if (initialPredictionFiredRef.current && !debouncedSkippedInitialRef.current) {
      debouncedSkippedInitialRef.current = true;
      return;
    }

    if (debounceTimer.current) {
      clearTimeout(debounceTimer.current);
    }

    // H-P2-33: throttle (leading + trailing) instead of a 300ms trailing
    // debounce, so the readout follows the finger. A response that arrives
    // after a newer request was sent is dropped by firePrediction.
    const elapsed = Date.now() - lastFireRef.current;
    const fire = () => {
      lastFireRef.current = Date.now();
      firePrediction();
    };
    if (elapsed >= debounceMs) {
      fire();
    } else {
      debounceTimer.current = setTimeout(fire, debounceMs - elapsed);
    }

    return () => {
      if (debounceTimer.current) {
        clearTimeout(debounceTimer.current);
      }
    };
  }, [firePrediction, debounceMs]);

  // Retry prediction immediately (bypasses debounce and no-fitted-workflow guard)
  const retryPrediction = useCallback(() => {
    noFittedWorkflowRef.current = false;
    if (features.length === 0) {
      setMetaNonce((n) => n + 1);
      return;
    }
    firePrediction(true);
  }, [firePrediction, features.length]);

  const setFeature = useCallback((name: string, value: unknown) => {
    setFeatureValues((prev) => ({ ...prev, [name]: value }));
    if (retainKey) {
      const session = useScenarioSessionStore.getState();
      if (defaults[name] === value) session.clearWhatIfValue(retainKey, name);
      else session.setWhatIfValue(retainKey, name, value);
    }
  }, [retainKey, defaults]);

  const resetFeatures = useCallback(() => {
    setFeatureValues({ ...defaults });
    if (retainKey) useScenarioSessionStore.getState().clearWhatIf(retainKey);
  }, [defaults, retainKey]);

  const resetFeature = useCallback(
    (name: string) => {
      setFeatureValues((prev) => ({ ...prev, [name]: defaults[name] }));
      if (retainKey) useScenarioSessionStore.getState().clearWhatIfValue(retainKey, name);
    },
    [defaults, retainKey]
  );

  const changedFeatures = useMemo(() => {
    const changed = new Set<string>();
    for (const [key, val] of Object.entries(featureValues)) {
      if (defaults[key] !== val) {
        changed.add(key);
      }
    }
    return changed;
  }, [featureValues, defaults]);

  return {
    features,
    featureValues,
    defaults,
    prediction,
    predictionLower,
    predictionUpper,
    baseline,
    delta,
    baselineError,
    outcome,
    modelId: resolvedModelId,
    isLoadingMeta,
    isLoadingPrediction,
    error,
    setFeature,
    resetFeatures,
    resetFeature,
    changedFeatures,
    retryPrediction,
  };
}
