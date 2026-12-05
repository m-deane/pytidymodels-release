/**
 * What the SHAP view shows when a model has no SHAP values: one message for
 * the whole view, with a "Compute SHAP for this model" action when the server
 * can compute them now.
 */

export type ShapState = 'ready' | 'computable' | 'unavailable' | 'unsupported' | 'missing';

/** The server's answer for one model and group. */
export interface ShapStatus {
  state: ShapState;
  message: string;
  /** Text for whoever runs the server, for example the install command. */
  admin_detail?: string | null;
}

const STATES: readonly ShapState[] = ['ready', 'computable', 'unavailable', 'unsupported', 'missing'];

/**
 * A status the view can act on. An answer the page does not recognise (an
 * older server) counts as `ready`, so the SHAP plots load as they always did.
 */
export function normalizeShapStatus(raw: unknown): ShapStatus {
  const value = (raw ?? {}) as Partial<ShapStatus>;
  const state = STATES.includes(value.state as ShapState) ? (value.state as ShapState) : 'ready';
  return {
    state,
    message: typeof value.message === 'string' ? value.message : '',
    admin_detail:
      typeof value.admin_detail === 'string' && value.admin_detail.trim() ? value.admin_detail : null,
  };
}

export interface ShapEmptyCopy {
  title: string;
  body: string;
  /** Offer "Compute SHAP for this model". */
  canCompute: boolean;
  /** Offer the way to Relationships and to the Importance view. */
  showAlternatives: boolean;
  adminDetail: string | null;
}

const TITLES: Record<Exclude<ShapState, 'ready'>, string> = {
  computable: 'No SHAP values for this model yet',
  unavailable: 'SHAP is not available on this server',
  unsupported: 'SHAP cannot explain this model',
  missing: 'SHAP values cannot be computed for this run',
};

const FALLBACK_BODY: Record<Exclude<ShapState, 'ready'>, string> = {
  computable:
    'SHAP values were not computed when this run was made. Computing them now can take a minute or two.',
  unavailable: 'Use Relationships or the Importance view instead.',
  unsupported: 'Use Relationships or the Importance view instead.',
  missing: 'This run did not keep the fitted model. Run the workflow again to keep it.',
};

/** The view's single empty state; null when the model has SHAP values. */
export function shapEmptyCopy(status: ShapStatus | null | undefined): ShapEmptyCopy | null {
  if (!status || status.state === 'ready') return null;
  const state = status.state;
  const title = TITLES[state];
  // The server's sentence, without repeating the title in front of it.
  const message = status.message.trim();
  const body =
    message.startsWith(`${title}. `) ? message.slice(title.length + 2) : message || FALLBACK_BODY[state];
  return {
    title,
    body,
    canCompute: state === 'computable',
    showAlternatives: state !== 'computable',
    adminDetail: status.admin_detail ?? null,
  };
}

/**
 * The sentence shown when "Compute SHAP for this model" did not finish. The
 * server answers a refusal with one plain sentence; anything else (no answer,
 * a time-out) gets the page's own words.
 */
export function shapComputeErrorText(error: unknown): string {
  const status = (error as { status?: unknown } | null)?.status;
  const message = error instanceof Error ? error.message.trim() : '';
  if ((status === 404 || status === 422 || status === 503) && message) return message;
  if (status === 504) {
    return 'Computing SHAP values is taking longer than the page can wait. They are saved when it finishes; open this view again in a few minutes.';
  }
  return 'SHAP values could not be computed. Check that the server is running, then try again.';
}
