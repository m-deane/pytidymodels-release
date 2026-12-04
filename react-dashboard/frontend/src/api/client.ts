/**
 * Shared API Client
 * Common ApiError class and fetchApi function used by all API modules
 */

export const API_BASE_URL = import.meta.env.VITE_API_URL || '/api';

/** Shown when the request never reached the server (offline, server down). */
export const NETWORK_ERROR_MESSAGE =
  'The server could not be reached. Check your connection and try again.';
/** Shown for a server fault (500, 502 and the like); the server's own text is not shown. */
export const SERVER_ERROR_MESSAGE =
  'The server ran into a problem and could not finish this request. Try again; if it keeps happening, check the server log.';
/** Shown for a 503 that carries no sentence of its own. */
export const SERVER_UNAVAILABLE_MESSAGE =
  'The server is not available right now. Wait a moment and try again.';
/** Shown for a 504 that carries no sentence of its own. */
export const SERVER_TIMEOUT_MESSAGE =
  'The server took too long to answer. The work may still be running; wait a moment, then check again.';

export class ApiError extends Error {
  /** HTTP status; 0 when the request never reached the server. */
  status: number;
  /** The parsed JSON error body, when the server sent one. */
  body?: Record<string, unknown>;
  /**
   * What the server (or the browser) actually said, for the log. `message` is
   * the sentence a page may show; this is never shown to a user.
   */
  detail?: string;

  constructor(status: number, message: string, body?: Record<string, unknown>, detail?: string) {
    super(message);
    this.status = status;
    this.name = 'ApiError';
    this.body = body;
    this.detail = detail;
  }
}

/** FastAPI 422 responses carry `detail` as a list of {loc, msg}; flatten it to readable text. */
export function formatErrorDetail(detail: unknown, fallback: string): string {
  if (!detail) return fallback;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => (d && typeof d === 'object' && 'msg' in d
        ? `${Array.isArray((d as { loc?: unknown[] }).loc) ? `${(d as { loc: unknown[] }).loc.slice(1).join('.')}: ` : ''}${(d as { msg: string }).msg}`
        : String(d)))
      .join('; ');
  }
  return JSON.stringify(detail);
}

/** A string `detail` as it is, anything else as the fallback. */
export function stringDetail(detail: unknown, fallback: string): string {
  return typeof detail === 'string' && detail.trim() ? detail : fallback;
}

/** Whether a rejected request was cancelled by its caller (or its own timer). */
export function isAbortError(error: unknown): boolean {
  return (error as { name?: unknown } | null)?.name === 'AbortError';
}

/**
 * The one rule for the sentence a user sees when a request fails.
 *
 * - 4xx: `clientMessage`, the text the server wrote for the user.
 * - 503 / 504: the server's own sentence when `detail` is one (several routes
 *   send a purposeful sentence there), else a plain sentence.
 * - any other 5xx: a plain sentence; the server's text is never shown.
 */
export function userFacingMessage(status: number, detail: unknown, clientMessage: string): string {
  if (status === 503) return stringDetail(detail, SERVER_UNAVAILABLE_MESSAGE);
  if (status === 504) return stringDetail(detail, SERVER_TIMEOUT_MESSAGE);
  if (status >= 500) return SERVER_ERROR_MESSAGE;
  return clientMessage;
}

export interface ResponseErrorOptions {
  /** Text for a 4xx whose body has no usable `detail`. */
  fallback?: string;
  /** How a 4xx `detail` becomes text (default: `formatErrorDetail`). */
  format?: (detail: unknown, fallback: string) => string;
  /** Use the HTTP status phrase as the 4xx detail when the body is not JSON (default true). */
  statusTextAsDetail?: boolean;
}

function rawDetailText(detail: unknown): string | undefined {
  if (detail === undefined || detail === null || detail === '') return undefined;
  if (typeof detail === 'string') return detail;
  try {
    return JSON.stringify(detail);
  } catch {
    return String(detail);
  }
}

/**
 * Build the `ApiError` for a response that is not ok. `status` and `body` are
 * the response's; `message` follows `userFacingMessage`; `detail` keeps the
 * server's own text for the log.
 */
export async function errorFromResponse(
  response: Response,
  options: ResponseErrorOptions = {},
): Promise<ApiError> {
  const { fallback = 'API request failed', format = formatErrorDetail, statusTextAsDetail = true } = options;
  const copy = typeof response.clone === 'function' ? response.clone() : null;
  let parsed: unknown;
  let isJson = true;
  try {
    parsed = await response.json();
  } catch {
    isJson = false;
  }
  const body =
    isJson && parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : undefined;
  const text = isJson || !copy ? '' : await copy.text().catch(() => '');
  const detail = isJson ? body?.detail : statusTextAsDetail ? response.statusText : undefined;
  const raw = rawDetailText(isJson ? (body ? body.detail : parsed) : text || response.statusText);
  // A body that is not JSON keeps the shape the callers already read.
  const errorBody = isJson ? body : statusTextAsDetail ? { detail: response.statusText } : undefined;
  return new ApiError(
    response.status,
    // Only a sentence from a JSON body counts as the server's own for 503 / 504.
    userFacingMessage(response.status, body?.detail, format(detail, fallback)),
    errorBody,
    raw,
  );
}

/**
 * `fetch`, with a failure to reach the server turned into an `ApiError`
 * (status 0) that carries a plain sentence. A cancelled request (AbortError)
 * is rethrown untouched. A response that is not ok is returned as it is; turn
 * it into an error with `errorFromResponse`.
 */
export async function apiFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(input, init);
  } catch (error) {
    if (isAbortError(error)) throw error;
    throw new ApiError(
      0,
      NETWORK_ERROR_MESSAGE,
      undefined,
      error instanceof Error ? error.message : String(error),
    );
  }
}

export async function fetchApi<T>(
  endpoint: string,
  options: RequestInit = {}
): Promise<T> {
  const url = `${API_BASE_URL}${endpoint}`;

  const response = await apiFetch(url, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...options.headers,
    },
  });

  if (!response.ok) throw await errorFromResponse(response);

  return response.json();
}
