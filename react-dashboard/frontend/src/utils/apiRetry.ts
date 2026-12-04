/**
 * API Retry Utility
 *
 * Provides exponential backoff retry logic for fetch calls.
 * Only retries on network errors and 5xx server errors (not 4xx client errors).
 */

export interface RetryOptions {
  /** Maximum number of retry attempts (default: 3) */
  maxRetries?: number;
  /** Base delay in milliseconds (default: 1000) */
  baseDelay?: number;
  /** Whether to retry on this response (default: only 5xx) */
  shouldRetry?: (response: Response) => boolean;
}

const DEFAULT_OPTIONS: Required<RetryOptions> = {
  maxRetries: 3,
  baseDelay: 1000,
  shouldRetry: (response: Response) => response.status >= 500,
};

/**
 * Calculate delay for a given attempt using exponential backoff.
 * Attempt 0 -> baseDelay, Attempt 1 -> baseDelay*2, Attempt 2 -> baseDelay*4
 */
function getDelay(attempt: number, baseDelay: number): number {
  return baseDelay * Math.pow(2, attempt);
}

/**
 * Wait for a specified number of milliseconds.
 */
function wait(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Wraps a fetch call with exponential backoff retry logic.
 *
 * Retries on:
 * - Network errors (TypeError from fetch)
 * - 5xx server errors
 *
 * Does NOT retry on:
 * - 4xx client errors (bad request, unauthorized, not found, etc.)
 * - Successful responses
 *
 * @param fetchFn - A function that returns a fetch Promise
 * @param options - Retry configuration options
 * @returns The successful Response
 */
export async function fetchWithRetry(
  fetchFn: () => Promise<Response>,
  options: RetryOptions = {},
): Promise<Response> {
  const { maxRetries, baseDelay, shouldRetry } = {
    ...DEFAULT_OPTIONS,
    ...options,
  };

  let lastError: Error | undefined;

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const response = await fetchFn();

      // Don't retry on success or client errors (4xx)
      if (response.ok || !shouldRetry(response)) {
        return response;
      }

      // 5xx error - retry if we have attempts left
      if (attempt < maxRetries) {
        const delay = getDelay(attempt, baseDelay);
        await wait(delay);
        continue;
      }

      // Out of retries - return the last response
      return response;
    } catch (error) {
      // Network error (no response received) - retry if we have attempts left
      lastError = error instanceof Error ? error : new Error(String(error));

      if (attempt < maxRetries) {
        const delay = getDelay(attempt, baseDelay);
        await wait(delay);
        continue;
      }
    }
  }

  // All retries exhausted with network errors
  throw lastError ?? new Error('Request failed after retries');
}
