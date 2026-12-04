import { Component, type ErrorInfo, type ReactNode } from 'react';
import { AlertTriangle, RefreshCw, ChevronDown, ChevronUp, Home } from 'lucide-react';
import { Button } from './ui/Button';
import { logger } from '../utils/logger';

interface ErrorBoundaryProps {
  children: ReactNode;
  fallback?: ReactNode;
  onReset?: () => void;
  resetKeys?: Array<string | number>;
  level?: 'app' | 'section' | 'component';
}

interface ErrorBoundaryState {
  hasError: boolean;
  error: Error | null;
  errorInfo: ErrorInfo | null;
  showDetails: boolean;
}

/**
 * ErrorBoundary Component
 *
 * Catches JavaScript errors anywhere in the child component tree,
 * logs those errors, and displays a fallback UI instead of crashing.
 *
 * Features:
 * - User-friendly error message
 * - Reset/retry mechanism
 * - Error details shown in development mode only
 * - Matches emerald dark theme
 * - Different levels: app, section, component
 */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = {
      hasError: false,
      error: null,
      errorInfo: null,
      showDetails: false,
    };
  }

  static getDerivedStateFromError(error: Error): Partial<ErrorBoundaryState> {
    // Update state so the next render will show the fallback UI
    return {
      hasError: true,
      error,
    };
  }

  componentDidCatch(error: Error, errorInfo: ErrorInfo): void {
    // Log error details for debugging (only in development)
    logger.error('ErrorBoundary caught an error:', error);
    logger.error('Error Info:', errorInfo);

    // Update state with error info
    this.setState({
      errorInfo,
    });

    // You could also log to an error reporting service here
    // Example: logErrorToService(error, errorInfo);
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    const { resetKeys } = this.props;
    const { hasError } = this.state;

    // Reset error boundary when resetKeys change
    if (
      hasError &&
      resetKeys &&
      prevProps.resetKeys &&
      resetKeys.some((key, index) => key !== prevProps.resetKeys![index])
    ) {
      this.reset();
    }
  }

  reset = (): void => {
    const { onReset } = this.props;

    this.setState({
      hasError: false,
      error: null,
      errorInfo: null,
      showDetails: false,
    });

    // Call optional reset callback
    if (onReset) {
      onReset();
    }
  };

  toggleDetails = (): void => {
    this.setState((prevState) => ({
      showDetails: !prevState.showDetails,
    }));
  };

  handleReload = (): void => {
    window.location.reload();
  };

  render(): ReactNode {
    const { hasError, error, errorInfo, showDetails } = this.state;
    const { children, fallback, level = 'section' } = this.props;

    if (hasError && error) {
      // Use custom fallback if provided
      if (fallback) {
        return fallback;
      }

      // Different styling based on level
      const isAppLevel = level === 'app';
      const isDevelopment = import.meta.env.DEV;

      return (
        <div
          className={`
            ${isAppLevel ? 'min-h-dvh' : 'min-h-[240px]'}
            flex items-center justify-center
            bg-[var(--surface)] text-[var(--on-surface)]
            p-6
          `}
          role="alert"
          aria-live="assertive"
          aria-atomic="true"
        >
          <div className="max-w-2xl w-full">
            {/* Error Card */}
            <div className="overflow-hidden rounded-[var(--radius-card)] border border-[var(--border)] bg-[var(--surface)]">
              {/* Header — same solid surface as the card. Status stays on the icon. */}
              <div className="border-b border-[var(--border)] bg-[var(--surface)] px-6 py-4">
                <div className="flex items-start gap-4">
                  <div className="flex-shrink-0">
                    <div className="w-12 h-12 rounded-full bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] flex items-center justify-center">
                      <AlertTriangle className="w-6 h-6 text-[var(--destructive)]" aria-hidden="true" />
                    </div>
                  </div>
                  <div className="flex-1 min-w-0">
                    <h2 className="text-lg font-semibold text-[var(--destructive-text)] mb-1">
                      {isAppLevel ? 'Application Error' : 'Something Went Wrong'}
                    </h2>
                    <p className="text-sm text-[var(--text-secondary)]">
                      {isAppLevel
                        ? 'The application encountered an unexpected error and needs to reload.'
                        : 'This section encountered an error. You can try again or continue using other features.'}
                    </p>
                  </div>
                </div>
              </div>

              {/* Error Message */}
              <div className="px-6 py-4">
                <div className="rounded-md border border-[var(--border)] bg-[var(--surface-2)] p-4">
                  <p className="text-sm font-medium text-[var(--text-primary)] mb-1">
                    Error Details:
                  </p>
                  <p className="text-sm text-[var(--destructive-text)] font-mono break-words">
                    {error.message || 'An unknown error occurred'}
                  </p>
                </div>

                {/* Technical Details (Development Only) */}
                {isDevelopment && errorInfo && (
                  <div className="mt-4">
                    <button
                      onClick={this.toggleDetails}
                      className="flex items-center gap-2 text-sm text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors"
                      aria-expanded={showDetails}
                    >
                      {showDetails ? (
                        <ChevronUp className="w-4 h-4" aria-hidden="true" />
                      ) : (
                        <ChevronDown className="w-4 h-4" aria-hidden="true" />
                      )}
                      <span>{showDetails ? 'Hide' : 'Show'} Technical Details</span>
                    </button>

                    {showDetails && (
                      <div className="mt-3 bg-[var(--bg-primary)] rounded-md p-4 border border-[var(--border-primary)] max-h-64 overflow-auto">
                        <p className="text-xs font-semibold text-[var(--text-secondary)] mb-2">
                          Component Stack:
                        </p>
                        <pre className="text-xs text-[var(--text-muted)] font-mono whitespace-pre-wrap break-words">
                          {errorInfo.componentStack}
                        </pre>
                        {error.stack && (
                          <>
                            <p className="text-xs font-semibold text-[var(--text-secondary)] mb-2 mt-4">
                              Error Stack:
                            </p>
                            <pre className="text-xs text-[var(--text-muted)] font-mono whitespace-pre-wrap break-words">
                              {error.stack}
                            </pre>
                          </>
                        )}
                      </div>
                    )}
                  </div>
                )}

                {/* Help Text */}
                <div className="mt-4 rounded-md border border-[var(--border)] bg-[var(--surface-2)] p-3">
                  <p className="text-xs text-[var(--info-text)]">
                    <strong>What you can do:</strong>
                  </p>
                  <ul className="mt-2 text-xs text-[var(--text-secondary)] space-y-1 ml-4 list-disc">
                    <li>Try the action again by clicking "Try Again"</li>
                    {isAppLevel && <li>Reload the page to restart the application</li>}
                    {!isAppLevel && <li>Continue using other parts of the application</li>}
                    <li>If the problem persists, check the browser console for more details</li>
                  </ul>
                </div>
              </div>

              {/* Actions */}
              <div className="border-t border-[var(--border)] bg-[var(--surface)] px-6 py-4">
                <div className="form-footer flex flex-wrap items-center justify-between gap-3">
                  {isAppLevel ? (
                    <>
                      <Button
                        variant="outline"
                        onClick={this.handleReload}
                        leftIcon={<Home className="w-4 h-4" />}
                        className="flex-1 min-w-[140px]"
                      >
                        Reload Page
                      </Button>
                      <Button
                        variant="primary"
                        onClick={this.reset}
                        leftIcon={<RefreshCw className="w-4 h-4" />}
                        className="flex-1 min-w-[140px]"
                      >
                        Try Again
                      </Button>
                    </>
                  ) : (
                    <Button
                      variant="primary"
                      onClick={this.reset}
                      leftIcon={<RefreshCw className="w-4 h-4" />}
                      className="w-full sm:w-auto"
                    >
                      Try Again
                    </Button>
                  )}
                </div>
              </div>
            </div>

            {/* Development Notice */}
            {isDevelopment && (
              <div className="mt-4 text-center">
                <p className="text-xs text-[var(--text-muted)]">
                  Development Mode: Technical details are visible. These will be hidden in production.
                </p>
              </div>
            )}
          </div>
        </div>
      );
    }

    return children;
  }
}

/**
 * Convenience wrapper for section-level error boundaries
 */
export function SectionErrorBoundary({ children }: { children: ReactNode }) {
  return (
    <ErrorBoundary level="section">
      {children}
    </ErrorBoundary>
  );
}

/**
 * Convenience wrapper for component-level error boundaries
 */
export function ComponentErrorBoundary({ children }: { children: ReactNode }) {
  return (
    <ErrorBoundary level="component">
      {children}
    </ErrorBoundary>
  );
}
