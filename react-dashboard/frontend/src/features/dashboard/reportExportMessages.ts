/**
 * Text shown when the HTML report could not be built.
 *
 * The cause is an error object's text, which tells an analyst nothing they
 * can act on, so it is never shown.
 */
export interface ExportFailureNotice {
  title: string;
  detail: string;
}

export function htmlExportFailureNotice(): ExportFailureNotice {
  return {
    title: 'The HTML report could not be built for this run.',
    detail: 'Choose "PDF (Print)" from the Export report menu, or try HTML again.',
  };
}
