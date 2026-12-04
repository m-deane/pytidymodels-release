import { useEffect } from 'react';

import { documentTitle } from './pageLabels';

/** Keep the browser tab title on the page being shown. */
export function useDocumentTitle(pageLabel: string | null | undefined): void {
  useEffect(() => {
    document.title = documentTitle(pageLabel);
  }, [pageLabel]);
}
