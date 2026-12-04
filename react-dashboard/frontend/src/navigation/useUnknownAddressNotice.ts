import { useEffect, useRef } from 'react';

import { toast } from '../components/ui/toastStore';
import { useNavigationStore } from '../store/navigationStore';

import { isKnownPath, locationToBreadcrumb, unknownAddressNotice } from './routes';

/**
 * A mistyped or stale link still opens a page. Say once that the address did
 * not match, and name the page that is shown. The address is the one the app
 * was opened with; the page is read after the route has settled, so the notice
 * names what is on screen.
 */
export function useUnknownAddressNotice(): void {
  const openedAt = useRef(typeof window !== 'undefined' ? window.location.pathname : '/');
  const told = useRef(false);
  useEffect(() => {
    if (told.current || isKnownPath(openedAt.current)) return;
    const timer = window.setTimeout(() => {
      if (told.current) return;
      told.current = true;
      const { mainSection, workflowTab, dashboardTab } = useNavigationStore.getState();
      const crumb = locationToBreadcrumb({ mainSection, workflowTab, dashboardTab });
      const notice = unknownAddressNotice(openedAt.current, crumb.tab ?? crumb.section);
      toast.warning(notice.title, notice.message);
    }, 0);
    return () => window.clearTimeout(timer);
  }, []);
}
