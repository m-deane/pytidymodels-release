/**
 * NoRunEmptyState
 *
 * The one empty state every results tab shows when no run is loaded: the same
 * title, one line on what the tab shows, and two ways forward, each named
 * after the page it opens (the names come from the page registry, so the
 * button always matches the navigation).
 */
import type { LucideIcon } from 'lucide-react';

import { Card, CardContent } from '../ui/Card';

import { EmptyState } from './EmptyState';
import {
  GO_TO_BUILD_LABEL,
  NO_RUN_TITLE,
  OPEN_PAST_RUN_LABEL,
  goToBuild,
  goToExperiments,
} from './noRunActions';

export interface NoRunEmptyStateProps {
  /** One sentence on what this tab shows once a run is loaded. */
  shows: string;
  icon?: LucideIcon;
  /** Render without the surrounding card (for a tab that already sits in one). */
  bare?: boolean;
}

export function NoRunEmptyState({ shows, icon, bare = false }: NoRunEmptyStateProps) {
  const body = (
    <EmptyState
      title={NO_RUN_TITLE}
      description={`${shows} Run a workflow, or reopen a past run, to see it.`}
      actionLabel={GO_TO_BUILD_LABEL}
      onAction={goToBuild}
      secondaryActionLabel={OPEN_PAST_RUN_LABEL}
      onSecondaryAction={goToExperiments}
      icon={icon}
    />
  );
  if (bare) return body;
  return (
    <Card>
      <CardContent>{body}</CardContent>
    </Card>
  );
}
