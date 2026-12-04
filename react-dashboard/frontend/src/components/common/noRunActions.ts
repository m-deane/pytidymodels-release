/**
 * The wording and the two ways forward of the "no run loaded" empty state.
 * Kept apart from the component so tabs that render their own empty state can
 * use the same button names and destinations.
 */
import { PAGE_LABELS } from '../../navigation/pageLabels';
import { useNavigationStore } from '../../store/navigationStore';

/** Title of the empty state on every results tab. */
export const NO_RUN_TITLE = 'No run loaded';
/** Button that opens the page where a workflow is built and run. */
export const GO_TO_BUILD_LABEL = `Go to ${PAGE_LABELS.build}`;
/** Button that opens the page listing past runs. */
export const OPEN_PAST_RUN_LABEL = `Open a past run in ${PAGE_LABELS.experiments}`;

/** Open Build & Execute (works in both shells: they share the navigation store). */
export function goToBuild(): void {
  useNavigationStore.getState().navigateToWorkflow('build');
}

/** Open Experiments, where a past run can be reopened. */
export function goToExperiments(): void {
  useNavigationStore.getState().navigateToDashboard('experiments');
}
