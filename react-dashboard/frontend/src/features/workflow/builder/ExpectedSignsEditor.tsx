import { Select } from '../../../components/ui/Select';
import { HelpTooltip } from '../../../components/ui/Tooltip';
import { useWorkflowStore } from '../../../store/workflowStore';

const NON_PREDICTOR_ROLES = new Set(['group', 'id', 'exclude', 'vintage']);

const SIGN_OPTIONS = [
  { label: 'Unspecified', value: '' },
  { label: 'Decreasing (−1)', value: '-1' },
  { label: 'No constraint (0)', value: '0' },
  { label: 'Increasing (+1)', value: '1' },
];

/**
 * Model-step editor for expected coefficient signs.
 * The same map is sent as `expected_signs` and applied to every workflow.
 */
export function ExpectedSignsEditor() {
  const modelConfig = useWorkflowStore((state) => state.modelConfig);
  const setExpectedSign = useWorkflowStore((state) => state.setExpectedSign);
  const outcome = useWorkflowStore((state) => state.dataConfig.outcomeColumn);
  const dateColumn = useWorkflowStore((state) => state.dataConfig.dateColumn);
  const columnRoles = useWorkflowStore((state) => state.dataConfig.columnRoles);
  // Signs apply to predictors only: not the outcome, the date column, or
  // columns given a non-predictor role (group / id / exclude / vintage).
  const nonPredictors = new Set(
    columnRoles.filter((r) => NON_PREDICTOR_ROLES.has(r.role)).map((r) => r.column),
  );
  const columns = useWorkflowStore((state) => state.getAvailableColumns())
    .map((column) => column.name)
    .filter((name) => name && name !== outcome && name !== dateColumn && !nonPredictors.has(name));

  if (columns.length === 0) return null;

  return (
    <section
      className="rounded-md border border-[var(--border-primary)] p-3 space-y-2"
      aria-label="Expected signs"
      data-testid="expected-signs-editor"
    >
      <div className="flex items-center gap-1.5">
        <h4 className="text-sm font-semibold text-[var(--text-primary)]">Expected signs</h4>
        <HelpTooltip
          content={
            <span>
              Declare the direction you expect each predictor to move the prediction.
              <br />+1: the prediction should rise with the predictor.
              <br />−1: it should fall.
              <br />0: no constraint, stated on purpose.
              <br />Unspecified: nothing is declared for the column.
              <br />Boosting engines apply +1 and −1 as monotone constraints during the fit.
              Linear coefficients are checked against them after the fit and a mismatch is reported.
            </span>
          }
        />
      </div>
      <p className="text-xs text-[var(--text-muted)]">
        −1 decreasing, +1 increasing. Boosting models use these as monotone constraints. Linear
        coefficients are checked after the fit.
      </p>
      <div className="grid grid-cols-1 gap-2 [overflow-wrap:anywhere] sm:grid-cols-2">
        {columns.map((column) => {
          const current = modelConfig.expectedSigns[column];
          return (
            <Select
              key={column}
              label={column}
              value={current === undefined ? '' : String(current)}
              options={SIGN_OPTIONS}
              onChange={(value) => {
                if (value === '-1' || value === '0' || value === '1') {
                  setExpectedSign(column, Number(value) as -1 | 0 | 1);
                } else {
                  setExpectedSign(column, null);
                }
              }}
            />
          );
        })}
      </div>
    </section>
  );
}
