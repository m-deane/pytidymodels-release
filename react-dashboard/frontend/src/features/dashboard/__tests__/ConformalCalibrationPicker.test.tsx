/**
 * Enh 4: ConformalCalibrationPicker unit tests.
 *
 * Asserts the picker renders the strategy dropdown and emits the expected
 * payload through `onCompare` for each strategy branch.
 */
import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { ConformalCalibrationPicker } from '../ConformalCalibrationPicker';
import { buildComparePayload } from '../conformalCalibrationPayload';

describe('buildComparePayload (Enh 4)', () => {
  const base = {
    workflowId: 'wf123',
    alpha: 0.1,
    methods: ['split', 'cv+'],
    modelId: 'm1',
    group: undefined,
  };

  it('emits calibration_slice=last_20 for the default strategy', () => {
    const payload = buildComparePayload({ ...base, strategy: 'last_20' });
    expect(payload.calibration_slice).toBe('last_20');
    expect(payload.workflow_id).toBe('wf123');
    expect(payload.alpha).toBe(0.1);
    expect(payload.methods).toEqual(['split', 'cv+']);
    expect(payload.model_id).toBe('m1');
    // No custom bounds sent for non-custom strategies.
    expect(payload.calibration_start).toBeUndefined();
    expect(payload.calibration_end).toBeUndefined();
  });

  it('emits calibration_slice=first_20 for the first_20 strategy', () => {
    const payload = buildComparePayload({ ...base, strategy: 'first_20' });
    expect(payload.calibration_slice).toBe('first_20');
  });

  it('includes start + end fractions for custom strategy', () => {
    const payload = buildComparePayload({
      ...base,
      strategy: 'custom',
      customStart: 0.5,
      customEnd: 0.9,
    });
    expect(payload.calibration_slice).toBe('custom');
    expect(payload.calibration_start).toBe(0.5);
    expect(payload.calibration_end).toBe(0.9);
  });

  it('skips group when absent and passes it through when present', () => {
    const withGroup = buildComparePayload({
      ...base,
      group: 'region_A',
      strategy: 'last_20',
    });
    expect(withGroup.group).toBe('region_A');

    const noGroup = buildComparePayload({ ...base, strategy: 'last_20' });
    expect(noGroup.group).toBeUndefined();
  });
});

describe('ConformalCalibrationPicker UI (Enh 4)', () => {
  it('renders the strategy select and submit button', () => {
    render(
      <ConformalCalibrationPicker workflowId="wf1" onCompare={() => {}} />,
    );
    expect(screen.getByTestId('conformal-calibration-picker')).toBeTruthy();
    expect(
      screen.getByLabelText(/calibration slice strategy/i),
    ).toBeTruthy();
    expect(
      screen.getByLabelText(/run conformal comparison/i),
    ).toBeTruthy();
  });

  it('calls onCompare with the default last_20 payload when clicked', () => {
    const onCompare = vi.fn();
    render(
      <ConformalCalibrationPicker
        workflowId="wf42"
        alpha={0.05}
        methods={['split']}
        onCompare={onCompare}
      />,
    );

    fireEvent.click(
      screen.getByLabelText(/run conformal comparison/i),
    );

    expect(onCompare).toHaveBeenCalledTimes(1);
    expect(onCompare).toHaveBeenCalledWith(
      expect.objectContaining({
        workflow_id: 'wf42',
        alpha: 0.05,
        methods: ['split'],
        calibration_slice: 'last_20',
      }),
    );
  });

  it('reveals custom bounds when strategy=custom and forwards them', () => {
    const onCompare = vi.fn();
    render(
      <ConformalCalibrationPicker
        workflowId="wf42"
        onCompare={onCompare}
      />,
    );

    const select = screen.getByLabelText(/calibration slice strategy/i);
    fireEvent.change(select, { target: { value: 'custom' } });

    const start = screen.getByLabelText(/custom calibration start/i);
    const end = screen.getByLabelText(/custom calibration end/i);
    fireEvent.change(start, { target: { value: '0.2' } });
    fireEvent.change(end, { target: { value: '0.6' } });

    fireEvent.click(screen.getByLabelText(/run conformal comparison/i));

    expect(onCompare).toHaveBeenCalledWith(
      expect.objectContaining({
        calibration_slice: 'custom',
        calibration_start: 0.2,
        calibration_end: 0.6,
      }),
    );
  });

  it('renders a warnings banner when the backend returns caveats', () => {
    render(
      <ConformalCalibrationPicker
        workflowId="wf42"
        onCompare={() => {}}
        warnings={['Slice too small', 'Unknown method foo']}
      />,
    );
    const banner = screen.getByRole('status');
    expect(banner.textContent).toMatch(/Slice too small/);
    expect(banner.textContent).toMatch(/Unknown method foo/);
  });

  it('disables the submit button while a mutation is running', () => {
    render(
      <ConformalCalibrationPicker
        workflowId="wf42"
        onCompare={() => {}}
        loading
      />,
    );
    const button = screen.getByLabelText(
      /run conformal comparison/i,
    ) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
  });
});
