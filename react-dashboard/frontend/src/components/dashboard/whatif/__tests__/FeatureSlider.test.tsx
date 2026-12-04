/**
 * FeatureSlider — R3 (What-If for imported/hydrated results).
 *
 * Locks the honesty contract: a feature whose backend metadata carries
 * `available: false` (no retained training data, e.g. an imported result) must
 * render a free-text numeric input — NOT a slider with fabricated [0, 1]
 * bounds. Features with real stats still render the slider.
 */
import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { FeatureSlider } from '../FeatureSlider';
import type { FeatureInfo } from '../../../../api/whatif';

const noop = () => {};

function renderSlider(feature: FeatureInfo, onChange = vi.fn()) {
  render(
    <FeatureSlider
      feature={feature}
      value={undefined}
      defaultValue={undefined}
      isChanged={false}
      onChange={onChange}
      onReset={noop}
    />
  );
  return onChange;
}

describe('FeatureSlider — available flag', () => {
  it('renders a free-text number input (not a slider) when available === false', () => {
    const feature: FeatureInfo = { name: 'brent', type: 'numeric', available: false };
    renderSlider(feature);

    const input = screen.getByLabelText('brent') as HTMLInputElement;
    expect(input).toBeInTheDocument();
    expect(input.type).toBe('number');
    // No range slider must exist for an unavailable feature.
    expect(input.getAttribute('type')).not.toBe('range');
    // Honest helper copy is present.
    expect(screen.getByText(/enter a value directly/i)).toBeInTheDocument();
  });

  it('emits the typed value through onChange for an unavailable feature', () => {
    const feature: FeatureInfo = { name: 'dubai', type: 'numeric', available: false };
    const onChange = renderSlider(feature);

    const input = screen.getByLabelText('dubai');
    fireEvent.change(input, { target: { value: '42.5' } });
    expect(onChange).toHaveBeenCalledWith('dubai', 42.5);
  });

  it('renders a range slider when real stats are available', () => {
    const feature: FeatureInfo = {
      name: 'wti',
      type: 'numeric',
      available: true,
      min: 10,
      max: 90,
      mean: 50,
    };
    render(
      <FeatureSlider
        feature={feature}
        value={50}
        defaultValue={50}
        isChanged={false}
        onChange={vi.fn()}
        onReset={noop}
      />
    );
    const slider = screen.getByLabelText('wti') as HTMLInputElement;
    expect(slider.type).toBe('range');
    expect(slider.min).toBe('10');
    expect(slider.max).toBe('90');
  });

  it('treats a missing available flag as available (backwards compatible)', () => {
    const feature: FeatureInfo = { name: 'legacy', type: 'numeric', min: 0, max: 5 };
    render(
      <FeatureSlider
        feature={feature}
        value={2}
        defaultValue={2}
        isChanged={false}
        onChange={vi.fn()}
        onReset={noop}
      />
    );
    const slider = screen.getByLabelText('legacy') as HTMLInputElement;
    expect(slider.type).toBe('range');
  });
});

describe('FeatureSlider — exact values (U1)', () => {
  const brent: FeatureInfo = { name: 'brent', type: 'numeric', available: true, min: 17.99, max: 121.06 };

  function renderBrent(value: number, onChange = vi.fn()) {
    render(
      <FeatureSlider
        feature={brent}
        value={value}
        defaultValue={74.67}
        isChanged={value !== 74.67}
        onChange={onChange}
        onReset={noop}
      />
    );
    return onChange;
  }

  it('has a number box beside the slider that shows the exact value', () => {
    renderBrent(74.67);
    const box = screen.getByLabelText('brent value') as HTMLInputElement;
    expect(box.type).toBe('number');
    expect(box.value).toBe('74.67');
  });

  it('sends a typed value exactly, with no snapping to a slider stop', () => {
    const onChange = renderBrent(74.67);
    fireEvent.change(screen.getByLabelText('brent value'), { target: { value: '80' } });
    expect(onChange).toHaveBeenCalledWith('brent', 80);
  });

  it('sends nothing while the entry is not a number yet and keeps the text', () => {
    const onChange = renderBrent(74.67);
    const box = screen.getByLabelText('brent value') as HTMLInputElement;
    fireEvent.change(box, { target: { value: '' } });
    expect(onChange).not.toHaveBeenCalled();
    expect(box.value).toBe('');
    // Leaving the box puts the current value back.
    fireEvent.blur(box);
    expect(box.value).toBe('74.67');
  });

  it('lets the slider hold any value in its range, so the default is a valid position', () => {
    renderBrent(74.67);
    const slider = screen.getByLabelText('brent') as HTMLInputElement;
    expect(slider.step).toBe('any');
    expect(slider.value).toBe('74.67');
  });

  it('says so when a typed value is outside the training range', () => {
    renderBrent(150);
    expect(screen.getByText(/Outside the range the model was trained on \(17\.99 to 121\.06\)/)).toBeInTheDocument();
  });

  it('shows no range warning for a value inside it', () => {
    renderBrent(80);
    expect(screen.queryByText(/Outside the range/)).not.toBeInTheDocument();
  });
});
