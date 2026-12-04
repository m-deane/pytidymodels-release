import { describe, expect, it } from 'vitest';
import { placeTooltip } from '../Tooltip';

const VIEWPORT = { width: 390, height: 844 };
const SIZE = { width: 300, height: 180 };

function trigger(left: number, top: number, size = 16) {
  return { left, top, right: left + size, bottom: top + size, width: size, height: size };
}

describe('placeTooltip', () => {
  it('opens above the trigger when there is room', () => {
    const placed = placeTooltip(trigger(180, 500), SIZE, 'top', VIEWPORT);
    expect(placed.side).toBe('top');
    expect(placed.top).toBe(500 - 8 - 180);
  });

  it('opens below a trigger that sits too close to the top of the screen', () => {
    const placed = placeTooltip(trigger(180, 150), SIZE, 'top', VIEWPORT);
    expect(placed.side).toBe('bottom');
    expect(placed.top).toBe(166 + 8);
  });

  it('opens above a trigger that sits too close to the bottom when asked for below', () => {
    const placed = placeTooltip(trigger(180, 800), SIZE, 'bottom', VIEWPORT);
    expect(placed.side).toBe('top');
    expect(placed.top + SIZE.height).toBeLessThanOrEqual(800);
  });

  it('keeps the whole tooltip on screen when the trigger is near a side edge', () => {
    const nearLeft = placeTooltip(trigger(20, 500), SIZE, 'top', VIEWPORT);
    expect(nearLeft.left).toBe(8);
    const nearRight = placeTooltip(trigger(360, 500), SIZE, 'top', VIEWPORT);
    expect(nearRight.left + SIZE.width).toBe(VIEWPORT.width - 8);
  });

  it('stays inside the viewport when neither side has room', () => {
    const placed = placeTooltip(trigger(180, 100), { width: 300, height: 400 }, 'top', {
      width: 390,
      height: 420,
    });
    expect(placed.top).toBeGreaterThanOrEqual(8);
    expect(placed.left).toBeGreaterThanOrEqual(8);
  });

  it('switches from right to left when the right side has no room', () => {
    const placed = placeTooltip(trigger(1100, 300), SIZE, 'right', { width: 1200, height: 800 });
    expect(placed.side).toBe('left');
    expect(placed.left + SIZE.width).toBeLessThanOrEqual(1100);
  });
});
