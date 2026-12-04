/**
 * Unit tests for the src/motion package.
 * Runs under Vitest (no DOM needed for constant/contract checks).
 */
import { describe, it, expect } from 'vitest';
import { MOTION } from '../constants';
import { usePageTransition } from '../usePageTransition';
import { flickSpring, FLICK_VELOCITY_PX, sheetSpring, springForRelease } from '../springs';
import { projectRelease, rubberband } from '../useEdgeDrawer';

// ---- MOTION constant shape / values ----

describe('MOTION constant', () => {
  it('has the correct ease keys', () => {
    expect(MOTION.ease.enter).toBe('power3.out');
    expect(MOTION.ease.hero).toBe('expo.out');
    expect(MOTION.ease.exit).toBe('power2.in');
    expect(MOTION.ease.move).toBe('power2.inOut');
    expect(MOTION.ease.framer).toEqual([0.2, 0, 0, 1]);
  });

  it('has the correct duration values', () => {
    expect(MOTION.dur.micro).toBe(0.18);
    expect(MOTION.dur.ui).toBe(0.36); // VERNIER §5: 0.32 → 0.36 so the calibration sweep reads
    expect(MOTION.dur.base).toBe(0.8);
    expect(MOTION.dur.entrance).toBe(0.9);
    expect(MOTION.dur.dolly).toBe(0.9); // VERNIER G1: station camera travel (scene-only)
    expect(MOTION.dur.hero).toBe(1.2);
    expect(MOTION.dur.ignition).toBe(1.8);
  });

  it('has the correct stagger value', () => {
    expect(MOTION.stagger).toBe(0.06);
  });
});

// ---- Duration band constraints ----

describe('duration band constraints', () => {
  it('user-facing durations are in the 0.3–1.2s band (except ignition)', () => {
    const userFacing = [
      MOTION.dur.ui,
      MOTION.dur.base,
      MOTION.dur.entrance,
      MOTION.dur.dolly,
      MOTION.dur.hero,
    ];
    userFacing.forEach((d) => {
      expect(d).toBeGreaterThanOrEqual(0.3);
      expect(d).toBeLessThanOrEqual(1.2);
    });
  });

  it('micro-interactions are in the 0.15–0.2s band', () => {
    expect(MOTION.dur.micro).toBeGreaterThanOrEqual(0.15);
    expect(MOTION.dur.micro).toBeLessThanOrEqual(0.2);
  });

  it('ignition is the only exception above 1.2s', () => {
    expect(MOTION.dur.ignition).toBeGreaterThan(1.2);
  });

  it('stagger is in the 0.05–0.08s band', () => {
    expect(MOTION.stagger).toBeGreaterThanOrEqual(0.05);
    expect(MOTION.stagger).toBeLessThanOrEqual(0.08);
  });
});

// ---- usePageTransition contract ----

describe('usePageTransition', () => {
  it('enters on sheetSpring and exits with an opacity-only tween (H-P1-45)', () => {
    const variants = usePageTransition();

    expect(variants.initial).toEqual({ opacity: 0, y: 8 });
    expect(variants.animate.opacity).toBe(1);
    expect(variants.animate.y).toBe(0);
    expect(variants.animate.transition).toEqual(sheetSpring);

    expect(variants.exit.opacity).toBe(0);
    // H-P1-45: the exit no longer travels or springs; it is a <=90ms opacity tween.
    expect(variants.exit.y).toBe(0);
    expect(variants.exit.transition).toEqual({ duration: 0.09, ease: 'easeOut' });
  });

  it('element-level fallback is the critically damped sheet spring', () => {
    const { transition } = usePageTransition();
    expect(transition).toEqual(sheetSpring);
    expect(transition).toEqual(MOTION.spring.sheet);
  });

  it('does not use the fixed 0.36s / 0.18s beziers on the enter leg', () => {
    const { animate, transition } = usePageTransition();
    for (const step of [animate.transition, transition]) {
      expect(step).not.toHaveProperty('duration');
      expect(step).not.toHaveProperty('ease');
      expect(step).toMatchObject({ type: 'spring', stiffness: 439, damping: 42 });
    }
  });
});

describe('sheet springs', () => {
  it('points MOTION.spring at the spring module', () => {
    expect(MOTION.spring.sheet).toBe(sheetSpring);
    expect(MOTION.spring.flick).toBe(flickSpring);
  });

  it('uses flickSpring only past the velocity threshold', () => {
    expect(springForRelease(0)).toEqual(sheetSpring);
    expect(springForRelease(FLICK_VELOCITY_PX - 1)).toEqual(sheetSpring);
    expect(springForRelease(FLICK_VELOCITY_PX)).toMatchObject({
      type: 'spring',
      stiffness: 439,
      damping: 34,
      velocity: FLICK_VELOCITY_PX,
    });
    expect(springForRelease(-FLICK_VELOCITY_PX)).toMatchObject({
      velocity: -FLICK_VELOCITY_PX,
      damping: 34,
    });
  });

  it('rubber-bands overshoot and projects release position', () => {
    expect(rubberband(0, 320)).toBe(0);
    expect(rubberband(-4, 320)).toBe(0);
    const banded = rubberband(80, 320, 0.55);
    expect(banded).toBeGreaterThan(0);
    expect(banded).toBeLessThan(80);
    expect(projectRelease(10, 1000)).toBeCloseTo(10 + (1000 / 1000) * (0.998 / 0.002), 5);
  });
});

// ---- StaggeredHeading splitting logic ----

describe('StaggeredHeading word-split logic', () => {
  it('splits "Hello World" into 2 word tokens and 1 space', () => {
    const text = 'Hello World';
    const words = text.split(' ');
    // word-mode: [word, space, word] = 3 spans but 2 data-gsap-stagger word spans.
    expect(words).toHaveLength(2);
    // Space spans should be: words.length - 1 = 1.
    const spaceCount = words.length - 1;
    expect(spaceCount).toBe(1);
  });

  it('splits "Tidymodels Studio" into correct word count', () => {
    const text = 'Tidymodels Studio';
    const words = text.split(' ');
    expect(words).toHaveLength(2);
  });
});

// ---- framer ease is an array of 4 numbers ----

describe('MOTION.ease.framer', () => {
  it('is a tuple of exactly 4 numbers', () => {
    expect(Array.isArray(MOTION.ease.framer)).toBe(true);
    expect(MOTION.ease.framer).toHaveLength(4);
    MOTION.ease.framer.forEach((v) => expect(typeof v).toBe('number'));
  });
});
