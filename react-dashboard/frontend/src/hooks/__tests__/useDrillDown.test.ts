/**
 * Tests for useDrillDown hook - drill-down context propagation.
 * Verifies stack management, navigation, combined filters, and edge cases.
 */

import { describe, it, expect } from 'vitest';
import { renderHook, act } from '@testing-library/react';
import { useDrillDown } from '../useDrillDown';

describe('useDrillDown', () => {
  describe('initial state', () => {
    it('should start with empty stack', () => {
      const { result } = renderHook(() => useDrillDown());
      expect(result.current.stack).toEqual([]);
      expect(result.current.current).toBeNull();
      expect(result.current.depth).toBe(0);
      expect(result.current.isDrilledDown).toBe(false);
      expect(result.current.combinedFilter).toEqual({});
    });
  });

  describe('drillDown', () => {
    it('should push a new level onto the stack', () => {
      const { result } = renderHook(() => useDrillDown());

      act(() => {
        result.current.drillDown({ model: 'linear_reg' }, 'linear_reg');
      });

      expect(result.current.stack).toHaveLength(1);
      expect(result.current.current).toEqual({
        label: 'linear_reg',
        filter: { model: 'linear_reg' },
        level: 0,
      });
      expect(result.current.depth).toBe(1);
      expect(result.current.isDrilledDown).toBe(true);
    });

    it('should support multiple drill-down levels', () => {
      const { result } = renderHook(() => useDrillDown());

      act(() => {
        result.current.drillDown({ model: 'linear_reg' }, 'linear_reg');
      });
      act(() => {
        result.current.drillDown({ group: 'US' }, 'US');
      });

      expect(result.current.stack).toHaveLength(2);
      expect(result.current.current?.label).toBe('US');
      expect(result.current.depth).toBe(2);
    });

    it('should assign correct level numbers', () => {
      const { result } = renderHook(() => useDrillDown());

      act(() => {
        result.current.drillDown({ model: 'a' }, 'A');
      });
      act(() => {
        result.current.drillDown({ group: 'b' }, 'B');
      });
      act(() => {
        result.current.drillDown({ date: '2024-01' }, 'Jan 2024');
      });

      expect(result.current.stack[0].level).toBe(0);
      expect(result.current.stack[1].level).toBe(1);
      expect(result.current.stack[2].level).toBe(2);
    });
  });

  describe('drillUp', () => {
    it('should pop the last level', () => {
      const { result } = renderHook(() => useDrillDown());

      act(() => {
        result.current.drillDown({ model: 'linear_reg' }, 'linear_reg');
        result.current.drillDown({ group: 'US' }, 'US');
      });
      act(() => {
        result.current.drillUp();
      });

      expect(result.current.stack).toHaveLength(1);
      expect(result.current.current?.label).toBe('linear_reg');
    });

    it('should return to root when popping the last level', () => {
      const { result } = renderHook(() => useDrillDown());

      act(() => {
        result.current.drillDown({ model: 'linear_reg' }, 'linear_reg');
      });
      act(() => {
        result.current.drillUp();
      });

      expect(result.current.stack).toHaveLength(0);
      expect(result.current.current).toBeNull();
      expect(result.current.isDrilledDown).toBe(false);
    });

    it('should be a no-op when already at root', () => {
      const { result } = renderHook(() => useDrillDown());

      act(() => {
        result.current.drillUp();
      });

      expect(result.current.stack).toHaveLength(0);
    });
  });

  describe('drillTo', () => {
    it('should navigate to a specific level', () => {
      const { result } = renderHook(() => useDrillDown());

      act(() => {
        result.current.drillDown({ model: 'a' }, 'A');
        result.current.drillDown({ group: 'b' }, 'B');
        result.current.drillDown({ date: 'c' }, 'C');
      });
      act(() => {
        result.current.drillTo(0);
      });

      expect(result.current.stack).toHaveLength(1);
      expect(result.current.current?.label).toBe('A');
    });

    it('should navigate to root when given -1', () => {
      const { result } = renderHook(() => useDrillDown());

      act(() => {
        result.current.drillDown({ model: 'a' }, 'A');
        result.current.drillDown({ group: 'b' }, 'B');
      });
      act(() => {
        result.current.drillTo(-1);
      });

      expect(result.current.stack).toHaveLength(0);
    });

    it('should be a no-op for out-of-range positive index', () => {
      const { result } = renderHook(() => useDrillDown());

      act(() => {
        result.current.drillDown({ model: 'a' }, 'A');
      });
      act(() => {
        result.current.drillTo(5);
      });

      expect(result.current.stack).toHaveLength(1);
    });
  });

  describe('resetDrillDown', () => {
    it('should clear the entire stack', () => {
      const { result } = renderHook(() => useDrillDown());

      act(() => {
        result.current.drillDown({ model: 'a' }, 'A');
        result.current.drillDown({ group: 'b' }, 'B');
        result.current.drillDown({ date: 'c' }, 'C');
      });
      act(() => {
        result.current.resetDrillDown();
      });

      expect(result.current.stack).toHaveLength(0);
      expect(result.current.current).toBeNull();
      expect(result.current.isDrilledDown).toBe(false);
      expect(result.current.combinedFilter).toEqual({});
    });
  });

  describe('combinedFilter', () => {
    it('should merge filters from all levels', () => {
      const { result } = renderHook(() => useDrillDown());

      act(() => {
        result.current.drillDown({ model: 'linear_reg' }, 'linear_reg');
        result.current.drillDown({ group: 'US' }, 'US');
      });

      expect(result.current.combinedFilter).toEqual({
        model: 'linear_reg',
        group: 'US',
      });
    });

    it('should override earlier values with later ones for same key', () => {
      const { result } = renderHook(() => useDrillDown());

      act(() => {
        result.current.drillDown({ model: 'a' }, 'A');
        result.current.drillDown({ model: 'b' }, 'B');
      });

      expect(result.current.combinedFilter).toEqual({ model: 'b' });
    });

    it('should be empty at root', () => {
      const { result } = renderHook(() => useDrillDown());
      expect(result.current.combinedFilter).toEqual({});
    });
  });
});
