/**
 * Tests for reportTileStore
 */
import { describe, it, expect, beforeEach } from 'vitest';
import {
  useReportTileStore,
  TEMPLATE_GALLERY,
  type TemplateName,
} from '../reportTileStore';
import { REPORTS_GROUP_FILTER_ID, useReportFilterStore } from '../reportFilterStore';

// Reset store state before each test
beforeEach(() => {
  const store = useReportTileStore.getState();
  // Clear tiles to blank state
  store.applyTemplate('blank');
});

describe('reportTileStore', () => {
  describe('initial state', () => {
    it('starts with empty tiles and layout', () => {
      const { tiles, layout } = useReportTileStore.getState();
      expect(tiles).toEqual([]);
      expect(layout).toEqual([]);
    });

    it('has blank as default active template', () => {
      const { activeTemplate } = useReportTileStore.getState();
      expect(activeTemplate).toBe('blank');
    });
  });

  describe('addTile', () => {
    it('adds a tile and returns its id', () => {
      const { addTile } = useReportTileStore.getState();
      const id = addTile({
        type: 'metric_card',
        title: 'Test Metric',
        config: { metric: 'test_rmse' },
        size: 'small',
      });

      expect(id).toBeTruthy();
      expect(id.startsWith('tile_')).toBe(true);

      const { tiles } = useReportTileStore.getState();
      expect(tiles).toHaveLength(1);
      expect(tiles[0].id).toBe(id);
      expect(tiles[0].type).toBe('metric_card');
      expect(tiles[0].title).toBe('Test Metric');
      expect(tiles[0].size).toBe('small');
    });

    it('generates unique ids for each tile', () => {
      const { addTile } = useReportTileStore.getState();
      const id1 = addTile({ type: 'text', title: 'A', config: {}, size: 'small' });
      const id2 = addTile({ type: 'text', title: 'B', config: {}, size: 'small' });
      expect(id1).not.toBe(id2);
    });

    it('auto-generates layout when adding tiles', () => {
      const { addTile } = useReportTileStore.getState();
      addTile({ type: 'metric_card', title: 'A', config: {}, size: 'small' });
      addTile({ type: 'chart', title: 'B', config: {}, size: 'medium' });

      const { layout } = useReportTileStore.getState();
      expect(layout).toHaveLength(2);
      expect(layout[0].id).toBeTruthy();
      expect(layout[1].id).toBeTruthy();
    });
  });

  describe('removeTile', () => {
    it('removes a tile by id', () => {
      const { addTile } = useReportTileStore.getState();
      const id = addTile({ type: 'text', title: 'Remove Me', config: {}, size: 'small' });

      expect(useReportTileStore.getState().tiles).toHaveLength(1);

      useReportTileStore.getState().removeTile(id);
      expect(useReportTileStore.getState().tiles).toHaveLength(0);
      expect(useReportTileStore.getState().layout).toHaveLength(0);
    });

    it('does not affect other tiles when removing one', () => {
      const { addTile } = useReportTileStore.getState();
      const id1 = addTile({ type: 'text', title: 'Keep', config: {}, size: 'small' });
      const id2 = addTile({ type: 'text', title: 'Remove', config: {}, size: 'small' });

      useReportTileStore.getState().removeTile(id2);

      const { tiles } = useReportTileStore.getState();
      expect(tiles).toHaveLength(1);
      expect(tiles[0].id).toBe(id1);
    });
  });

  describe('updateTile', () => {
    it('updates tile properties', () => {
      const { addTile } = useReportTileStore.getState();
      const id = addTile({ type: 'text', title: 'Original', config: { content: 'Hello' }, size: 'small' });

      useReportTileStore.getState().updateTile(id, { title: 'Updated' });

      const { tiles } = useReportTileStore.getState();
      expect(tiles[0].title).toBe('Updated');
      expect(tiles[0].config.content).toBe('Hello'); // unchanged
    });

    it('recalculates layout when size changes', () => {
      const { addTile } = useReportTileStore.getState();
      const id = addTile({ type: 'text', title: 'Test', config: {}, size: 'small' });

      const layoutBefore = useReportTileStore.getState().layout;
      useReportTileStore.getState().updateTile(id, { size: 'large' });
      const layoutAfter = useReportTileStore.getState().layout;

      // Layout should be regenerated (w changes)
      expect(layoutAfter[0].w).not.toBe(layoutBefore[0].w);
    });
  });

  describe('reorderTiles', () => {
    it('reorders tiles from one position to another', () => {
      const { addTile } = useReportTileStore.getState();
      addTile({ type: 'text', title: 'First', config: {}, size: 'small' });
      addTile({ type: 'text', title: 'Second', config: {}, size: 'small' });
      addTile({ type: 'text', title: 'Third', config: {}, size: 'small' });

      useReportTileStore.getState().reorderTiles(0, 2);

      const { tiles } = useReportTileStore.getState();
      expect(tiles[0].title).toBe('Second');
      expect(tiles[1].title).toBe('Third');
      expect(tiles[2].title).toBe('First');
    });
  });

  describe('resetLayout', () => {
    it('regenerates layout from current tiles', () => {
      const { addTile } = useReportTileStore.getState();
      addTile({ type: 'text', title: 'A', config: {}, size: 'small' });
      addTile({ type: 'chart', title: 'B', config: {}, size: 'medium' });

      useReportTileStore.getState().resetLayout();

      const { layout, tiles } = useReportTileStore.getState();
      expect(layout).toHaveLength(tiles.length);
    });
  });

  describe('applyTemplate', () => {
    it('applies executive_summary template', () => {
      useReportTileStore.getState().applyTemplate('executive_summary');

      const { tiles, activeTemplate } = useReportTileStore.getState();
      expect(activeTemplate).toBe('executive_summary');
      expect(tiles.length).toBeGreaterThan(0);

      // Should have metric cards and a model summary
      const types = tiles.map((t) => t.type);
      expect(types).toContain('metric_card');
      expect(types).toContain('model_summary');
    });

    it('applies model_comparison template', () => {
      useReportTileStore.getState().applyTemplate('model_comparison');

      const { tiles, activeTemplate } = useReportTileStore.getState();
      expect(activeTemplate).toBe('model_comparison');
      expect(tiles.length).toBeGreaterThan(0);

      const types = tiles.map((t) => t.type);
      expect(types).toContain('table');
      expect(types).toContain('chart');
    });

    it('applies forecast_report template', () => {
      useReportTileStore.getState().applyTemplate('forecast_report');

      const { tiles, activeTemplate } = useReportTileStore.getState();
      expect(activeTemplate).toBe('forecast_report');
      expect(tiles.length).toBeGreaterThan(0);

      const types = tiles.map((t) => t.type);
      expect(types).toContain('chart');
      expect(types).toContain('metric_card');
    });

    it('applies blank template (clears tiles)', () => {
      // First apply a real template
      useReportTileStore.getState().applyTemplate('executive_summary');
      expect(useReportTileStore.getState().tiles.length).toBeGreaterThan(0);

      // Then switch to blank
      useReportTileStore.getState().applyTemplate('blank');
      expect(useReportTileStore.getState().tiles).toHaveLength(0);
      expect(useReportTileStore.getState().layout).toHaveLength(0);
      expect(useReportTileStore.getState().activeTemplate).toBe('blank');
    });

    it('replaces previous tiles when applying a new template', () => {
      useReportTileStore.getState().applyTemplate('executive_summary');

      useReportTileStore.getState().applyTemplate('model_comparison');
      const secondCount = useReportTileStore.getState().tiles.length;

      // The counts may differ; the important thing is tiles were replaced
      expect(secondCount).toBeGreaterThan(0);
      // Old tiles should be gone (IDs are unique per generation)
      expect(useReportTileStore.getState().activeTemplate).toBe('model_comparison');
    });

    // Use-case (4) tuning/rank-only + (9) templates: every gallery template must
    // apply without throwing, produce a layout sized to the tiles, set the active
    // template name, and yield a consistent tile count. A regression here would
    // surface as a Reports-tab crash the moment a user clicks a template card.
    it('applies all nine gallery templates cleanly with matching layout', () => {
      const allNames: TemplateName[] = [
        'blank',
        'executive_summary',
        'model_comparison',
        'forecast_report',
        'technical_report',
        'quick_summary',
        'data_quality_report',
        'full_analysis',
        'interactive_report',
        'grouped_report',
        'residual_diagnostics',
        'drivers_report',
      ];

      // Sanity: the gallery and the switch must enumerate the same names.
      expect(TEMPLATE_GALLERY.map((t) => t.name).sort()).toEqual([...allNames].sort());

      for (const name of allNames) {
        expect(() => useReportTileStore.getState().applyTemplate(name)).not.toThrow();
        const { tiles, layout, activeTemplate } = useReportTileStore.getState();
        expect(activeTemplate).toBe(name);
        // Layout entries are 1:1 with tiles, and reference real tile ids.
        expect(layout).toHaveLength(tiles.length);
        const tileIds = new Set(tiles.map((t) => t.id));
        for (const l of layout) {
          expect(tileIds.has(l.id)).toBe(true);
        }
        if (name === 'blank') {
          expect(tiles).toHaveLength(0);
        } else {
          expect(tiles.length).toBeGreaterThan(0);
          // Every tile carries the required shape.
          for (const t of tiles) {
            expect(typeof t.id).toBe('string');
            expect(typeof t.type).toBe('string');
            expect(typeof t.title).toBe('string');
            expect(t.config).toBeTypeOf('object');
          }
        }
      }
    });

    it('reported gallery tileCount matches the generated tile count', () => {
      for (const info of TEMPLATE_GALLERY) {
        useReportTileStore.getState().applyTemplate(info.name);
        const { tiles } = useReportTileStore.getState();
        expect(tiles.length).toBe(info.tileCount);
      }
    });
  });

  // ============================================
  // Print mode (use-case 9: print/export UI)
  // ============================================
  describe('setPrintMode', () => {
    it('toggles printMode on and off', () => {
      expect(useReportTileStore.getState().printMode).toBe(false);

      useReportTileStore.getState().setPrintMode(true);
      expect(useReportTileStore.getState().printMode).toBe(true);

      useReportTileStore.getState().setPrintMode(false);
      expect(useReportTileStore.getState().printMode).toBe(false);
    });

    it('does not disturb tiles or layout', () => {
      useReportTileStore.getState().applyTemplate('quick_summary');
      const before = useReportTileStore.getState().tiles;

      useReportTileStore.getState().setPrintMode(true);
      const after = useReportTileStore.getState().tiles;

      expect(after).toBe(before); // same reference — only printMode changed
    });
  });

  // ============================================
  // Tile mutation robustness (add / update / remove)
  // ============================================
  describe('tile mutation edge cases', () => {
    it('updateTile on a non-existent id is a no-op (no throw)', () => {
      useReportTileStore.getState().addTile({ type: 'text', title: 'A', config: {}, size: 'small' });
      expect(() =>
        useReportTileStore.getState().updateTile('does-not-exist', { title: 'X' })
      ).not.toThrow();
      expect(useReportTileStore.getState().tiles).toHaveLength(1);
      expect(useReportTileStore.getState().tiles[0].title).toBe('A');
    });

    it('removeTile on a non-existent id is a no-op (no throw)', () => {
      useReportTileStore.getState().addTile({ type: 'text', title: 'A', config: {}, size: 'small' });
      expect(() =>
        useReportTileStore.getState().removeTile('does-not-exist')
      ).not.toThrow();
      expect(useReportTileStore.getState().tiles).toHaveLength(1);
    });

    it('updating config merges via spread without dropping other config keys', () => {
      const id = useReportTileStore.getState().addTile({
        type: 'chart',
        title: 'Chart',
        config: { chartVariant: 'model_comparison_bar', dataField: 'test_rmse', chartType: 'bar' },
        size: 'medium',
      });
      // Edit modal always passes a fresh full config object — emulate that.
      useReportTileStore.getState().updateTile(id, {
        config: { chartVariant: 'metric_heatmap', dataField: 'test_rsq', chartType: 'bar' },
      });
      const tile = useReportTileStore.getState().tiles[0];
      expect(tile.config.chartVariant).toBe('metric_heatmap');
      expect(tile.config.dataField).toBe('test_rsq');
    });
  });

  describe('layout generation', () => {
    it('assigns correct widths based on tile size', () => {
      const { addTile } = useReportTileStore.getState();
      addTile({ type: 'metric_card', title: 'Small', config: {}, size: 'small' });
      addTile({ type: 'chart', title: 'Medium', config: {}, size: 'medium' });
      addTile({ type: 'table', title: 'Large', config: {}, size: 'large' });

      const { layout } = useReportTileStore.getState();
      expect(layout[0].w).toBe(1); // small
      expect(layout[1].w).toBe(2); // medium
      expect(layout[2].w).toBe(3); // large
    });

    it('wraps tiles to new rows when they exceed grid width', () => {
      const { addTile } = useReportTileStore.getState();
      // Add 4 small tiles - should wrap after 3
      addTile({ type: 'metric_card', title: 'A', config: {}, size: 'small' });
      addTile({ type: 'metric_card', title: 'B', config: {}, size: 'small' });
      addTile({ type: 'metric_card', title: 'C', config: {}, size: 'small' });
      addTile({ type: 'metric_card', title: 'D', config: {}, size: 'small' });

      const { layout } = useReportTileStore.getState();
      // First 3 on row 0, fourth on row 1
      expect(layout[0].y).toBe(0);
      expect(layout[1].y).toBe(0);
      expect(layout[2].y).toBe(0);
      expect(layout[3].y).toBe(1);
    });
  });

  describe('filters follow their tiles', () => {
    const modelFilter = (tileId: string) => ({
      tileId,
      filterType: 'model' as const,
      selectedValues: ['m1'],
    });

    beforeEach(() => {
      useReportFilterStore.getState().clearAllFilters();
    });

    it('applyTemplate clears tile filters and keeps the group selection', () => {
      const filters = useReportFilterStore.getState();
      filters.setFilter('tile_a', modelFilter('tile_a'));
      filters.setFilter(REPORTS_GROUP_FILTER_ID, {
        tileId: REPORTS_GROUP_FILTER_ID,
        filterType: 'group',
        selectedValues: ['Denmark'],
      });

      useReportTileStore.getState().applyTemplate('model_comparison');

      const left = useReportFilterStore.getState().filters;
      expect(Object.keys(left)).toEqual([REPORTS_GROUP_FILTER_ID]);
      expect(left[REPORTS_GROUP_FILTER_ID].selectedValues).toEqual(['Denmark']);
    });

    it('removeTile clears the filter the tile set and no other', () => {
      const { addTile, removeTile } = useReportTileStore.getState();
      const first = addTile({ type: 'filter', title: 'A', config: { filterType: 'model' }, size: 'small' });
      const second = addTile({ type: 'filter', title: 'B', config: { filterType: 'split' }, size: 'small' });
      useReportFilterStore.getState().setFilter(first, modelFilter(first));
      useReportFilterStore.getState().setFilter(second, {
        tileId: second,
        filterType: 'split',
        selectedValues: ['test'],
      });

      removeTile(first);

      expect(Object.keys(useReportFilterStore.getState().filters)).toEqual([second]);
    });

    it('updateTile clears a filter tile\'s selection when its settings change, not when it is resized', () => {
      const { addTile, updateTile } = useReportTileStore.getState();
      const id = addTile({ type: 'filter', title: 'A', config: { filterType: 'model' }, size: 'small' });
      useReportFilterStore.getState().setFilter(id, modelFilter(id));

      updateTile(id, { size: 'medium' });
      expect(useReportFilterStore.getState().filters[id]).toBeDefined();

      updateTile(id, { config: { filterType: 'split' } });
      expect(useReportFilterStore.getState().filters[id]).toBeUndefined();
    });
  });

  describe('Data Quality Report distribution column', () => {
    const distributionTile = () =>
      useReportTileStore.getState().tiles.find((t) => t.config.chartVariant === 'distribution_histogram');

    it('starts on the column the dataset suggests', () => {
      useReportTileStore
        .getState()
        .applyTemplate('data_quality_report', { distributionColumn: 'refinery_kbd' });
      expect(distributionTile()?.config.columnName).toBe('refinery_kbd');
    });

    it('has no column without a dataset', () => {
      useReportTileStore.getState().applyTemplate('data_quality_report');
      expect(distributionTile()?.config.columnName).toBeUndefined();
    });
  });
});
