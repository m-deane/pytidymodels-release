/**
 * Date hierarchy and aggregation utilities for model comparison.
 * Matches the Plotly Dash implementation in py_visualize/dash/callbacks/model_comparison_cb.py
 */

/**
 * Base output row with date column
 */
export interface OutputRow {
  date: string;
  [key: string]: unknown;
}

/**
 * Output row with all hierarchy columns added
 */
export interface OutputWithHierarchy extends OutputRow {
  year: number;
  quarter: string;  // Q1, Q2, Q3, Q4
  month: string;    // YYYY-MM format
  month_label: string;  // Jan, Feb, etc.
  week: string;     // W01, W02, etc.
  season: string;   // Winter, Spring, Summer, Fall
}

/**
 * Valid hierarchy levels for aggregation
 */
export type HierarchyLevel = 'year' | 'quarter' | 'month' | 'week' | 'season' | 'month_label' | 'split';

/**
 * Add all date hierarchy columns to data array.
 *
 * Matches Python implementation (lines 58-92):
 * - Year: Full year as number
 * - Quarter: Q1, Q2, Q3, Q4
 * - Month: YYYY-MM format
 * - Month Label: Jan, Feb, etc.
 * - Week: W01, W02, etc.
 * - Season: Winter (Dec-Feb), Spring (Mar-May), Summer (Jun-Aug), Fall (Sep-Nov)
 *
 * @param data - Array of output rows with date column
 * @returns Array with hierarchy columns added
 */
export function addHierarchyColumns<T extends OutputRow>(
  data: T[]
): (T & Partial<OutputWithHierarchy>)[] {
  if (!data || data.length === 0) {
    return data;
  }

  // Check if date column exists
  const hasDateColumn = data.some(row => 'date' in row && row.date !== null && row.date !== undefined);
  if (!hasDateColumn) {
    return data;
  }

  return data.map(row => {
    // If no date, return as-is
    if (!row.date) {
      return row;
    }

    const date = new Date(row.date);

    // Check for invalid date
    if (isNaN(date.getTime())) {
      return row;
    }

    // Year
    const year = date.getFullYear();

    // Quarter (Q1, Q2, Q3, Q4)
    const quarter = `Q${Math.floor(date.getMonth() / 3) + 1}`;

    // Month (YYYY-MM format)
    const monthNum = (date.getMonth() + 1).toString().padStart(2, '0');
    const month = `${year}-${monthNum}`;

    // Month Label (Jan, Feb, etc.)
    const monthLabel = date.toLocaleDateString('en-US', { month: 'short' });

    // Week Number (W01, W02, etc.)
    const week = `W${getWeekNumber(date).toString().padStart(2, '0')}`;

    // Season (Winter: Dec-Feb, Spring: Mar-May, Summer: Jun-Aug, Fall: Sep-Nov)
    const monthIndex = date.getMonth() + 1; // 1-12
    let season: string;
    if (monthIndex === 12 || monthIndex === 1 || monthIndex === 2) {
      season = 'Winter';
    } else if (monthIndex >= 3 && monthIndex <= 5) {
      season = 'Spring';
    } else if (monthIndex >= 6 && monthIndex <= 8) {
      season = 'Summer';
    } else { // 9, 10, 11
      season = 'Fall';
    }

    return {
      ...row,
      year,
      quarter,
      month,
      month_label: monthLabel,
      week,
      season,
    };
  });
}

/**
 * Get ISO week number for a date.
 * Matches Python's dt.isocalendar().week
 *
 * @param date - Date object
 * @returns ISO week number (1-53)
 */
function getWeekNumber(date: Date): number {
  // Copy date to avoid mutation
  const d = new Date(Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()));

  // Set to nearest Thursday: current date + 4 - current day number
  // Make Sunday's day number 7
  const dayNum = d.getUTCDay() || 7;
  d.setUTCDate(d.getUTCDate() + 4 - dayNum);

  // Get first day of year
  const yearStart = new Date(Date.UTC(d.getUTCFullYear(), 0, 1));

  // Calculate full weeks to nearest Thursday
  const weekNum = Math.ceil((((d.getTime() - yearStart.getTime()) / 86400000) + 1) / 7);

  return weekNum;
}

/**
 * Transform selected model IDs to aggregated format for grouped analysis.
 *
 * Matches Python implementation (lines 95-126):
 * - Original format: "wflow_id | group | model"
 * - Aggregated format: "wflow_id | ALL | model"
 * - Handles 2-part format: "wflow_id | model" -> "wflow_id | ALL | model"
 * - Removes duplicates
 *
 * @param selectedModelIds - List of original model_unique IDs
 * @returns List of transformed model_unique IDs with group replaced by 'ALL'
 */
export function transformModelIdsForGroupedAnalysis(
  selectedModelIds: string[]
): string[] {
  const aggregatedModelIds: string[] = [];

  for (const modelId of selectedModelIds) {
    const parts = String(modelId).split(' | ');

    if (parts.length >= 3) {
      // Extract wflow_id and model, replace group with ALL
      const wflowId = parts[0];
      const model = parts[parts.length - 1]; // Last part is always model
      aggregatedModelIds.push(`${wflowId} | ALL | ${model}`);
    } else if (parts.length === 2) {
      // Already in "wflow_id | model" format
      aggregatedModelIds.push(`${parts[0]} | ALL | ${parts[1]}`);
    } else {
      aggregatedModelIds.push(modelId);
    }
  }

  // Remove duplicates (multiple groups same workflow -> one aggregated entry)
  return Array.from(new Set(aggregatedModelIds));
}

/**
 * Aggregate data by multiple hierarchy levels.
 *
 * Matches Python implementation (lines 129-188):
 * - Groups by hierarchy levels and optional group columns
 * - Aggregates value columns using mean
 * - Creates combined 'period' label
 *
 * @param data - Data with hierarchy columns added
 * @param hierarchyLevels - List of hierarchy levels to group by
 * @param valueColumns - Columns to aggregate (using mean)
 * @param groupColumns - Additional columns to group by (e.g., ['model'])
 * @returns Aggregated data with period column
 */
export function aggregateByHierarchy<T extends OutputWithHierarchy>(
  data: T[],
  hierarchyLevels: HierarchyLevel[],
  valueColumns: string[],
  groupColumns?: string[]
): Record<string, unknown>[] {
  // Default to month if no hierarchy levels
  const levels = hierarchyLevels.length > 0 ? hierarchyLevels : ['month' as HierarchyLevel];

  // Build group columns
  const groupers: string[] = [];
  if (groupColumns) {
    groupers.push(...groupColumns);
  }

  // Add hierarchy columns that exist in data
  for (const level of levels) {
    if (data.length > 0 && level in data[0]) {
      groupers.push(level);
    }
  }

  if (groupers.length === 0) {
    return data;
  }

  // Filter value columns that exist in data
  const validValueColumns = valueColumns.filter(col =>
    data.length > 0 && col in data[0]
  );

  if (validValueColumns.length === 0) {
    return data;
  }

  // Group and aggregate
  const groups = new Map<string, T[]>();

  for (const row of data) {
    // Create group key
    const keyParts = groupers.map(col => String(row[col] ?? ''));
    const key = keyParts.join('|||');

    if (!groups.has(key)) {
      groups.set(key, []);
    }
    groups.get(key)!.push(row);
  }

  // Aggregate each group
  const aggregated: Record<string, unknown>[] = [];

  Array.from(groups.entries()).forEach(([_key, groupRows]) => {
    const aggRow: Record<string, unknown> = {};

    // Set grouper columns
    groupers.forEach((col) => {
      aggRow[col] = groupRows[0][col];
    });

    // Aggregate value columns (mean)
    for (const col of validValueColumns) {
      const values = groupRows
        .map(row => row[col])
        .filter((val): val is number => typeof val === 'number' && !isNaN(val));

      if (values.length > 0) {
        aggRow[col] = values.reduce((sum, val) => sum + val, 0) / values.length;
      } else {
        aggRow[col] = null;
      }
    }

    aggregated.push(aggRow);
  });

  // Create combined period label
  if (levels.length > 0) {
    for (const row of aggregated) {
      const periodParts: string[] = [];

      for (const level of levels) {
        if (level in row && row[level] !== null && row[level] !== undefined) {
          periodParts.push(String(row[level]));
        }
      }

      if (periodParts.length > 0) {
        row.period = periodParts.join(' | ');
      }
    }
  }

  return aggregated;
}

/**
 * Get human-readable label for hierarchy level.
 *
 * @param level - Hierarchy level
 * @returns Human-readable label
 */
export function getHierarchyLabel(level: HierarchyLevel | string): string {
  const labels: Record<string, string> = {
    year: 'Year',
    quarter: 'Quarter',
    month: 'Month',
    month_label: 'Month',
    week: 'Week',
    season: 'Season',
    split: 'Split',
  };

  return labels[level] || level;
}

/**
 * Combine hierarchy period values into a single label.
 *
 * @param levels - Hierarchy levels to combine
 * @param row - Row with hierarchy columns
 * @returns Combined period label
 */
export function combineHierarchyPeriods(
  levels: HierarchyLevel[],
  row: Partial<OutputWithHierarchy>
): string {
  const parts: string[] = [];

  for (const level of levels) {
    const value = row[level];
    if (value !== null && value !== undefined) {
      parts.push(String(value));
    }
  }

  return parts.join(' | ');
}

/**
 * Get all available hierarchy levels from data.
 *
 * @param data - Data to check for hierarchy columns
 * @returns List of available hierarchy levels
 */
export function getAvailableHierarchyLevels<T extends Partial<OutputWithHierarchy>>(
  data: T[]
): HierarchyLevel[] {
  if (!data || data.length === 0) {
    return [];
  }

  const allLevels: HierarchyLevel[] = ['year', 'quarter', 'month', 'month_label', 'week', 'season', 'split'];
  const firstRow = data[0];

  return allLevels.filter(level => level in firstRow);
}

/**
 * Check if data has hierarchy columns.
 *
 * @param data - Data to check
 * @returns True if data has at least one hierarchy column
 */
export function hasHierarchyColumns<T extends Record<string, unknown>>(
  data: T[]
): boolean {
  if (!data || data.length === 0) {
    return false;
  }

  const hierarchyColumns = ['year', 'quarter', 'month', 'month_label', 'week', 'season'];
  const firstRow = data[0];

  return hierarchyColumns.some(col => col in firstRow);
}
