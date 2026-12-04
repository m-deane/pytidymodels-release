/**
 * CSV Parser Utility
 * Parses CSV files and infers data types for preview
 */

export interface ParsedColumn {
  name: string;
  dtype: string;
  nullCount: number;
  uniqueCount: number;
  sample: unknown[];
}

export interface ParsedCSV {
  columns: string[];
  data: Record<string, unknown>[];
  dtypes: Record<string, string>;
  columnInfo: ParsedColumn[];
  rowCount: number;
  parseErrors: string[];
  /** Min/max dates per datetime column, computed over ALL rows (not just preview). */
  dateRanges?: Record<string, { minDate: string; maxDate: string }>;
  /** Per-group stats from backend (full dataset): {groupCol: [{group, count, minDate, maxDate}]} */
  groupStats?: Record<string, Array<{ group: string; count: number; minDate?: string; maxDate?: string }>>;
}

/**
 * Infer data type from an array of values
 */
function inferDataType(values: unknown[]): string {
  const nonNullValues = values.filter(v => v !== null && v !== undefined && v !== '');

  if (nonNullValues.length === 0) return 'object';

  // Check if all values are booleans
  const boolPatterns = ['true', 'false', 'yes', 'no', '1', '0', 't', 'f', 'y', 'n'];
  const allBool = nonNullValues.every(v => {
    const str = String(v).toLowerCase().trim();
    return boolPatterns.includes(str);
  });
  if (allBool) return 'bool';

  // Check if all values are integers
  const allInt = nonNullValues.every(v => {
    const num = Number(v);
    return !isNaN(num) && Number.isInteger(num);
  });
  if (allInt) return 'int64';

  // Check if all values are floats
  const allFloat = nonNullValues.every(v => {
    const num = Number(v);
    return !isNaN(num);
  });
  if (allFloat) return 'float64';

  // Check if all values are dates
  const datePatterns = [
    /^\d{4}-\d{2}-\d{2}$/,                    // YYYY-MM-DD
    /^\d{2}\/\d{2}\/\d{4}$/,                  // MM/DD/YYYY
    /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}/,   // ISO datetime
    /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}/,   // YYYY-MM-DD HH:MM:SS
  ];
  const allDate = nonNullValues.every(v => {
    const str = String(v).trim();
    return datePatterns.some(p => p.test(str)) || !isNaN(Date.parse(str));
  });
  if (allDate) return 'datetime64[ns]';

  return 'object';
}

/**
 * Parse a CSV string into structured data
 */
export function parseCSV(csvString: string, maxPreviewRows: number = 100): ParsedCSV {
  const parseErrors: string[] = [];

  // Strip BOM character if present (common in Excel-exported CSVs)
  const cleanedString = csvString.replace(/^\uFEFF/, '');

  const lines = cleanedString.split(/\r?\n/).filter(line => line.trim().length > 0);

  if (lines.length === 0) {
    return {
      columns: [],
      data: [],
      dtypes: {},
      columnInfo: [],
      rowCount: 0,
      parseErrors: ['Empty file'],
    };
  }

  // Parse header
  const columns = parseCSVLine(lines[0]);

  // Parse data rows
  const data: Record<string, unknown>[] = [];
  const columnValues: Record<string, unknown[]> = {};

  columns.forEach(col => {
    columnValues[col] = [];
  });

  for (let i = 1; i < lines.length && i <= maxPreviewRows; i++) {
    const values = parseCSVLine(lines[i]);

    if (values.length !== columns.length) {
      parseErrors.push(`Row ${i}: Expected ${columns.length} columns, got ${values.length}`);
      continue;
    }

    const row: Record<string, unknown> = {};
    columns.forEach((col, idx) => {
      const value = parseValue(values[idx]);
      row[col] = value;
      columnValues[col].push(value);
    });

    data.push(row);
  }

  // Infer data types
  const dtypes: Record<string, string> = {};
  const columnInfo: ParsedColumn[] = [];

  columns.forEach(col => {
    const values = columnValues[col];
    const dtype = inferDataType(values);
    dtypes[col] = dtype;

    const nullCount = values.filter(v => v === null || v === undefined || v === '').length;
    const uniqueValues = new Set(values.filter(v => v !== null && v !== undefined && v !== ''));

    columnInfo.push({
      name: col,
      dtype,
      nullCount,
      uniqueCount: uniqueValues.size,
      sample: values.slice(0, 5),
    });
  });

  // Compute min/max date ranges and per-group stats over ALL rows
  const dateColumns = columnInfo.filter(c => c.dtype === 'datetime64[ns]').map(c => c.name);
  const objectColumns = columnInfo.filter(c => c.dtype === 'object').map(c => c.name);
  const dateRanges: Record<string, { minDate: string; maxDate: string }> = {};
  const groupStats: Record<string, Array<{ group: string; count: number; minDate?: string; maxDate?: string }>> = {};

  // Track date min/max and per-group stats in a single pass over all rows
  const dateColIndices = dateColumns.map(col => columns.indexOf(col));
  const objColIndices = objectColumns.map(col => columns.indexOf(col));
  const dateMins: (number | null)[] = dateColIndices.map(() => null);
  const dateMaxs: (number | null)[] = dateColIndices.map(() => null);

  // Per-group tracking: {colIdx -> {groupVal -> {count, minTs, maxTs}}}
  const groupTrackers: Record<number, Record<string, { count: number; minTs: number | null; maxTs: number | null }>> = {};
  for (const idx of objColIndices) {
    groupTrackers[idx] = {};
  }

  const firstDateIdx = dateColIndices.length > 0 ? dateColIndices[0] : -1;

  for (let i = 1; i < lines.length; i++) {
    const values = parseCSVLine(lines[i]);

    // Track date min/max
    for (let j = 0; j < dateColIndices.length; j++) {
      const raw = values[dateColIndices[j]];
      if (raw !== undefined && raw !== null && raw !== '') {
        const ts = Date.parse(String(raw).trim());
        if (!isNaN(ts)) {
          if (dateMins[j] === null || ts < dateMins[j]!) dateMins[j] = ts;
          if (dateMaxs[j] === null || ts > dateMaxs[j]!) dateMaxs[j] = ts;
        }
      }
    }

    // Track per-group stats
    const rowDateTs = firstDateIdx >= 0 ? Date.parse(String(values[firstDateIdx] || '').trim()) : NaN;
    for (const idx of objColIndices) {
      const gval = values[idx];
      if (gval !== undefined && gval !== null && gval !== '') {
        const key = String(gval).trim();
        if (!groupTrackers[idx][key]) {
          groupTrackers[idx][key] = { count: 0, minTs: null, maxTs: null };
        }
        const tracker = groupTrackers[idx][key];
        tracker.count++;
        if (!isNaN(rowDateTs)) {
          if (tracker.minTs === null || rowDateTs < tracker.minTs) tracker.minTs = rowDateTs;
          if (tracker.maxTs === null || rowDateTs > tracker.maxTs) tracker.maxTs = rowDateTs;
        }
      }
    }
  }

  // Build dateRanges
  for (let j = 0; j < dateColumns.length; j++) {
    if (dateMins[j] !== null && dateMaxs[j] !== null) {
      dateRanges[dateColumns[j]] = {
        minDate: new Date(dateMins[j]!).toISOString().split('T')[0],
        maxDate: new Date(dateMaxs[j]!).toISOString().split('T')[0],
      };
    }
  }

  // Build groupStats (only for columns with 2-200 unique values, i.e. likely groups)
  for (let k = 0; k < objColIndices.length; k++) {
    const idx = objColIndices[k];
    const colName = objectColumns[k];
    const tracker = groupTrackers[idx];
    const uniqueCount = Object.keys(tracker).length;
    if (uniqueCount >= 2 && uniqueCount <= 200) {
      groupStats[colName] = Object.entries(tracker)
        .map(([group, info]) => {
          const entry: { group: string; count: number; minDate?: string; maxDate?: string } = {
            group,
            count: info.count,
          };
          if (info.minTs !== null) entry.minDate = new Date(info.minTs).toISOString().split('T')[0];
          if (info.maxTs !== null) entry.maxDate = new Date(info.maxTs).toISOString().split('T')[0];
          return entry;
        })
        .sort((a, b) => a.group.localeCompare(b.group));
    }
  }

  return {
    columns,
    data,
    dtypes,
    columnInfo,
    rowCount: lines.length - 1,
    parseErrors,
    dateRanges,
    groupStats: Object.keys(groupStats).length > 0 ? groupStats : undefined,
  };
}

/**
 * Parse a single CSV line handling quoted fields
 */
function parseCSVLine(line: string): string[] {
  const result: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const char = line[i];
    const nextChar = line[i + 1];

    if (inQuotes) {
      if (char === '"' && nextChar === '"') {
        current += '"';
        i++; // Skip next quote
      } else if (char === '"') {
        inQuotes = false;
      } else {
        current += char;
      }
    } else {
      if (char === '"') {
        inQuotes = true;
      } else if (char === ',') {
        result.push(current.trim());
        current = '';
      } else {
        current += char;
      }
    }
  }

  result.push(current.trim());
  return result;
}

/**
 * Parse a value into appropriate type
 */
function parseValue(value: string): unknown {
  const trimmed = value.trim();

  if (trimmed === '' || trimmed.toLowerCase() === 'null' || trimmed.toLowerCase() === 'na' || trimmed.toLowerCase() === 'nan') {
    return null;
  }

  // Try boolean
  const lower = trimmed.toLowerCase();
  if (lower === 'true' || lower === 'yes' || lower === 't' || lower === 'y') return true;
  if (lower === 'false' || lower === 'no' || lower === 'f' || lower === 'n') return false;

  // Try number (but preserve as string if it looks like a date)
  if (!/[-/]/.test(trimmed) || /^-?\d+\.?\d*$/.test(trimmed)) {
    const num = Number(trimmed);
    if (!isNaN(num) && trimmed !== '') {
      return num;
    }
  }

  return trimmed;
}

/**
 * Read a file and return its contents as a string
 */
export function readFileAsText(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();

    reader.onload = (event) => {
      if (event.target?.result) {
        resolve(event.target.result as string);
      } else {
        reject(new Error('Failed to read file'));
      }
    };

    reader.onerror = () => {
      reject(new Error('Error reading file'));
    };

    reader.readAsText(file);
  });
}

/**
 * Parse a CSV string asynchronously using a Web Worker.
 * Falls back to synchronous parseCSV if workers are unavailable.
 */
export function parseCSVAsync(csvString: string, maxPreviewRows: number = 100): Promise<ParsedCSV> {
  return new Promise((resolve, reject) => {
    try {
      const worker = new Worker(
        new URL('./csvParser.worker.ts', import.meta.url),
        { type: 'module' }
      );

      // Timeout: if worker doesn't respond in 15s, fall back to sync parsing
      const timeout = setTimeout(() => {
        worker.terminate();
        try {
          resolve(parseCSV(csvString, maxPreviewRows));
        } catch (e) {
          reject(e);
        }
      }, 15000);

      worker.onmessage = (event: MessageEvent<ParsedCSV>) => {
        clearTimeout(timeout);
        resolve(event.data);
        worker.terminate();
      };

      worker.onerror = (_error) => {
        clearTimeout(timeout);
        worker.terminate();
        // Fallback to synchronous parsing
        try {
          resolve(parseCSV(csvString, maxPreviewRows));
        } catch (e) {
          reject(e);
        }
      };

      worker.postMessage({ csvString, maxPreviewRows });
    } catch {
      // Workers not supported, fall back to synchronous
      try {
        resolve(parseCSV(csvString, maxPreviewRows));
      } catch (e) {
        reject(e);
      }
    }
  });
}

/**
 * Sample dataset metadata for UI
 */
export interface SampleDatasetInfo {
  name: string;
  description: string;
  rows: number;
  columns: number;
  hasGroups: boolean;
  difficulty: 'beginner' | 'intermediate' | 'advanced';
  useCase: string;
}

/**
 * Built-in list for the Example Datasets card. The card shows the server's
 * own listing (GET /data/sample-datasets); this list and generateSampleDataset
 * are used only when that listing cannot be reached.
 */
export const SAMPLE_DATASETS: SampleDatasetInfo[] = [
  {
    name: 'air_passengers.csv',
    description: 'Classic monthly airline passengers (1949-1960)',
    rows: 144,
    columns: 2,
    hasGroups: false,
    difficulty: 'beginner',
    useCase: 'Simple univariate forecasting',
  },
  {
    name: 'walmart_sales.csv',
    description: 'Weekly retail sales by store and department',
    rows: 240,
    columns: 9,
    hasGroups: true,
    difficulty: 'intermediate',
    useCase: 'Multi-group forecasting with exogenous variables',
  },
  {
    name: 'energy_demand.csv',
    description: 'Hourly energy consumption with weather data',
    rows: 720,
    columns: 7,
    hasGroups: false,
    difficulty: 'intermediate',
    useCase: 'High-frequency forecasting with seasonality',
  },
  {
    name: 'rossmann_store.csv',
    description: 'Daily store sales with promotions and holidays',
    rows: 300,
    columns: 9,
    hasGroups: true,
    difficulty: 'advanced',
    useCase: 'Panel data with promotional effects',
  },
  {
    name: 'm5_sales.parquet',
    description: 'Hierarchical retail sales (M5 competition)',
    rows: 240,
    columns: 9,
    hasGroups: true,
    difficulty: 'advanced',
    useCase: 'Hierarchical time series reconciliation',
  },
  {
    name: 'preem.csv',
    description: 'Monthly refinery margin drivers with target (2020-2024)',
    rows: 57,
    columns: 10,
    hasGroups: false,
    difficulty: 'intermediate',
    useCase: 'Multivariate margin forecasting with exogenous features',
  },
  {
    name: 'refinery_margins.csv',
    description: 'Monthly refinery throughput & crack margins by country',
    rows: 1920,
    columns: 20,
    hasGroups: true,
    difficulty: 'advanced',
    useCase: 'Panel forecasting with exogenous benchmarks',
  },
  {
    name: 'jodi_crude_production.csv',
    description: 'Monthly crude oil production by country (JODI, 49 countries)',
    rows: 13121,
    columns: 8,
    hasGroups: true,
    difficulty: 'advanced',
    useCase: 'Grouped / global panel forecasting',
  },
  {
    name: 'jodi_refinery_production.csv',
    description: 'Monthly refinery intake by country (JODI, 49 countries)',
    rows: 13121,
    columns: 8,
    hasGroups: true,
    difficulty: 'advanced',
    useCase: 'Grouped / global panel forecasting',
  },
];

/**
 * Generate sample datasets for demo purposes
 */
export function generateSampleDataset(name: string): ParsedCSV {
  const datasets: Record<string, () => ParsedCSV> = {
    'walmart_sales.csv': generateWalmartSales,
    'm5_sales.parquet': generateM5Sales,
    'rossmann_store.csv': generateRossmannStore,
    'air_passengers.csv': generateAirPassengers,
    'energy_demand.csv': generateEnergyDemand,
  };

  const generator = datasets[name];
  if (generator) {
    return generator();
  }

  return {
    columns: [],
    data: [],
    dtypes: {},
    columnInfo: [],
    rowCount: 0,
    parseErrors: ['Unknown sample dataset'],
  };
}

function generateWalmartSales(): ParsedCSV {
  const columns = ['date', 'store', 'dept', 'weekly_sales', 'is_holiday', 'temperature', 'fuel_price', 'cpi', 'unemployment'];
  const data: Record<string, unknown>[] = [];

  const stores = [1, 2, 3, 4, 5];
  const depts = [1, 2, 3, 7, 8, 9, 12, 13, 14, 16];
  const startDate = new Date('2023-01-01');

  for (let week = 0; week < 20; week++) {
    const date = new Date(startDate);
    date.setDate(date.getDate() + week * 7);
    const dateStr = date.toISOString().split('T')[0];

    for (const store of stores.slice(0, 3)) {
      for (const dept of depts.slice(0, 4)) {
        data.push({
          date: dateStr,
          store,
          dept,
          weekly_sales: Math.round((15000 + Math.random() * 30000) * 100) / 100,
          is_holiday: Math.random() > 0.9,
          temperature: Math.round((40 + Math.random() * 50) * 10) / 10,
          fuel_price: Math.round((3 + Math.random() * 1.5) * 1000) / 1000,
          cpi: Math.round((210 + Math.random() * 20) * 1000) / 1000,
          unemployment: Math.round((5 + Math.random() * 4) * 100) / 100,
        });
      }
    }
  }

  return {
    columns,
    data: data.slice(0, 100),
    dtypes: {
      date: 'datetime64[ns]',
      store: 'int64',
      dept: 'int64',
      weekly_sales: 'float64',
      is_holiday: 'bool',
      temperature: 'float64',
      fuel_price: 'float64',
      cpi: 'float64',
      unemployment: 'float64',
    },
    columnInfo: columns.map(col => ({
      name: col,
      dtype: col === 'date' ? 'datetime64[ns]' : col === 'is_holiday' ? 'bool' : ['store', 'dept'].includes(col) ? 'int64' : 'float64',
      nullCount: 0,
      uniqueCount: col === 'date' ? 20 : col === 'store' ? 3 : col === 'dept' ? 4 : 100,
      sample: data.slice(0, 5).map(d => d[col]),
    })),
    rowCount: data.length,
    parseErrors: [],
  };
}

function generateM5Sales(): ParsedCSV {
  const columns = ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id', 'date', 'sales', 'sell_price'];
  const data: Record<string, unknown>[] = [];

  const items = ['FOODS_1_001', 'FOODS_1_002', 'HOBBIES_1_001', 'HOUSEHOLD_1_001'];
  const stores = ['CA_1', 'CA_2', 'TX_1', 'WI_1'];
  const startDate = new Date('2023-01-01');

  for (let day = 0; day < 30; day++) {
    const date = new Date(startDate);
    date.setDate(date.getDate() + day);
    const dateStr = date.toISOString().split('T')[0];

    for (const item of items) {
      const [cat, dept] = item.split('_');
      for (const store of stores.slice(0, 2)) {
        const [state] = store.split('_');
        data.push({
          id: `${item}_${store}_validation`,
          item_id: item,
          dept_id: `${cat}_${dept}`,
          cat_id: cat,
          store_id: store,
          state_id: state,
          date: dateStr,
          sales: Math.floor(Math.random() * 20),
          sell_price: Math.round((2 + Math.random() * 15) * 100) / 100,
        });
      }
    }
  }

  return {
    columns,
    data: data.slice(0, 100),
    dtypes: {
      id: 'object',
      item_id: 'object',
      dept_id: 'object',
      cat_id: 'object',
      store_id: 'object',
      state_id: 'object',
      date: 'datetime64[ns]',
      sales: 'int64',
      sell_price: 'float64',
    },
    columnInfo: columns.map(col => ({
      name: col,
      dtype: col === 'date' ? 'datetime64[ns]' : col === 'sales' ? 'int64' : col === 'sell_price' ? 'float64' : 'object',
      nullCount: 0,
      uniqueCount: 50,
      sample: data.slice(0, 5).map(d => d[col]),
    })),
    rowCount: data.length,
    parseErrors: [],
  };
}

function generateRossmannStore(): ParsedCSV {
  const columns = ['date', 'store', 'day_of_week', 'sales', 'customers', 'open', 'promo', 'state_holiday', 'school_holiday'];
  const data: Record<string, unknown>[] = [];

  const startDate = new Date('2023-01-01');

  for (let day = 0; day < 60; day++) {
    const date = new Date(startDate);
    date.setDate(date.getDate() + day);
    const dateStr = date.toISOString().split('T')[0];
    const dow = date.getDay();
    const isOpen = dow !== 0; // Closed on Sunday

    for (let store = 1; store <= 5; store++) {
      data.push({
        date: dateStr,
        store,
        day_of_week: dow === 0 ? 7 : dow,
        sales: isOpen ? Math.floor(3000 + Math.random() * 7000) : 0,
        customers: isOpen ? Math.floor(300 + Math.random() * 700) : 0,
        open: isOpen ? 1 : 0,
        promo: Math.random() > 0.7 ? 1 : 0,
        state_holiday: '0',
        school_holiday: Math.random() > 0.8 ? 1 : 0,
      });
    }
  }

  return {
    columns,
    data: data.slice(0, 100),
    dtypes: {
      date: 'datetime64[ns]',
      store: 'int64',
      day_of_week: 'int64',
      sales: 'int64',
      customers: 'int64',
      open: 'int64',
      promo: 'int64',
      state_holiday: 'object',
      school_holiday: 'int64',
    },
    columnInfo: columns.map(col => ({
      name: col,
      dtype: col === 'date' ? 'datetime64[ns]' : col === 'state_holiday' ? 'object' : 'int64',
      nullCount: 0,
      uniqueCount: col === 'date' ? 60 : col === 'store' ? 5 : 50,
      sample: data.slice(0, 5).map(d => d[col]),
    })),
    rowCount: data.length,
    parseErrors: [],
  };
}

function generateAirPassengers(): ParsedCSV {
  const columns = ['date', 'passengers'];
  const data: Record<string, unknown>[] = [];

  // Classic air passengers dataset: 1949-1960 monthly data
  const startDate = new Date('1949-01-01');
  const basePassengers = 112;
  const trend = 2.5; // Monthly trend increase
  const seasonality = [0, -10, -5, 15, 30, 50, 80, 75, 40, 10, -5, -15]; // Monthly seasonality

  for (let month = 0; month < 144; month++) {
    const date = new Date(startDate);
    date.setMonth(date.getMonth() + month);
    const dateStr = date.toISOString().split('T')[0].slice(0, 7) + '-01';

    const monthOfYear = month % 12;
    const trendComponent = trend * month;
    const seasonalComponent = seasonality[monthOfYear] * (1 + month / 100);
    const noise = (Math.random() - 0.5) * 15;

    const passengers = Math.round(basePassengers + trendComponent + seasonalComponent + noise);

    data.push({
      date: dateStr,
      passengers: Math.max(80, passengers),
    });
  }

  return {
    columns,
    data,
    dtypes: {
      date: 'datetime64[ns]',
      passengers: 'int64',
    },
    columnInfo: [
      {
        name: 'date',
        dtype: 'datetime64[ns]',
        nullCount: 0,
        uniqueCount: 144,
        sample: data.slice(0, 5).map(d => d.date),
      },
      {
        name: 'passengers',
        dtype: 'int64',
        nullCount: 0,
        uniqueCount: 144,
        sample: data.slice(0, 5).map(d => d.passengers),
      },
    ],
    rowCount: data.length,
    parseErrors: [],
  };
}

function generateEnergyDemand(): ParsedCSV {
  const columns = ['datetime', 'demand_mw', 'temperature', 'humidity', 'is_weekend', 'hour', 'day_of_week'];
  const data: Record<string, unknown>[] = [];

  const startDate = new Date('2023-06-01');

  for (let hour = 0; hour < 720; hour++) { // 30 days of hourly data
    const date = new Date(startDate);
    date.setHours(date.getHours() + hour);
    const dateStr = date.toISOString().slice(0, 19).replace('T', ' ');

    const hourOfDay = date.getHours();
    const dayOfWeek = date.getDay();
    const isWeekend = dayOfWeek === 0 || dayOfWeek === 6;

    // Realistic energy demand pattern
    const baseLoad = 5000;
    const hourlyPattern = [
      0.7, 0.65, 0.6, 0.58, 0.6, 0.7, 0.85, 1.0, 1.1, 1.15, 1.2, 1.18,
      1.15, 1.1, 1.05, 1.1, 1.2, 1.3, 1.25, 1.15, 1.0, 0.9, 0.8, 0.75
    ];
    const weekendFactor = isWeekend ? 0.85 : 1.0;

    // Temperature effect (higher demand when hot or cold)
    const temperature = 65 + Math.sin(hourOfDay / 24 * Math.PI * 2 - Math.PI / 2) * 15 + (Math.random() - 0.5) * 10;
    const tempEffect = Math.abs(temperature - 70) * 20;

    const humidity = 40 + Math.random() * 40;
    const noise = (Math.random() - 0.5) * 200;

    const demand = Math.round(
      baseLoad * hourlyPattern[hourOfDay] * weekendFactor + tempEffect + noise
    );

    data.push({
      datetime: dateStr,
      demand_mw: demand,
      temperature: Math.round(temperature * 10) / 10,
      humidity: Math.round(humidity),
      is_weekend: isWeekend ? 1 : 0,
      hour: hourOfDay,
      day_of_week: dayOfWeek,
    });
  }

  return {
    columns,
    data,
    dtypes: {
      datetime: 'datetime64[ns]',
      demand_mw: 'int64',
      temperature: 'float64',
      humidity: 'int64',
      is_weekend: 'int64',
      hour: 'int64',
      day_of_week: 'int64',
    },
    columnInfo: columns.map(col => ({
      name: col,
      dtype: col === 'datetime' ? 'datetime64[ns]' : col === 'temperature' ? 'float64' : 'int64',
      nullCount: 0,
      uniqueCount: col === 'datetime' ? 720 : col === 'hour' ? 24 : col === 'day_of_week' ? 7 : 500,
      sample: data.slice(0, 5).map(d => d[col]),
    })),
    rowCount: data.length,
    parseErrors: [],
  };
}
