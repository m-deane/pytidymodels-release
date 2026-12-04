/**
 * CSV Parser Web Worker
 * Offloads CSV parsing from the main thread to avoid UI jank on large files.
 */

interface ParsedColumn {
  name: string;
  dtype: string;
  nullCount: number;
  uniqueCount: number;
  sample: unknown[];
}

interface ParsedCSV {
  columns: string[];
  data: Record<string, unknown>[];
  dtypes: Record<string, string>;
  columnInfo: ParsedColumn[];
  rowCount: number;
  parseErrors: string[];
}

interface WorkerMessage {
  csvString: string;
  maxPreviewRows: number;
}

function inferDataType(values: unknown[]): string {
  const nonNullValues = values.filter(v => v !== null && v !== undefined && v !== '');
  if (nonNullValues.length === 0) return 'object';

  const boolPatterns = ['true', 'false', 'yes', 'no', '1', '0', 't', 'f', 'y', 'n'];
  const allBool = nonNullValues.every(v => {
    const str = String(v).toLowerCase().trim();
    return boolPatterns.includes(str);
  });
  if (allBool) return 'bool';

  const allInt = nonNullValues.every(v => {
    const num = Number(v);
    return !isNaN(num) && Number.isInteger(num);
  });
  if (allInt) return 'int64';

  const allFloat = nonNullValues.every(v => !isNaN(Number(v)));
  if (allFloat) return 'float64';

  const datePatterns = [
    /^\d{4}-\d{2}-\d{2}$/,
    /^\d{2}\/\d{2}\/\d{4}$/,
    /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}/,
    /^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}/,
  ];
  const allDate = nonNullValues.every(v => {
    const str = String(v).trim();
    return datePatterns.some(p => p.test(str)) || !isNaN(Date.parse(str));
  });
  if (allDate) return 'datetime64[ns]';

  return 'object';
}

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
        i++;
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

function parseValue(value: string): unknown {
  const trimmed = value.trim();

  if (trimmed === '' || trimmed.toLowerCase() === 'null' || trimmed.toLowerCase() === 'na' || trimmed.toLowerCase() === 'nan') {
    return null;
  }

  const lower = trimmed.toLowerCase();
  if (lower === 'true' || lower === 'yes' || lower === 't' || lower === 'y') return true;
  if (lower === 'false' || lower === 'no' || lower === 'f' || lower === 'n') return false;

  if (!/[-/]/.test(trimmed) || /^-?\d+\.?\d*$/.test(trimmed)) {
    const num = Number(trimmed);
    if (!isNaN(num) && trimmed !== '') return num;
  }

  return trimmed;
}

function parseCSV(csvString: string, maxPreviewRows: number = 100): ParsedCSV {
  const parseErrors: string[] = [];
  const cleanedString = csvString.replace(/^\uFEFF/, '');
  const lines = cleanedString.split(/\r?\n/).filter(line => line.trim().length > 0);

  if (lines.length === 0) {
    return { columns: [], data: [], dtypes: {}, columnInfo: [], rowCount: 0, parseErrors: ['Empty file'] };
  }

  const columns = parseCSVLine(lines[0]);
  const data: Record<string, unknown>[] = [];
  const columnValues: Record<string, unknown[]> = {};

  columns.forEach(col => { columnValues[col] = []; });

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

  return { columns, data, dtypes, columnInfo, rowCount: lines.length - 1, parseErrors };
}

// Worker message handler
self.onmessage = (event: MessageEvent<WorkerMessage>) => {
  const { csvString, maxPreviewRows } = event.data;
  const result = parseCSV(csvString, maxPreviewRows);
  self.postMessage(result);
};
