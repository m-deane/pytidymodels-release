/**
 * Minimal CSV → records parser for forecast new_data upload.
 * Kept separate from ForecastPanel so unit tests don't pull Plotly.
 */
export function parseCsvToRecords(text: string): Array<Record<string, unknown>> {
  const lines = text
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .map((l) => l.trimEnd())
    .filter((l) => l.length > 0);
  if (lines.length < 2) return [];
  const headers = splitCsvLine(lines[0]);
  if (headers.length === 0 || headers.some((h) => !h)) {
    throw new Error('CSV header row is empty or malformed');
  }
  return lines.slice(1).map((line, idx) => {
    const cells = splitCsvLine(line);
    if (cells.length !== headers.length) {
      throw new Error(
        `Row ${idx + 2} has ${cells.length} columns; expected ${headers.length}`
      );
    }
    const row: Record<string, unknown> = {};
    headers.forEach((h, i) => {
      const raw = cells[i];
      const asNum = Number(raw);
      row[h] =
        raw !== '' &&
        Number.isFinite(asNum) &&
        /^-?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(raw)
          ? asNum
          : raw;
    });
    return row;
  });
}

function splitCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (inQuotes) {
      if (ch === '"') {
        if (line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}
