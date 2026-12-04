/**
 * U9 guard: a status token (`--success`, `--warning`, `--destructive`,
 * `--error`, `--info`) is not a text colour. Text uses the text-safe twin
 * (`--success-text` and so on, see index.css); fills, borders, backgrounds,
 * chart colours and icons keep the status token.
 *
 * This scans the source, so a new `text-[var(--warning)]` fails here.
 */
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

const SRC = resolve(__dirname, '../..');
const STATUS = '(?:success|warning|destructive|error|danger|info|status-pass|status-warn|status-fail)';

/** SVG elements: a colour on one of these paints a shape, not text. */
const SHAPE_TAGS = new Set(['svg', 'path', 'circle', 'rect', 'line', 'polyline', 'polygon', 'g']);

/**
 * Places that keep a status token as `color` on purpose. Each paints an icon
 * (a shape, 3:1 is the bar and the tokens clear it), not text.
 */
const ALLOWED_CSS: Record<string, string> = {
  'preview-orbital/surfaces/SectionSurface.module.css::.errorIconWrap':
    'the round holder of the error icon; `color` paints the icon stroke',
  'preview-orbital/pipeline/WorkflowPipeline.module.css::.failed .glyph':
    'the stage glyph of a failed stage; `color` paints the glyph icon',
};
function sourceFiles(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) {
      if (name !== '__tests__' && name !== 'node_modules') sourceFiles(path, out);
    } else if (/\.(tsx?|css)$/.test(name) && !/\.test\.tsx?$/.test(name)) {
      out.push(path);
    }
  }
  return out;
}

function lucideImports(source: string): Set<string> {
  const names = new Set<string>();
  for (const match of source.matchAll(/import\s*(?:type\s*)?\{([^}]*)\}\s*from\s*'lucide-react'/g)) {
    for (const part of match[1].split(',')) {
      const name = part.trim().split(' as ').pop()!.trim();
      if (name) names.add(name);
    }
  }
  return names;
}

/** Name of the JSX opening tag the position sits in, or null when it is not inside one. */
function enclosingTag(source: string, position: number): string | null {
  let at = position;
  for (;;) {
    at = source.lastIndexOf('<', at - 1);
    if (at < 0) return null;
    const tag = /^<([A-Za-z][\w.]*)/.exec(source.slice(at, at + 80));
    if (!tag) continue;
    return source.slice(at, position).replace(/=>/g, '').includes('>') ? null : tag[1];
  }
}

function isIconTag(tag: string | null, icons: Set<string>): boolean {
  return tag !== null && (SHAPE_TAGS.has(tag) || icons.has(tag) || tag.endsWith('Icon'));
}

const lineOf = (source: string, index: number) => source.slice(0, index).split('\n').length;

const TEXT_CLASS = new RegExp(`text-\\[[^\\]]*var\\(--${STATUS}\\)[^\\]]*\\]`, 'g');
// `text-[var(${name})]`: a token chosen at run time, with no `-text` after it.
const BUILT_CLASS = /text-\[[^\]]*var\(\$\{[^}]*\}\)/g;
const INLINE_COLOR = new RegExp(`\\bcolor:\\s*[^,;}\\n]*var\\(--${STATUS}\\)`, 'g');

/** Every status token used as a text colour in one TS / TSX source. */
function textUses(source: string): Array<{ index: number; text: string }> {
  const icons = lucideImports(source);
  const found: Array<{ index: number; text: string }> = [];
  for (const pattern of [TEXT_CLASS, BUILT_CLASS, INLINE_COLOR]) {
    for (const match of source.matchAll(pattern)) {
      if (isIconTag(enclosingTag(source, match.index), icons)) continue;
      found.push({ index: match.index, text: match[0] });
    }
  }
  return found;
}

describe('status tokens are not used as text colours', () => {
  const files = sourceFiles(SRC);

  it('no Tailwind text class or inline `color` reads a status token (icons excepted)', () => {
    const offenders: string[] = [];
    for (const file of files.filter((f) => /\.tsx?$/.test(f))) {
      const source = readFileSync(file, 'utf8');
      for (const use of textUses(source)) {
        offenders.push(`${relative(SRC, file)}:${lineOf(source, use.index)} ${use.text}`);
      }
    }
    expect(offenders).toEqual([]);
  });

  it('no stylesheet rule sets `color` to a status token (listed icon holders excepted)', () => {
    const offenders: string[] = [];
    const used = new Set<string>();
    for (const file of files.filter((f) => f.endsWith('.css'))) {
      const css = readFileSync(file, 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
      for (const rule of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
        if (!new RegExp(`(?:^|[;\\s])color\\s*:[^;]*var\\(--${STATUS}\\)`).test(rule[2])) continue;
        const key = `${relative(SRC, file)}::${rule[1].trim().replace(/\s+/g, ' ')}`;
        if (key in ALLOWED_CSS) used.add(key);
        else offenders.push(key);
      }
    }
    expect(offenders).toEqual([]);
    // An entry that no longer matches anything is removed, not left to rot.
    expect([...used].sort()).toEqual(Object.keys(ALLOWED_CSS).sort());
  });

  it('the scan catches a status token used as text, and lets an icon through', () => {
    const uses = (source: string) => textUses(source).map((use) => use.text);
    expect(uses('<p className="text-sm text-[var(--warning)]">Late</p>')).toEqual(['text-[var(--warning)]']);
    expect(uses('<a className="hover:text-[var(--destructive)]">x</a>')).toEqual(['text-[var(--destructive)]']);
    expect(uses('<p className="text-[color-mix(in_srgb,var(--info)_60%,transparent)]">x</p>')).toHaveLength(1);
    expect(uses("const tone = { bad: 'text-[var(--error)]' };")).toEqual(['text-[var(--error)]']);
    expect(uses('<b className={`text-[var(${token})]`}>x</b>')).toHaveLength(1);
    expect(uses("<span style={{ color: 'var(--success)' }}>ok</span>")).toHaveLength(1);
    expect(uses("<span style={{ color: ok ? 'var(--success)' : 'var(--text-muted)' }}>ok</span>")).toHaveLength(1);

    expect(uses('<p className="text-[var(--warning-text)]">Late</p>')).toEqual([]);
    expect(uses('<b className={`text-[var(${token}-text)]`}>x</b>')).toEqual([]);
    expect(uses('<div className="bg-[var(--warning)] border-[var(--warning)]" />')).toEqual([]);
    expect(uses("<div style={{ backgroundColor: 'var(--success)', borderColor: 'var(--info)' }} />")).toEqual([]);
    const icon = "import { AlertTriangle } from 'lucide-react';\n<AlertTriangle className=\"w-4 text-[var(--warning)]\" />";
    expect(uses(icon)).toEqual([]);
    expect(uses('<svg className="text-[var(--info)]" />')).toEqual([]);
    expect(uses("<StatusIcon style={{ color: 'var(--success)' }} />")).toEqual([]);
  });
});
