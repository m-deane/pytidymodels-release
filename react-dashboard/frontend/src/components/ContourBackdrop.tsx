/**
 * ContourBackdrop — the live app's backdrop (replaces the R3F CinematicBackdrop).
 *
 * A calm topographic field as the ONLY texture: faint iso-lines tracing a smooth
 * deterministic scalar surface (nested basins/ridges that read as a quiet loss
 * surface) over the bench gradient. Two static SVG layers — minor + major — under a
 * radial mask, so the glass content always rests on the calmest ground.
 *
 * Zero WebGL, zero three.js, zero animation. The field is sampled on a 64×40 grid
 * and traced ONCE via marching-squares into static SVG paths (sub-millisecond,
 * memoised). No render loop, no GPU context — so it honours prefers-reduced-motion
 * trivially (nothing moves) and costs ~0 CPU/GPU after first paint. Theme-reactive
 * purely through CSS tokens (index.css `:root` = dark, `[data-theme='light']` =
 * light): --contour-line / --contour-major / --contour-(major-)opacity / --scene-glow
 * / --bench-bg-from / --bench-bg-to.
 *
 * Chosen 2026-06-14 over the R3F particle/ribbon/bloom scene (top of 5 judged
 * background options). Replaces <CinematicBackdrop /> at the app root.
 */
import { useMemo, type CSSProperties } from 'react';

// Fixed viewBox units; CSS `slice` fits any viewport. Grid = sampling density.
const W = 1600;
const H = 1000;
const COLS = 64;
const ROWS = 40;
const LEVELS = 22; // contour rings; every 4th is a "major" line

/**
 * Deterministic scalar field — a few summed 2-D sinusoids plus a broad parabolic
 * bowl, so the iso-lines form organic nested basins (a quiet "loss surface")
 * rather than mechanical concentric rings. Pure math → identical every load.
 */
function field(x: number, y: number): number {
  const nx = x / W;
  const ny = y / H;
  return (
    Math.sin(nx * 3.1 + 0.6) * Math.cos(ny * 2.3 - 0.4) * 1.0 +
    Math.sin(nx * 5.7 - 1.2) * Math.cos(ny * 4.1 + 0.9) * 0.55 +
    Math.sin((nx + ny) * 6.6 + 0.3) * 0.32 +
    Math.cos((nx - ny) * 4.4 - 0.7) * 0.4 +
    -((nx - 0.62) * (nx - 0.62) + (ny - 0.42) * (ny - 0.42)) * 2.4
  );
}

interface Contours {
  minor: string;
  major: string;
}

/** Sample the field once and trace evenly-spaced iso-levels via marching-squares. */
function buildContours(): Contours {
  const dx = W / COLS;
  const dy = H / ROWS;
  const stride = COLS + 1;

  // Typed array → indexed access is `number` (no undefined) and cache-friendly.
  const grid = new Float64Array(stride * (ROWS + 1));
  let min = Infinity;
  let max = -Infinity;
  for (let j = 0; j <= ROWS; j++) {
    for (let i = 0; i <= COLS; i++) {
      const v = field(i * dx, j * dy);
      grid[j * stride + i] = v;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  const at = (j: number, i: number): number => grid[j * stride + i];

  const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
  const cross = (v0: number, v1: number, level: number): number => {
    const d = v1 - v0;
    return d === 0 ? 0.5 : (level - v0) / d;
  };

  const isoPath = (level: number): string => {
    let d = '';
    for (let j = 0; j < ROWS; j++) {
      for (let i = 0; i < COLS; i++) {
        const tl = at(j, i);
        const tr = at(j, i + 1);
        const br = at(j + 1, i + 1);
        const bl = at(j + 1, i);
        const idx =
          (tl > level ? 8 : 0) |
          (tr > level ? 4 : 0) |
          (br > level ? 2 : 0) |
          (bl > level ? 1 : 0);
        if (idx === 0 || idx === 15) continue;

        const x0 = i * dx;
        const y0 = j * dy;
        const x1 = x0 + dx;
        const y1 = y0 + dy;
        const top: [number, number] = [lerp(x0, x1, cross(tl, tr, level)), y0];
        const right: [number, number] = [x1, lerp(y0, y1, cross(tr, br, level))];
        const bottom: [number, number] = [lerp(x0, x1, cross(bl, br, level)), y1];
        const left: [number, number] = [x0, lerp(y0, y1, cross(tl, bl, level))];

        const seg = (a: [number, number], b: [number, number]): void => {
          d += `M${a[0].toFixed(1)} ${a[1].toFixed(1)}L${b[0].toFixed(1)} ${b[1].toFixed(1)}`;
        };
        switch (idx) {
          case 1:
          case 14:
            seg(left, bottom);
            break;
          case 2:
          case 13:
            seg(bottom, right);
            break;
          case 3:
          case 12:
            seg(left, right);
            break;
          case 4:
          case 11:
            seg(top, right);
            break;
          case 5:
            seg(left, top);
            seg(bottom, right);
            break;
          case 6:
          case 9:
            seg(top, bottom);
            break;
          case 7:
          case 8:
            seg(left, top);
            break;
          case 10:
            seg(top, right);
            seg(left, bottom);
            break;
        }
      }
    }
    return d;
  };

  let minor = '';
  let major = '';
  const span = max - min;
  for (let k = 1; k < LEVELS; k++) {
    const level = min + (span * k) / LEVELS;
    const dPath = isoPath(level);
    if (!dPath) continue;
    if (k % 4 === 0) major += dPath;
    else minor += dPath;
  }
  return { minor, major };
}

// Radial mask: quietest dead-centre, fades to nothing at the very edges so glass
// panels always sit on the calmest ground.
const MASK =
  'radial-gradient(ellipse 85% 80% at 55% 42%, rgba(0,0,0,0.35) 0%, rgba(0,0,0,0.85) 55%, #000 100%)';

export function ContourBackdrop() {
  const { minor, major } = useMemo(() => buildContours(), []);

  const svgBase: CSSProperties = {
    position: 'absolute',
    inset: 0,
    width: '100%',
    height: '100%',
    display: 'block',
    WebkitMaskImage: MASK,
    maskImage: MASK,
  };

  return (
    <div
      aria-hidden="true"
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 0,
        pointerEvents: 'none',
        overflow: 'hidden',
        // Base scene gradient + one faint warm glow top-right. The only thing
        // painted if SVG is unavailable, so the page never falls to flat slate.
        background:
          'radial-gradient(ellipse 70% 60% at 82% 8%, var(--scene-glow) 0%, transparent 60%), ' +
          'linear-gradient(160deg, var(--bench-bg-from, #0a0f1c) 0%, var(--bench-bg-to, #0f172a) 100%)',
      }}
    >
      {/* minor iso-lines */}
      <svg
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="xMidYMid slice"
        fill="none"
        style={{ ...svgBase, opacity: 'var(--contour-opacity)' as CSSProperties['opacity'] }}
      >
        <path d={minor} fill="none" stroke="var(--contour-line)" strokeWidth={0.9} vectorEffect="non-scaling-stroke" />
      </svg>
      {/* major iso-lines (every 4th level) */}
      <svg
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="xMidYMid slice"
        fill="none"
        style={{ ...svgBase, opacity: 'var(--contour-major-opacity)' as CSSProperties['opacity'] }}
      >
        <path d={major} fill="none" stroke="var(--contour-major)" strokeWidth={1.4} vectorEffect="non-scaling-stroke" />
      </svg>
    </div>
  );
}
