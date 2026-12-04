/**
 * geo.ts — pure geometry helpers for the Orbital backdrop planet.
 *
 * Self-contained under scene/ — the proven great-circle / lat-long math lives
 * here directly so the scene carries no cross-tree dependency.
 * No three.js imports — plain [x,y,z] tuples the scene converts to Vector3 as
 * needed. Deterministic given its inputs (the only randomness lives in the arc
 * scheduler inside the scene, not here).
 */

export type Vec3 = readonly [number, number, number];

const DEG2RAD = Math.PI / 180;

/**
 * Convert geographic lat/long (degrees) to a point on a sphere of `radius`.
 * Y-up mapping so the poles sit on the Y axis and the globe spins about Y.
 */
export function latLongToVec3(latDeg: number, lonDeg: number, radius: number): Vec3 {
  const phi = (90 - latDeg) * DEG2RAD;
  const theta = (lonDeg + 180) * DEG2RAD;
  const sinPhi = Math.sin(phi);
  return [
    -radius * sinPhi * Math.cos(theta),
    radius * Math.cos(phi),
    radius * sinPhi * Math.sin(theta),
  ];
}

function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function length(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

function normalize(a: Vec3): Vec3 {
  const len = length(a) || 1;
  return [a[0] / len, a[1] / len, a[2] / len];
}

/**
 * Spherical linear interpolation between two points on a sphere of the same
 * radius. Returns a point on the great circle joining them at parameter t.
 */
function slerp(a: Vec3, b: Vec3, t: number, radius: number): Vec3 {
  const na = normalize(a);
  const nb = normalize(b);
  let dot = na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2];
  dot = Math.max(-1, Math.min(1, dot));
  const omega = Math.acos(dot);
  if (omega < 1e-4) return scale(na, radius);
  const sinOmega = Math.sin(omega);
  const wa = Math.sin((1 - t) * omega) / sinOmega;
  const wb = Math.sin(t * omega) / sinOmega;
  return scale(normalize(add(scale(na, wa), scale(nb, wb))), radius);
}

/**
 * Great-circle arc between two surface points that bows OUTWARD from the
 * sphere — a "data flow" rising over the horizon and settling back. `lift` is
 * the peak fraction of the radius the mid-point rises above the surface.
 */
export function greatCircleArc(
  start: Vec3,
  end: Vec3,
  radius: number,
  segments: number,
  lift: number,
): Vec3[] {
  const pts: Vec3[] = [];
  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    const base = slerp(start, end, t, radius);
    const hump = Math.sin(t * Math.PI) * lift;
    pts.push(scale(normalize(base), radius * (1 + hump)));
  }
  return pts;
}

/** Angular distance (radians) between two surface points — used to scale lift. */
export function arcAngle(a: Vec3, b: Vec3): number {
  const na = normalize(a);
  const nb = normalize(b);
  let dot = na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2];
  dot = Math.max(-1, Math.min(1, dot));
  return Math.acos(dot);
}

/**
 * Decorative "hub" coordinates — origin/target nodes for the flow arcs. Roughly
 * the world's major centres so the backdrop reads as a flows globe without
 * claiming to be real data.
 */
export const HUBS: ReadonlyArray<{ name: string; lat: number; lon: number }> = [
  { name: 'NYC', lat: 40.71, lon: -74.0 },
  { name: 'LDN', lat: 51.51, lon: -0.13 },
  { name: 'FRA', lat: 50.11, lon: 8.68 },
  { name: 'TYO', lat: 35.68, lon: 139.69 },
  { name: 'HKG', lat: 22.32, lon: 114.17 },
  { name: 'SGP', lat: 1.35, lon: 103.82 },
  { name: 'SYD', lat: -33.87, lon: 151.21 },
  { name: 'SAO', lat: -23.55, lon: -46.63 },
  { name: 'CHI', lat: 41.88, lon: -87.63 },
  { name: 'ZRH', lat: 47.37, lon: 8.54 },
  { name: 'DXB', lat: 25.2, lon: 55.27 },
  { name: 'MUM', lat: 19.08, lon: 72.88 },
  { name: 'SFO', lat: 37.77, lon: -122.42 },
  { name: 'TOR', lat: 43.65, lon: -79.38 },
];
