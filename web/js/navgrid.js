// Occupancy grids, the building-wide composite grid, A* and collision.
// Pure JS (no three.js) so it can be unit tested in node.
//
// Cell values follow docs/ARCHITECTURE.md: 0 free, 1 blocked, 2 unknown.
// Layout: row-major over z then x, idx = j * width + i,
// cell (i,j) covers x in [x0+i*cs, x0+(i+1)*cs), z in [z0+j*cs, z0+(j+1)*cs).

export const FREE = 0, BLOCKED = 1, UNKNOWN = 2;

export function decodeRLE(ng) {
  const n = ng.width * ng.height;
  const out = new Uint8Array(n);
  if (ng.encoding && ng.encoding !== 'rle') {
    // tolerate a plain flat array
    for (let k = 0; k < n; k++) out[k] = ng.data[k] | 0;
    return out;
  }
  let k = 0;
  for (const [v, run] of ng.data) {
    out.fill(v, k, Math.min(n, k + run));
    k += run;
  }
  if (k !== n) console.warn(`navgrid ${ng.sceneId}: RLE covers ${k} cells, expected ${n}`);
  return out;
}

export class Grid {
  constructor(x0, z0, cs, width, height, data) {
    this.x0 = x0; this.z0 = z0; this.cs = cs;
    this.width = width; this.height = height;
    this.data = data || new Uint8Array(width * height).fill(BLOCKED);
  }
  static fromNavgrid(ng) {
    return new Grid(ng.origin[0], ng.origin[1], ng.cellSize, ng.width, ng.height, decodeRLE(ng));
  }
  inside(i, j) { return i >= 0 && j >= 0 && i < this.width && j < this.height; }
  cellOf(x, z) { return [Math.floor((x - this.x0) / this.cs), Math.floor((z - this.z0) / this.cs)]; }
  center(i, j) { return [this.x0 + (i + 0.5) * this.cs, this.z0 + (j + 0.5) * this.cs]; }
  at(i, j) { return this.inside(i, j) ? this.data[j * this.width + i] : BLOCKED; }
  valueAt(x, z) { const [i, j] = this.cellOf(x, z); return this.at(i, j); }
  passable(i, j) { return this.inside(i, j) && this.data[j * this.width + i] !== BLOCKED; }
}

/* ---------------- geometry helpers ---------------- */

export function polygonContains(poly, x, z) {
  let inside = false;
  for (let a = 0, b = poly.length - 1; a < poly.length; b = a++) {
    const [xa, za] = poly[a], [xb, zb] = poly[b];
    if ((za > z) !== (zb > z) && x < ((xb - xa) * (z - za)) / (zb - za) + xa) inside = !inside;
  }
  return inside;
}

export function distToSegment(px, pz, ax, az, bx, bz) {
  const dx = bx - ax, dz = bz - az;
  const L = dx * dx + dz * dz;
  let t = L > 0 ? ((px - ax) * dx + (pz - az) * dz) / L : 0;
  t = Math.max(0, Math.min(1, t));
  const qx = ax + t * dx - px, qz = az + t * dz - pz;
  return Math.sqrt(qx * qx + qz * qz);
}

export function distToPolygonEdge(poly, x, z) {
  let d = Infinity;
  for (let a = 0, b = poly.length - 1; a < poly.length; b = a++) {
    d = Math.min(d, distToSegment(x, z, poly[b][0], poly[b][1], poly[a][0], poly[a][1]));
  }
  return d;
}

export function polygonBounds(poly) {
  let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
  for (const [x, z] of poly) { x0 = Math.min(x0, x); z0 = Math.min(z0, z); x1 = Math.max(x1, x); z1 = Math.max(z1, z); }
  return { x0, z0, x1, z1 };
}

export function polygonCentroid(poly) {
  let a = 0, cx = 0, cz = 0;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const f = poly[j][0] * poly[i][1] - poly[i][0] * poly[j][1];
    a += f; cx += (poly[j][0] + poly[i][0]) * f; cz += (poly[j][1] + poly[i][1]) * f;
  }
  if (Math.abs(a) < 1e-9) {
    const b = polygonBounds(poly);
    return [(b.x0 + b.x1) / 2, (b.z0 + b.z1) / 2];
  }
  return [cx / (3 * a), cz / (3 * a)];
}

/* ---------------- composite building grid ----------------
 * One grid per floor covering every space polygon. Space interiors are free,
 * polygon edges are walls, doors cut 1.1 m openings, and scanned spaces take
 * their cells from the scene's navgrid. Unknown (2) stays walkable at a cost:
 * monocular scans have holes in the floor. */
export const WALL_HALF = 0.12;   // wall half-thickness (m)
export const DOOR_HALF = 0.55;   // door half-width (m); the contract has no door width

export function buildComposite(building, floorId, navgrids = {}, opts = {}) {
  const spaces = building.spaces.filter(s => (s.floor ?? floorId) === floorId);
  const doors = (building.doors || []).filter(d => d.between && d.between.some(id => spaces.find(s => s.id === id)));
  if (!spaces.length) return null;
  let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
  for (const s of spaces) {
    const b = polygonBounds(s.polygon);
    x0 = Math.min(x0, b.x0); z0 = Math.min(z0, b.z0); x1 = Math.max(x1, b.x1); z1 = Math.max(z1, b.z1);
  }
  const pad = 0.5;
  x0 -= pad; z0 -= pad; x1 += pad; z1 += pad;
  let cs = opts.cellSize || 0.1;
  for (const s of spaces) { const ng = s.sceneId && navgrids[s.sceneId]; if (ng) cs = Math.max(cs, Math.min(ng.cellSize, 0.25)); }
  while (((x1 - x0) / cs) * ((z1 - z0) / cs) > 1.2e6) cs *= 1.5;  // keep A* snappy on big buildings
  const W = Math.ceil((x1 - x0) / cs), H = Math.ceil((z1 - z0) / cs);
  const grid = new Grid(x0, z0, cs, W, H, new Uint8Array(W * H).fill(BLOCKED));
  const spaceOf = new Int16Array(W * H).fill(-1);
  const sceneGrids = spaces.map(s => (s.sceneId && navgrids[s.sceneId]) ? Grid.fromNavgrid(navgrids[s.sceneId]) : null);

  spaces.forEach((s, si) => {
    const b = polygonBounds(s.polygon);
    const [i0, j0] = grid.cellOf(b.x0, b.z0), [i1, j1] = grid.cellOf(b.x1, b.z1);
    const sg = sceneGrids[si];
    for (let j = Math.max(0, j0); j <= Math.min(H - 1, j1); j++) {
      for (let i = Math.max(0, i0); i <= Math.min(W - 1, i1); i++) {
        const [x, z] = grid.center(i, j);
        if (!polygonContains(s.polygon, x, z)) continue;
        const k = j * W + i;
        spaceOf[k] = si;
        if (distToPolygonEdge(s.polygon, x, z) < WALL_HALF + cs * 0.5) { grid.data[k] = BLOCKED; continue; }
        if (sg) {
          const v = sg.valueAt(x, z);
          // outside the scan's grid we know nothing: unknown, not blocked
          const [si2, sj2] = sg.cellOf(x, z);
          grid.data[k] = sg.inside(si2, sj2) ? v : UNKNOWN;
        } else {
          grid.data[k] = FREE;
        }
      }
    }
  });

  // door openings
  for (const d of doors) {
    const [dx, , dz] = d.position;
    const r = DOOR_HALF;
    const [i0, j0] = grid.cellOf(dx - r - WALL_HALF, dz - r - WALL_HALF);
    const [i1, j1] = grid.cellOf(dx + r + WALL_HALF, dz + r + WALL_HALF);
    const ids = new Set(d.between.map(id => spaces.findIndex(s => s.id === id)));
    for (let j = Math.max(0, j0); j <= Math.min(H - 1, j1); j++) {
      for (let i = Math.max(0, i0); i <= Math.min(W - 1, i1); i++) {
        const [x, z] = grid.center(i, j);
        if (Math.hypot(x - dx, z - dz) > r) continue;
        const k = j * W + i;
        if (spaceOf[k] === -1 || ids.has(spaceOf[k])) {
          grid.data[k] = FREE;
          if (spaceOf[k] === -1) spaceOf[k] = [...ids][0];
        }
      }
    }
  }
  return { grid, spaceOf, spaces, floorId };
}

/* ---------------- A* (8-connected, no corner cutting) ---------------- */

class Heap {
  constructor() { this.k = []; this.f = []; }
  get size() { return this.k.length; }
  push(key, f) {
    const K = this.k, F = this.f; let n = K.length; K.push(key); F.push(f);
    while (n > 0) { const p = (n - 1) >> 1; if (F[p] <= F[n]) break;
      [K[p], K[n]] = [K[n], K[p]]; [F[p], F[n]] = [F[n], F[p]]; n = p; }
  }
  pop() {
    const K = this.k, F = this.f; const top = K[0]; const lk = K.pop(), lf = F.pop();
    if (K.length) { K[0] = lk; F[0] = lf; let n = 0; const L = K.length;
      for (;;) { const a = 2 * n + 1, b = a + 1; let m = n;
        if (a < L && F[a] < F[m]) m = a; if (b < L && F[b] < F[m]) m = b; if (m === n) break;
        [K[m], K[n]] = [K[n], K[m]]; [F[m], F[n]] = [F[n], F[m]]; n = m; } }
    return top;
  }
}

export function nearestPassable(grid, x, z, maxR = 3, accept = v => v !== BLOCKED) {
  const [ci, cj] = grid.cellOf(x, z);
  const R = Math.ceil(maxR / grid.cs);
  let best = null, bd = Infinity;
  for (let r = 0; r <= R; r++) {
    for (let dj = -r; dj <= r; dj++) {
      for (let di = -r; di <= r; di++) {
        if (Math.max(Math.abs(di), Math.abs(dj)) !== r) continue;
        const i = ci + di, j = cj + dj;
        if (!grid.inside(i, j) || !accept(grid.data[j * grid.width + i])) continue;
        const d = di * di + dj * dj;
        if (d < bd) { bd = d; best = [i, j]; }
      }
    }
    if (best && r * r > bd) break;   // ring radius already beyond best
  }
  return best;
}

export function astar(grid, from, to, opts = {}) {
  const unknownCost = opts.unknownCost ?? 2.0;
  const s = nearestPassable(grid, from[0], from[1], opts.snap ?? 3);
  const g = nearestPassable(grid, to[0], to[1], opts.snap ?? 3);
  if (!s || !g) return null;
  const W = grid.width, H = grid.height, D = grid.data;
  const start = s[1] * W + s[0], goal = g[1] * W + g[0];
  const gs = new Float32Array(W * H).fill(Infinity);
  const parent = new Int32Array(W * H).fill(-1);
  const closed = new Uint8Array(W * H);
  const heap = new Heap();
  const gi = g[0], gj = g[1];
  const h = (i, j) => { const dx = Math.abs(i - gi), dy = Math.abs(j - gj); return (dx + dy) + (Math.SQRT2 - 2) * Math.min(dx, dy); };
  gs[start] = 0; heap.push(start, h(s[0], s[1]));
  const N = [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, Math.SQRT2], [1, -1, Math.SQRT2], [-1, 1, Math.SQRT2], [-1, -1, Math.SQRT2]];
  let expanded = 0;
  while (heap.size) {
    const cur = heap.pop();
    if (closed[cur]) continue;
    closed[cur] = 1; expanded++;
    if (cur === goal) break;
    const ci = cur % W, cj = (cur - ci) / W;
    for (const [di, dj, step] of N) {
      const i = ci + di, j = cj + dj;
      if (i < 0 || j < 0 || i >= W || j >= H) continue;
      const k = j * W + i;
      if (closed[k] || D[k] === BLOCKED) continue;
      // no corner cutting: both orthogonal neighbours must be passable
      if (di && dj && (D[cj * W + i] === BLOCKED || D[j * W + ci] === BLOCKED)) continue;
      const c = step * (D[k] === UNKNOWN ? unknownCost : 1);
      const ng = gs[cur] + c;
      if (ng < gs[k]) { gs[k] = ng; parent[k] = cur; heap.push(k, ng + h(i, j)); }
    }
  }
  if (!closed[goal]) return null;
  const cells = [];
  for (let k = goal; k !== -1; k = parent[k]) cells.push([k % W, Math.floor(k / W)]);
  cells.reverse();
  const raw = cells.map(([i, j]) => grid.center(i, j));
  const points = opts.smooth === false ? raw : smoothPath(grid, raw);
  points[0] = [from[0], from[1]].every(Number.isFinite) && grid.valueAt(from[0], from[1]) !== BLOCKED ? [from[0], from[1]] : points[0];
  return { points, cells, length: pathLength(points), expanded, start: s, goal: g };
}

export function pathLength(pts) {
  let L = 0;
  for (let k = 1; k < pts.length; k++) L += Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]);
  return L;
}

// supercover-ish line test: sample every quarter cell and refuse blocked cells
export function lineClear(grid, a, b) {
  const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const n = Math.max(1, Math.ceil(L / (grid.cs * 0.25)));
  let pi = null, pj = null;
  for (let k = 0; k <= n; k++) {
    const t = k / n;
    const [i, j] = grid.cellOf(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
    if (i === pi && j === pj) continue;
    if (grid.at(i, j) === BLOCKED) return false;
    if (pi !== null && i !== pi && j !== pj) { // diagonal step: no corner cutting
      if (grid.at(i, pj) === BLOCKED || grid.at(pi, j) === BLOCKED) return false;
    }
    pi = i; pj = j;
  }
  return true;
}

export function smoothPath(grid, pts) {
  if (pts.length < 3) return pts.slice();
  const out = [pts[0]];
  let a = 0;
  while (a < pts.length - 1) {
    let b = pts.length - 1;
    while (b > a + 1 && !lineClear(grid, pts[a], pts[b])) b--;
    out.push(pts[b]);
    a = b;
  }
  return out;
}

/* ---------------- collision for walking ---------------- */

export function canStand(grid, x, z, r = 0.2) {
  if (grid.valueAt(x, z) === BLOCKED) return false;
  for (let a = 0; a < 8; a++) {
    const t = (a / 8) * Math.PI * 2;
    if (grid.valueAt(x + Math.cos(t) * r, z + Math.sin(t) * r) === BLOCKED) return false;
  }
  return true;
}

// Move from -> to, sliding along walls. If we're already stuck inside a blocked
// area (noisy scan), let the user walk out instead of freezing them.
export function moveWithCollision(grid, from, to, r = 0.2) {
  if (!grid) return to;
  if (!canStand(grid, from[0], from[1], r)) {
    const [i, j] = grid.cellOf(to[0], to[1]);
    return grid.inside(i, j) ? to : from;
  }
  if (canStand(grid, to[0], to[1], r)) return to;
  if (canStand(grid, to[0], from[1], r)) return [to[0], from[1]];
  if (canStand(grid, from[0], to[1], r)) return [from[0], to[1]];
  return from;
}

export function spacesAlong(comp, cells) {
  const seq = [];
  for (const [i, j] of cells) {
    const s = comp.spaceOf[j * comp.grid.width + i];
    if (s >= 0 && seq[seq.length - 1] !== s) seq.push(s);
  }
  return seq.map(s => comp.spaces[s]);
}
