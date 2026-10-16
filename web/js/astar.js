// Faithful JS port of pipeline/building/astar.py (see pipeline/building/README.md,
// "Pathfinding: the exact algorithm"). Same neighbour order, heap ordering
// (f, h, insertion counter), BFS snap and door-graph Dijkstra, so the web app
// and the pipeline agree on every route.

import { Grid, polygonContains } from './navgrid.js';

const SQRT2 = Math.SQRT2;
// E, W, S, N, SE, SW, NE, NW (i = x column, j = z row)
const NEIGHBOURS = [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, SQRT2], [-1, 1, SQRT2], [1, -1, SQRT2], [-1, -1, SQRT2]];

export function octile(i0, j0, i1, j1) {
  const dx = Math.abs(i0 - i1), dy = Math.abs(j0 - j1);
  return (dx + dy) + (SQRT2 - 2) * Math.min(dx, dy);
}

export function passable(grid, i, j, allowUnknown = false) {
  if (!grid.inside(i, j)) return false;
  const v = grid.data[j * grid.width + i];
  return v === 0 || (allowUnknown && v === 2);
}

// binary heap of [f, h, counter, key] compared lexicographically
class Heap {
  constructor() { this.a = []; }
  get size() { return this.a.length; }
  static lt(x, y) { return x[0] !== y[0] ? x[0] < y[0] : x[1] !== y[1] ? x[1] < y[1] : x[2] < y[2]; }
  push(e) {
    const a = this.a; a.push(e); let n = a.length - 1;
    while (n > 0) { const p = (n - 1) >> 1; if (!Heap.lt(a[n], a[p])) break; [a[n], a[p]] = [a[p], a[n]]; n = p; }
  }
  pop() {
    const a = this.a, top = a[0], last = a.pop();
    if (a.length) {
      a[0] = last; let n = 0;
      for (;;) {
        const l = 2 * n + 1, r = l + 1; let m = n;
        if (l < a.length && Heap.lt(a[l], a[m])) m = l;
        if (r < a.length && Heap.lt(a[r], a[m])) m = r;
        if (m === n) break;
        [a[n], a[m]] = [a[m], a[n]]; n = m;
      }
    }
    return top;
  }
}

/** 8-connected A*, no corner cutting. start/goal = [i,j]. -> {cells, cost} | null */
export function astar(grid, start, goal, allowUnknown = false) {
  if (!passable(grid, start[0], start[1], allowUnknown) || !passable(grid, goal[0], goal[1], allowUnknown)) return null;
  const W = grid.width;
  const key = (i, j) => j * W + i;
  const sk = key(...start), gk = key(...goal);
  const g = new Map([[sk, 0]]);
  const came = new Map();
  const closed = new Set();
  let counter = 0;
  const h0 = octile(start[0], start[1], goal[0], goal[1]);
  const heap = new Heap();
  heap.push([h0, h0, counter, sk]);
  while (heap.size) {
    const cur = heap.pop()[3];
    if (closed.has(cur)) continue;
    if (cur === gk) {
      const path = [cur];
      let c = cur;
      while (came.has(c)) { c = came.get(c); path.push(c); }
      path.reverse();
      return { cells: path.map(k => [k % W, Math.floor(k / W)]), cost: g.get(gk) };
    }
    closed.add(cur);
    const ci = cur % W, cj = Math.floor(cur / W);
    for (const [di, dj, step] of NEIGHBOURS) {
      const ni = ci + di, nj = cj + dj;
      if (!passable(grid, ni, nj, allowUnknown)) continue;
      if (di && dj && !(passable(grid, ci + di, cj, allowUnknown) && passable(grid, ci, cj + dj, allowUnknown))) continue;
      const nk = key(ni, nj);
      if (closed.has(nk)) continue;
      const ng = g.get(cur) + step;
      if (ng < (g.has(nk) ? g.get(nk) : Infinity) - 1e-12) {
        g.set(nk, ng);
        came.set(nk, cur);
        const h = octile(ni, nj, goal[0], goal[1]);
        counter++;
        heap.push([ng + h, h, counter, nk]);
      }
    }
  }
  return null;
}

/** BFS (4-conn, through any cell, clamped into the grid), ties in order E, W, S, N */
export function nearestPassable(grid, i, j, maxRadiusCells, allowUnknown = false) {
  i = Math.min(Math.max(i, 0), grid.width - 1);
  j = Math.min(Math.max(j, 0), grid.height - 1);
  if (passable(grid, i, j, allowUnknown)) return [i, j];
  const W = grid.width;
  const seen = new Set([j * W + i]);
  const q = [[i, j, 0]];
  for (let h = 0; h < q.length; h++) {
    const [ci, cj, d] = q[h];
    if (d >= maxRadiusCells) continue;
    for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const ni = ci + di, nj = cj + dj, k = nj * W + ni;
      if (seen.has(k) || !grid.inside(ni, nj)) continue;
      if (passable(grid, ni, nj, allowUnknown)) return [ni, nj];
      seen.add(k);
      q.push([ni, nj, d + 1]);
    }
  }
  return null;
}

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** World wrapper. -> {polyline: [[x,z],...], length} | null (unreachable) */
export function pathWorld(grid, startXZ, goalXZ, snap = 0.6, allowUnknown = false) {
  const r = Math.max(1, Math.round(snap / grid.cs));
  const s = nearestPassable(grid, ...grid.cellOf(...startXZ), r, allowUnknown);
  const t = nearestPassable(grid, ...grid.cellOf(...goalXZ), r, allowUnknown);
  if (!s || !t) return null;
  const res = astar(grid, s, t, allowUnknown);
  if (!res) return null;
  const pts = [[+startXZ[0], +startXZ[1]], ...res.cells.map(([i, j]) => grid.center(i, j)), [+goalXZ[0], +goalXZ[1]]];
  let L = 0;
  for (let k = 1; k < pts.length; k++) L += dist(pts[k - 1], pts[k]);
  return { polyline: pts, length: L, cells: res.cells };
}

export class RouteError extends Error {}

/** Graph view of building.json: nodes = doors + temporary S/T. */
export class BuildingRouter {
  // navgrids: {spaceId: navgrid json}
  constructor(building, navgrids = {}, allowUnknown = false) {
    this.data = building;
    this.allowUnknown = allowUnknown;
    this.spaces = new Map(building.spaces.map(s => [s.id, s]));
    this.doors = new Map((building.doors || []).map(d => [d.id, d]));
    this.grids = new Map();
    for (const s of building.spaces) {
      const ng = navgrids[s.id];
      if (s.sceneId && ng) this.grids.set(s.id, ng instanceof Grid ? ng : Grid.fromNavgrid(ng));
    }
    this.spaceDoors = new Map(building.spaces.map(s => [s.id, []]));
    for (const d of building.doors || []) for (const sid of d.between || []) this.spaceDoors.get(sid)?.push(d.id);
  }

  spaceAt(xz, floorId) {
    for (const s of this.data.spaces) {
      if (floorId && s.floor && s.floor !== floorId) continue;
      if (polygonContains(s.polygon, xz[0], xz[1])) return s.id;
    }
    return null;
  }

  static doorXZ(d) { const p = d.position; return p.length === 3 ? [+p[0], +p[2]] : [+p[0], +p[1]]; }

  leg(sid, a, b) {
    const g = this.grids.get(sid);
    if (!g) return { polyline: [[...a], [...b]], length: dist(a, b) };
    return pathWorld(g, a, b, 1.0, this.allowUnknown);
  }

  /** -> {spaces: [space, door, space, ...], polyline, length} | null; throws RouteError outside every space */
  route(startXZ, goalXZ, floorId) {
    const sSp = this.spaceAt(startXZ, floorId), tSp = this.spaceAt(goalXZ, floorId);
    if (!sSp || !tSp) throw new RouteError(`point outside every space: start in ${sSp}, goal in ${tSp}`);
    if (sSp === tSp) {
      const r = this.leg(sSp, startXZ, goalXZ);
      return r ? { spaces: [sSp], polyline: r.polyline, length: r.length } : null;
    }
    const pos = new Map([['S', [...startXZ]], ['T', [...goalXZ]]]);
    for (const [id, d] of this.doors) pos.set(id, BuildingRouter.doorXZ(d));
    const members = new Map([...this.spaceDoors].map(([k, v]) => [k, [...v]]));
    members.get(sSp).push('S');
    members.get(tSp).push('T');
    const adj = new Map();
    const addEdge = (a, e) => { if (!adj.has(a)) adj.set(a, []); adj.get(a).push(e); };
    for (const [sid, nodes] of members) {
      for (let x = 0; x < nodes.length; x++) {
        for (let y = x + 1; y < nodes.length; y++) {
          const a = nodes[x], b = nodes[y];
          const r = this.leg(sid, pos.get(a), pos.get(b));
          if (!r) continue;
          addEdge(a, [r.length, b, sid, r.polyline]);
          addEdge(b, [r.length, a, sid, [...r.polyline].reverse()]);
        }
      }
    }
    // Dijkstra; ties on distance broken by node id like python's tuple heap
    const D = new Map([['S', 0]]);
    const prev = new Map();
    const done = new Set();
    const heap = [[0, 'S']];
    const cmp = (p, q) => p[0] - q[0] || (p[1] < q[1] ? -1 : p[1] > q[1] ? 1 : 0);
    while (heap.length) {
      heap.sort(cmp);
      const [d, u] = heap.shift();
      if (done.has(u)) continue;
      done.add(u);
      if (u === 'T') break;
      const edges = [...(adj.get(u) || [])].sort((e, f) => e[0] - f[0] || (e[1] < f[1] ? -1 : e[1] > f[1] ? 1 : 0));
      for (const [L, v, sid, pl] of edges) {
        const nd = d + L;
        if (nd < (D.has(v) ? D.get(v) : Infinity) - 1e-9) {
          D.set(v, nd);
          prev.set(v, [u, sid, pl]);
          heap.push([nd, v]);
        }
      }
    }
    if (!D.has('T')) return null;
    const seq = [];
    let poly = [];
    let node = 'T';
    while (node !== 'S') {
      const [u, sid, pl] = prev.get(node);
      seq.push([sid, node]);
      poly = pl.slice(1).concat(poly);
      node = u;
    }
    seq.reverse();
    const names = [];
    for (const [sid, n] of seq) { names.push(sid); if (n !== 'T') names.push(n); }
    return { spaces: names, polyline: [[...startXZ], ...poly], length: D.get('T') };
  }
}
