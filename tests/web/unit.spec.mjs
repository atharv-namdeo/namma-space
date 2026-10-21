// Pure-logic tests (no browser): navgrid decode, composite grid, A*, search, and video-to-3DGS pipeline.
import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const WEB = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', 'web');
const N = await import(pathToFileURL(path.join(WEB, 'js', 'navgrid.js')).href);
const A = await import(pathToFileURL(path.join(WEB, 'js', 'astar.js')).href);
const S = await import(pathToFileURL(path.join(WEB, 'js', 'search.js')).href);
const V = await import(pathToFileURL(path.join(WEB, 'js', 'videopipeline.js')).href);
const read = p => JSON.parse(fs.readFileSync(path.join(WEB, p), 'utf8'));

const building = read('fixtures/building.json');
const navgrid = read('fixtures/cliproom/navgrid.json');
const labels = read('fixtures/cliproom/labels.json');

test('RLE decodes to width*height cells', () => {
  const d = N.decodeRLE(navgrid);
  expect(d.length).toBe(navgrid.width * navgrid.height);
  expect(navgrid.data.reduce((s, [, n]) => s + n, 0)).toBe(navgrid.width * navgrid.height);
});

test('A* on a toy grid avoids walls and never cuts corners', () => {
  // 5x5, wall column at i=2 except j=4
  const W = 5, H = 5, data = new Uint8Array(W * H);
  for (let j = 0; j < 4; j++) data[j * W + 2] = 1;
  const g = new N.Grid(0, 0, 1, W, H, data);
  const r = A.astar(g, [0, 0], [4, 0]);
  expect(r).not.toBeNull();
  for (const [i, j] of r.cells) expect(g.at(i, j)).not.toBe(1);
  for (let k = 1; k < r.cells.length; k++) {
    const [a, b] = r.cells[k - 1], [c, d] = r.cells[k];
    if (a !== c && b !== d) { expect(g.at(c, b)).not.toBe(1); expect(g.at(a, d)).not.toBe(1); }
  }
  expect(r.cells.some(([i, j]) => i === 2 && j === 4)).toBe(true);
});

const golden = JSON.parse(fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), 'golden', 'routes.json'), 'utf8'));

test('JS router matches pipeline/building/astar.py on the real building (golden)', () => {
  const real = read('scenes/building.json');
  const ng = read('scenes/cliproom/navgrid.json');
  const router = new A.BuildingRouter(real, { 'room-a': ng });
  const grid = N.Grid.fromNavgrid(ng);
  for (const g of golden) {
    const r = g.kind === 'building' ? router.route(g.from, g.to) : A.pathWorld(grid, g.from, g.to);
    if (g.result === null) { expect(r, JSON.stringify(g.from) + '->' + JSON.stringify(g.to)).toBeNull(); continue; }
    expect(r).not.toBeNull();
    expect(r.length).toBeCloseTo(g.result.length, 6);
    expect(r.polyline.length).toBe(g.result.polyline.length);
    r.polyline.forEach((p, k) => { expect(p[0]).toBeCloseTo(g.result.polyline[k][0], 6); expect(p[1]).toBeCloseTo(g.result.polyline[k][1], 6); });
    if (g.result.spaces) expect(r.spaces).toEqual(g.result.spaces);
  }
});

test('fixture building routes room C -> hallway -> room A to the reachable fixture objects', () => {
  const router = new A.BuildingRouter(building, { 'room-a': navgrid });
  router.allowUnknown = true;
  const roomC = building.spaces.find(s => s.id === 'room-c');
  const from = N.polygonCentroid(roomC.polygon);
  let ok = 0;
  for (const o of labels.objects) {
    const r = router.route(from, [o.center[0], o.center[2]]);
    if (!r) continue;
    ok++;
    expect(r.spaces[0]).toBe('room-c');
    expect(r.spaces).toContain('hall');
    expect(r.spaces[r.spaces.length - 1]).toBe('room-a');
  }
  expect(ok).toBeGreaterThan(3);
});

test('fuzzy search finds fixture objects, including typos', () => {
  const idx = S.buildIndex(labels.objects.map(o => ({ ...o, description: o.interact.description, room: 'Room A' })));
  expect(S.search(idx, 'laptop')[0].item.label).toBe('laptop');
  expect(S.search(idx, 'chiar')[0].item.label).toBe('plastic chair');
  expect(S.search(idx, 'basin')[0].item.label).toBe('wash basin');
  expect(S.search(idx, 'zzzz').length).toBe(0);
});

test('videopipeline builds valid 3DGS binary PLY and walkable navgrid', () => {
  const count = 100;
  const pos = new Float32Array(count * 3);
  const rgb = new Float32Array(count * 3).fill(0.5);
  const opacity = new Float32Array(count).fill(2.0);
  const scale = new Float32Array(count * 3).fill(-3.0);
  const rot = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    pos[i * 3] = (i % 10) * 0.3 - 1.5;
    pos[i * 3 + 1] = 0.0;
    pos[i * 3 + 2] = Math.floor(i / 10) * 0.3 - 1.5;
    rot[i * 4] = 1.0;
  }
  const buf = V.buildGaussianPlyBuffer({ count, pos, rgb, opacity, scale, rot });
  const text = new TextDecoder().decode(new Uint8Array(buf, 0, 120));
  expect(text).toContain('ply\nformat binary_little_endian 1.0');
  expect(text).toContain('element vertex 100');

  const { navgrid: ng, grid } = V.buildNavgridFromPoints(pos, count, 'test_vid');
  expect(ng.walkableCells).toBeGreaterThan(10);
  expect(N.canStand(grid, 0, 0, 0.2)).toBe(true);
});
