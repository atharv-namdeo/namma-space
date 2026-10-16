// Pure-logic tests (no browser): navgrid decode, composite grid, A*, search.
import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const WEB = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', 'web');
const N = await import(pathToFileURL(path.join(WEB, 'js', 'navgrid.js')).href);
const S = await import(pathToFileURL(path.join(WEB, 'js', 'search.js')).href);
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
  const r = N.astar(g, [0.5, 0.5], [4.5, 0.5], { smooth: false });
  expect(r).not.toBeNull();
  for (const [i, j] of r.cells) expect(g.at(i, j)).not.toBe(1);
  for (let k = 1; k < r.cells.length; k++) {
    const [a, b] = r.cells[k - 1], [c, d] = r.cells[k];
    if (a !== c && b !== d) { expect(g.at(c, b)).not.toBe(1); expect(g.at(a, d)).not.toBe(1); }
  }
  expect(r.cells.some(([i, j]) => i === 2 && j === 4)).toBe(true);
});

test('composite grid routes room C -> hallway -> room A to every fixture object', () => {
  const comp = N.buildComposite(building, 'G', { cliproom: navgrid });
  const roomC = building.spaces.find(s => s.id === 'room-c');
  const from = N.polygonCentroid(roomC.polygon);
  for (const o of labels.objects) {
    const r = N.astar(comp.grid, from, [o.center[0], o.center[2]]);
    expect(r, o.label).not.toBeNull();
    const seq = N.spacesAlong(comp, r.cells).map(s => s.id);
    expect(seq[0]).toBe('room-c');
    expect(seq).toContain('hall');
    expect(seq[seq.length - 1]).toBe('room-a');
    expect(r.length).toBeGreaterThan(3);
  }
});

test('fuzzy search finds fixture objects, including typos', () => {
  const idx = S.buildIndex(labels.objects.map(o => ({ ...o, description: o.interact.description, room: 'Room A' })));
  expect(S.search(idx, 'laptop')[0].item.label).toBe('laptop');
  expect(S.search(idx, 'chiar')[0].item.label).toBe('plastic chair');
  expect(S.search(idx, 'basin')[0].item.label).toBe('wash basin');
  expect(S.search(idx, 'zzzz').length).toBe(0);
});
