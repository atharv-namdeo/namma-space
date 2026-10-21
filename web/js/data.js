// Loads the building + per-scene files described in docs/ARCHITECTURE.md.
// Real data lives in web/scenes/**; if web/scenes/building.json is missing we
// fall back to web/fixtures/** and the UI shows a "demo data" badge.

import { buildComposite, polygonCentroid } from './navgrid.js';

const ROOT = new URL('./', document.baseURI);

async function fetchJSON(url, optional = false) {
  const r = await fetch(url, { cache: 'no-cache' });
  if (!r.ok) {
    if (optional) return null;
    throw new Error(`${r.status} ${url}`);
  }
  return r.json();
}

// building.json "scenes" paths: the contract example ("scenes/cliproom/scene.json"
// inside scenes/building.json) is relative to the site root; also accept paths
// relative to building.json itself.
async function resolveScene(path, buildingUrl) {
  const candidates = [new URL(path, ROOT), new URL(path, buildingUrl)];
  for (const u of candidates) {
    try {
      const head = await fetch(u, { method: 'HEAD', cache: 'no-cache' });
      if (head.ok) return u;
    } catch { /* try next */ }
  }
  return candidates[0];
}

export async function loadAll(onStatus = () => {}) {
  let demo = false;
  let buildingUrl = new URL('scenes/building.json', ROOT);
  const params = new URLSearchParams(location.search);
  let building = params.get('demo') === '1' ? null : await fetchJSON(buildingUrl, true).catch(() => null);
  if (!building) {
    demo = true;
    buildingUrl = new URL('fixtures/building.json', ROOT);
    building = await fetchJSON(buildingUrl);
  }
  onStatus('Building: ' + (building.name || 'unnamed'));
  building.floors = building.floors?.length ? building.floors : [{ id: 'G', name: 'Ground', elevation: 0 }];
  building.doors ||= [];
  building.scenes ||= {};

  const sceneIds = new Set(Object.keys(building.scenes));
  for (const s of building.spaces) if (s.sceneId) sceneIds.add(s.sceneId);

  const scenes = {};
  await Promise.all([...sceneIds].map(async id => {
    const rel = building.scenes[id] || `scenes/${id}/scene.json`;
    try {
      const url = await resolveScene(rel, buildingUrl);
      const json = await fetchJSON(url);
      const dir = new URL('./', url);
      const [labels, navgrid] = await Promise.all([
        fetchJSON(new URL('labels.json', dir), true).catch(() => null),
        fetchJSON(new URL('navgrid.json', dir), true).catch(() => null),
      ]);
      let splatFile = json.splat || 'scene.ply';
      const cleanCandidate = new URL(splatFile.replace(/scene\.ply$/, 'scene_clean.ply'), url);
      try {
        const h = await fetch(cleanCandidate, { method: 'HEAD', cache: 'no-cache' });
        if (h.ok) splatFile = splatFile.replace(/scene\.ply$/, 'scene_clean.ply');
      } catch { /* use default splat */ }
      scenes[id] = {
        id, url, dir, json, labels, navgrid,
        splatUrl: new URL(splatFile, url).href,
        splatRawUrl: new URL(json.splat || 'scene.ply', url).href,
        space: building.spaces.find(s => s.sceneId === id) || null,
      };
    } catch (e) {
      console.warn('scene', id, 'unavailable:', e.message);
    }
  }));

  // floor composites for routing + collision
  const navgrids = {};
  for (const s of Object.values(scenes)) if (s.navgrid) navgrids[s.id] = s.navgrid;
  const composites = {};
  for (const f of building.floors) {
    const c = buildComposite(building, f.id, navgrids);
    if (c) composites[f.id] = c;
  }

  // flat POI list for search across every scene
  const pois = [];
  for (const sc of Object.values(scenes)) {
    for (const o of sc.labels?.objects || []) {
      pois.push({
        kind: 'poi', key: sc.id + '/' + o.id, id: o.id, sceneId: sc.id, obj: o,
        label: o.label, category: o.category || '', description: o.interact?.description || '',
        room: sc.space?.name || sc.json.name || sc.id,
        thumb: o.thumbnail ? new URL(o.thumbnail, new URL('./', sc.url)).href : null,
        type: o.interact?.type || 'info',
      });
    }
  }
  const spaceItems = building.spaces.map(s => ({
    kind: 'space', key: 'space/' + s.id, id: s.id, space: s, label: s.name, category: s.kind || 'room',
    description: s.sceneId && scenes[s.sceneId] ? 'scanned space' : 'planned, not scanned yet', room: s.name,
  }));

  return { demo, building, buildingUrl, scenes, composites, pois, spaceItems, floorOf };

  function floorOf(spaceOrScene) {
    const sp = typeof spaceOrScene === 'string' ? building.spaces.find(s => s.sceneId === spaceOrScene || s.id === spaceOrScene) : spaceOrScene;
    return sp?.floor ?? building.floors[0].id;
  }
}

export function spaceCenter(space) { return polygonCentroid(space.polygon); }

// row-major 4x4 -> column-major for THREE.Matrix4.fromArray / set()
export function matrixFromRowMajor(THREE, a) {
  const m = new THREE.Matrix4();
  if (Array.isArray(a) && a.length === 16) m.set(...a);
  return m;
}
