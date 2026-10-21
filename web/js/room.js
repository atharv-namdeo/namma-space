// A scanned space: the Gaussian splat (DropInViewer placed by scene.json.toWorld)
// plus everything layered on it in world coordinates: POI markers (stage 3),
// toggle / grab twins (stage 5) and refined-region boxes (stage 2).

import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import * as GS from '@mkkellogg/gaussian-splats-3d';
import { esc, h, store } from './util.js';
import { iconKey, iconSVG, iconCanvas, iconColor } from './icons.js';
import { setVisibleDeep } from './overview.js';
import { matrixFromRowMajor } from './data.js';

export const QUALITY = {
  low: { pixelRatio: 0.75, sh: 0, alpha: 20, sortPrecision: 14, maxSplat: 512 },
  medium: { pixelRatio: 1.0, sh: 1, alpha: 8, sortPrecision: 16, maxSplat: 1024 },
  high: { pixelRatio: 1.5, sh: 2, alpha: 3, sortPrecision: 18, maxSplat: 2048 },
};

function formatOf(url) {
  const u = url.toLowerCase().split('?')[0];
  if (u.endsWith('.ksplat')) return GS.SceneFormat.KSplat;
  if (u.endsWith('.splat')) return GS.SceneFormat.Splat;
  if (u.endsWith('.spz') && GS.SceneFormat.Spz !== undefined) return GS.SceneFormat.Spz;
  return GS.SceneFormat.Ply;
}

export class RoomView {
  constructor(app, rec) {
    this.app = app;
    this.rec = rec;                       // {id, json, labels, navgrid, splatUrl, space, ...}
    this.id = rec.id;
    this.group = new THREE.Group();       // world-frame overlays
    this.group.name = 'room:' + rec.id;
    this.splatRoot = new THREE.Group();   // carries toWorld
    this.splatRoot.matrixAutoUpdate = false;
    this.splatRoot.matrix.copy(matrixFromRowMajor(THREE, rec.json.toWorld));
    this.splatRoot.matrixWorldNeedsUpdate = true;
    this.group.add(this.splatRoot);
    this.viewer = null;
    this.loaded = false;
    this.loading = null;
    this.progress = 0;
    this.pois = [];                       // {poi, sprite, chip, proxy, box}
    this.pickables = [];
    this.regionBoxes = new Map();
    this.floorY = rec.json.floorY ?? rec.navgrid?.floorY ?? 0;
    this.buildPOIs();
  }

  get name() { return this.rec.space?.name || this.rec.json.name || this.rec.id; }

  bounds() {
    const b = this.rec.json.bounds;
    if (b?.min && b?.max) return new THREE.Box3(new THREE.Vector3(...b.min), new THREE.Vector3(...b.max));
    return this.measuredBounds || new THREE.Box3(new THREE.Vector3(-3, 0, -3), new THREE.Vector3(3, 3, 3));
  }

  load(onProgress = () => {}) {
    if (this.loading) return this.loading;
    const q = QUALITY[this.app.quality] || QUALITY.medium;
    this.viewer = new GS.DropInViewer({
      gpuAcceleratedSort: false,
      sharedMemoryForWorkers: false,          // GitHub Pages has no COOP/COEP headers
      integerBasedSort: true,
      sphericalHarmonicsDegree: q.sh,
      splatSortDistanceMapPrecision: q.sortPrecision,
      maxScreenSpaceSplatSize: q.maxSplat,
      dynamicScene: false,
      sceneRevealMode: GS.SceneRevealMode.Instant,
      logLevel: GS.LogLevel.None,
    });
    this.splatRoot.add(this.viewer);
    const url = this.rec.splatUrl;
    this.loading = this.viewer.addSplatScene(url, {
      format: this.rec.format ?? formatOf(this.rec.fileName || url),
      progressiveLoad: false,
      showLoadingUI: false,
      splatAlphaRemovalThreshold: q.alpha,
      onProgress: (pct, label, status) => { this.progress = pct; onProgress(pct, status); },
    }).then(() => {
      this.loaded = true;
      this.measure();
      return this;
    });
    return this.loading;
  }

  // robust bounds from a sample of splat centres, in world frame
  measure() {
    const mesh = this.viewer?.splatMesh;
    if (!mesh?.getSplatCount) return;
    const n = mesh.getSplatCount();
    if (!n) return;
    this.splatCount = n;
    const v = new THREE.Vector3();
    const xs = [], ys = [], zs = [];
    const step = Math.max(1, Math.floor(n / 4000));
    this.splatRoot.updateMatrixWorld(true);
    for (let i = 0; i < n; i += step) {
      mesh.getSplatCenter(i, v, true);
      v.applyMatrix4(this.splatRoot.matrixWorld);
      xs.push(v.x); ys.push(v.y); zs.push(v.z);
    }
    const pct = (a, p) => { a.sort((x, y) => x - y); return a[Math.floor((a.length - 1) * p)]; };
    this.measuredBounds = new THREE.Box3(
      new THREE.Vector3(pct(xs, 0.03), pct(ys, 0.03), pct(zs, 0.03)),
      new THREE.Vector3(pct(xs, 0.97), pct(ys, 0.97), pct(zs, 0.97)));
  }

  setVisible(v) {
    setVisibleDeep(this.group, v);
    this.refreshSelection();
  }

  async dispose() {
    this.group.traverse(o => { if (o.isCSS2DObject) o.element.remove(); });
    this.group.parent?.remove(this.group);
    if (this.viewer) { try { await this.viewer.dispose(); } catch { /* already gone */ } }
  }

  /* ---------------- POIs ---------------- */

  buildPOIs() {
    const app = this.app;
    const roomPois = app.data.pois.filter(p => p.sceneId === this.id);
    // Spatial deduplication: group duplicate nearby detections of the same category/label
    const sorted = roomPois.slice().sort((a, b) => (b.obj.score ?? 0.5) - (a.obj.score ?? 0.5));
    const keptCenters = [];
    const isDup = new Set();
    for (const p of sorted) {
      const c = bboxCenter(p.obj);
      let dup = false;
      for (const k of keptCenters) {
        if (k.label === p.label) {
          const dist = Math.hypot(k.c[0] - c[0], k.c[1] - c[1], k.c[2] - c[2]);
          if (dist < 0.85) { dup = true; break; }
        }
      }
      if (!dup) keptCenters.push({ label: p.label, c });
      else isDup.add(p.key);
    }

    for (const p of roomPois) {
      const o = p.obj;
      const key = iconKey(p.category, p.label);
      const top = new THREE.Vector3(o.center[0], (o.bbox?.max?.[1] ?? o.center[1]) + 0.28, o.center[2]);
      const tex = new THREE.CanvasTexture(iconCanvas(key, this.toggleState(p) ? 'on' : ''));
      tex.colorSpace = THREE.SRGBColorSpace;
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
      sprite.scale.setScalar(0.24);
      sprite.position.copy(top);
      sprite.visible = false;
      sprite.renderOrder = 10;
      sprite.userData.poi = p;
      this.group.add(sprite);
      this.pickables.push(sprite);

      const chip = h(`<div class="poichip t-${esc(p.type)}" data-poi="${esc(p.key)}" style="--c:${iconColor(key)};display:none">
        ${iconSVG(key, 13)}<span class="nm">${esc(p.label)}</span><span class="state"></span>
        ${p.thumb ? `<span class="thumb"><img alt="" loading="lazy" src="${esc(p.thumb)}"><em>${esc(p.description)}</em></span>` : ''}
      </div>`);
      chip.addEventListener('click', e => { e.stopPropagation(); app.selectPOI(p, { fly: false }); });
      const label = new CSS2DObject(chip);
      label.visible = false;
      label.position.copy(top).add(new THREE.Vector3(0, 0.2, 0));
      this.group.add(label);

      // bbox outline used for selection + toggle feedback
      const size = bboxSize(o);
      const ctr = new THREE.Vector3(...bboxCenter(o));
      const boxGeo = new THREE.BoxGeometry(size.x, size.y, size.z);
      const box = new THREE.LineSegments(new THREE.EdgesGeometry(boxGeo), new THREE.LineBasicMaterial({ color: 0x49c9ff, transparent: true, opacity: 0.9, depthTest: false }));
      box.position.copy(ctr);
      box.visible = false;
      box.renderOrder = 9;
      this.group.add(box);

      const rec = { poi: p, sprite, chip, label, box, proxy: null, glow: null, home: ctr.clone(), isDuplicate: isDup.has(p.key) };

      if (p.type === 'toggle') {
        const glow = new THREE.Mesh(boxGeo.clone(), new THREE.MeshBasicMaterial({ color: 0xffe27a, transparent: true, opacity: 0.22, depthWrite: false }));
        glow.position.copy(ctr);
        glow.userData.poi = p;
        this.group.add(glow);
        this.pickables.push(glow);
        rec.glow = glow;
      }
      if (p.type === 'grab') {
        const proxy = new THREE.Group();
        const fill = new THREE.Mesh(boxGeo.clone(), new THREE.MeshBasicMaterial({ color: 0xe58ad8, transparent: true, opacity: 0.25, depthWrite: false }));
        const edges = new THREE.LineSegments(new THREE.EdgesGeometry(boxGeo), new THREE.LineBasicMaterial({ color: 0xffb3f1 }));
        fill.userData.poi = p; fill.userData.grab = true;
        proxy.add(fill, edges);
        proxy.userData.poi = p;
        const saved = store.get(`grab.${this.id}.${p.id}`);
        proxy.position.copy(saved ? new THREE.Vector3(...saved) : ctr);
        this.group.add(proxy);
        this.pickables.push(fill);
        rec.proxy = proxy;
      }
      this.pois.push(rec);
      this.applyToggleVisual(rec);
    }
  }

  recOf(poi) { return this.pois.find(r => r.poi.key === poi.key); }

  toggleState(p) { return !!store.get(`toggle.${p.sceneId}.${p.id}`, false); }

  setToggle(p, on) {
    store.set(`toggle.${p.sceneId}.${p.id}`, !!on);
    const r = this.recOf(p);
    if (r) this.applyToggleVisual(r);
  }

  applyToggleVisual(r) {
    const p = r.poi;
    if (p.type !== 'toggle') { r.chip.querySelector('.state').textContent = p.type === 'grab' ? 'grab' : ''; return; }
    const on = this.toggleState(p);
    const words = toggleWords(p);
    r.chip.classList.toggle('on', on);
    r.chip.querySelector('.state').textContent = on ? words[0] : words[1];
    const key = iconKey(p.category, p.label);
    r.sprite.material.map.image = iconCanvas(key, on ? 'on' : '');
    r.sprite.material.map.needsUpdate = true;
    if (r.glow) {
      r.glow.material.color.setHex(on ? (key === 'door' ? 0x53d7a0 : 0xffe27a) : 0x8a97ab);
      r.glow.material.opacity = on ? 0.32 : 0.08;
    }
  }

  saveGrab(p) {
    const r = this.recOf(p);
    if (!r?.proxy) return;
    const w = new THREE.Vector3();
    r.proxy.getWorldPosition(w);
    store.set(`grab.${this.id}.${p.id}`, [w.x, w.y, w.z].map(v => +v.toFixed(3)));
  }

  resetGrab(p) {
    const r = this.recOf(p);
    if (!r?.proxy) return;
    store.del(`grab.${this.id}.${p.id}`);
    this.group.attach(r.proxy);
    r.proxy.position.copy(r.home);
    r.proxy.quaternion.identity();
  }

  refreshSelection() {
    const sel = this.app.selected;
    for (const r of this.pois) {
      const on = !!sel && sel.key === r.poi.key;
      r.box.visible = on && this.group.visible;
      r.chip.classList.toggle('sel', on);
    }
  }

  setMarkersVisible(v) {
    const density = store.get('labelDensity', 'off');
    const actual = v && density !== 'off';
    for (const r of this.pois) {
      r.sprite.visible = actual;
      r.label.visible = actual;
      if (r.chip) r.chip.style.display = actual ? 'flex' : 'none';
    }
  }

  /* ---------------- refined regions ---------------- */

  toggleRegion(ref, on) {
    let m = this.regionBoxes.get(ref.id);
    if (!m && on) {
      const min = new THREE.Vector3(...ref.region.min), max = new THREE.Vector3(...ref.region.max);
      const size = max.clone().sub(min), c = min.clone().add(max).multiplyScalar(0.5);
      const g = new THREE.BoxGeometry(size.x, size.y, size.z);
      m = new THREE.Group();
      const fill = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0xffb454, transparent: true, opacity: 0.12, depthWrite: false }));
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(g), new THREE.LineBasicMaterial({ color: 0xffb454, depthTest: false, transparent: true }));
      edges.renderOrder = 8;
      m.add(fill, edges);
      m.position.copy(c);
      this.group.add(m);
      this.regionBoxes.set(ref.id, m);
    }
    if (m) m.visible = on;
    return m;
  }

  update(t) {
    const camPos = this.app.camera.position;
    const density = store.get('labelDensity', 'off'); // 'off' (clean default) | 'aim' | 'all'
    const selKey = this.app.selected?.key;
    const hoveredKey = this.hoveredPoi?.key;

    for (const r of this.pois) {
      if (r.box.visible) r.box.material.opacity = 0.55 + 0.45 * Math.sin(t * 5);

      const isSelected = selKey === r.poi.key;
      const isHovered = hoveredKey === r.poi.key;

      if (density === 'off') {
        // Pure game view: completely hidden unless directly selected from search or clicked!
        const vis = isSelected;
        r.label.visible = vis;
        r.sprite.visible = vis;
        if (r.chip) {
          r.chip.style.display = vis ? 'flex' : 'none';
          r.chip.style.opacity = vis ? '1.0' : '0';
        }
        continue;
      }

      if (density === 'aim') {
        // Modern game HUD: only show what you're pointing at or right next to (<1.0m)
        const d = camPos.distanceTo(r.sprite.position);
        const vis = isSelected || isHovered || (d < 1.0);
        r.label.visible = vis;
        r.sprite.visible = vis;
        if (r.chip) {
          r.chip.style.display = vis ? 'flex' : 'none';
          r.chip.style.opacity = (isSelected || isHovered) ? '1.0' : '0.55';
        }
        continue;
      }

      // 'all' mode: deduplicate nearby duplicates so they don't stack
      if (r.isDuplicate && !isSelected) {
        r.label.visible = false;
        r.sprite.visible = false;
        if (r.chip) r.chip.style.display = 'none';
        continue;
      }

      const d = camPos.distanceTo(r.sprite.position);
      const maxD = 2.8;
      const visible = isSelected || (d < maxD);
      r.label.visible = visible;
      r.sprite.visible = visible;
      if (r.chip) {
        r.chip.style.display = visible ? 'flex' : 'none';
        if (visible) {
          const alpha = isSelected ? 1.0 : Math.max(0.2, Math.min(1.0, 1.2 - d / maxD));
          r.chip.style.opacity = alpha.toFixed(2);
        }
      }
    }
  }
}

export function toggleWords(p) {
  const k = iconKey(p.category, p.label);
  if (k === 'door' || k === 'window') return ['open', 'closed'];
  if (k === 'electrical') return ['live', 'off'];
  return ['on', 'off'];
}

export function bboxSize(o) {
  const mn = o.bbox?.min, mx = o.bbox?.max;
  const s = mn && mx ? new THREE.Vector3(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]) : new THREE.Vector3(0.4, 0.4, 0.4);
  s.x = Math.max(s.x, 0.15); s.y = Math.max(s.y, 0.15); s.z = Math.max(s.z, 0.15);
  return s;
}

export function bboxCenter(o) {
  const mn = o.bbox?.min, mx = o.bbox?.max;
  return mn && mx ? [(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2] : o.center;
}
