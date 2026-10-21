// Namma Space web app: building overview -> rooms (Gaussian splats) -> POIs,
// routing and a WebXR digital twin. Static ES modules, no build step.

import * as THREE from 'three';
import { CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';
import { loadAll } from './data.js';
import { Overview, setVisibleDeep } from './overview.js';
import { RoomView, QUALITY, toggleWords, bboxCenter, bboxSize } from './room.js';
import { Navigator, EYE } from './controls.js';
import { RouteLine } from './route.js';
import { Minimap } from './minimap.js';
import { XRMode } from './xr.js';
import { astar, spacesAlong, polygonCentroid, polygonContains, canStand, nearestPassable, FREE, Grid } from './navgrid.js';
import { buildIndex, search } from './search.js';
import { $, $$, h, esc, store, toast, mb, fmtDist, fmtEta, isTouch, Emitter } from './util.js';
import { iconSVG, iconKey, iconColor } from './icons.js';
import * as LS from './localscan.js';
import { processVideoInBrowser, processVideoInCloud, VIDEO_ACCEPT } from './videopipeline.js';

const STAGES = {
  1: { t: 'Capture', d: 'Phone video in, splat out. Load your own scan or see how to capture a new room.' },
  2: { t: 'Navigate', d: 'Walk the scan at eye height with collision, or orbit it. Refined regions are listed here.' },
  3: { t: 'Objects', d: 'AI-labelled objects (open-vocabulary detection lifted to 3D). Search, fly to, route.' },
  4: { t: 'Building', d: 'Hallway and rooms from building.json. Click a scanned room to step inside.' },
  5: { t: 'VR twin', d: 'WebXR with teleport, snap turn and interactable objects. Same interactions work by click.' },
};

class App extends Emitter {
  constructor() {
    super();
    this.mode = 'boot';
    this.rooms = new Map();
    this.room = null;
    this.selected = null;
    this.route = null;
    this.carrying = null;
    this.stage = 4;
    this.quality = store.get('quality', isTouch() ? 'low' : 'medium');
    this.navMode = isTouch() ? 'walk' : 'walk';
    this.clock = new THREE.Clock();
    this.fps = 0;
  }

  /* ================= setup ================= */

  async init() {
    this.setupThree();
    this.setupUI();
    try {
      this.data = await loadAll(s => $('#bootMsg').textContent = s);
    } catch (e) {
      $('#bootMsg').textContent = 'Could not load building data: ' + e.message;
      console.error(e);
      return;
    }
    const d = this.data;
    $('#bname').textContent = d.building.name || '';
    $('#demoBadge').hidden = !d.demo;
    this.floorId = d.building.floors[0].id;
    this.index = buildIndex([...d.pois, ...d.spaceItems]);
    this.overview = new Overview(this);
    this.overview.build();
    this.scene.add(this.overview.group);
    this.minimap = new Minimap(this, $('#minimap'));
    this.xr = new XRMode(this);
    this.xr.checkSupport().then(() => { if (this.stage === 5) this.openStage(5); });
    const entry = this.entrance();
    this.you = { x: entry[0], z: entry[1] };
    this.enterOverview({ instant: true });
    $('#boot').classList.add('done');
    setTimeout(() => $('#boot').remove(), 600);
    const params = new URLSearchParams(location.search);
    if (!store.get('guide.seen') && params.get('guide') !== '0') this.showGuide(true);
    this.renderer.setAnimationLoop(() => this.frame());
    this.emit('ready');
    document.body.dataset.ready = '1';
  }

  setupThree() {
    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(devicePixelRatio || 1, QUALITY[this.quality].pixelRatio * (devicePixelRatio > 1 ? 1.33 : 1)));
    r.setSize(innerWidth, innerHeight);
    r.xr.enabled = true;
    r.outputColorSpace = THREE.SRGBColorSpace;
    $('#stage').appendChild(r.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x070a10);
    this.camera = new THREE.PerspectiveCamera(65, innerWidth / innerHeight, 0.05, 600);
    this.rig = new THREE.Group();
    this.rig.name = 'rig';
    this.rig.add(this.camera);
    this.scene.add(this.rig);
    this.scene.add(new THREE.HemisphereLight(0xcfe8ff, 0x1a2230, 1.4));
    const sun = new THREE.DirectionalLight(0xffffff, 1.2);
    sun.position.set(8, 20, 6);
    this.scene.add(sun);
    this.grid = new THREE.GridHelper(200, 200, 0x15202e, 0x0e1621);
    this.grid.position.y = -0.05;
    this.scene.add(this.grid);
    this.labels = new CSS2DRenderer({ element: $('#labelLayer') });
    this.labels.setSize(innerWidth, innerHeight);
    this.nav = new Navigator(this, this.camera, r.domElement);
    this.routeLine = new RouteLine();
    this.scene.add(this.routeLine.group);
    this.raycaster = new THREE.Raycaster();
    this.raycaster.camera = this.camera;
    addEventListener('resize', () => {
      this.camera.aspect = innerWidth / innerHeight;
      this.camera.updateProjectionMatrix();
      r.setSize(innerWidth, innerHeight);
      this.labels.setSize(innerWidth, innerHeight);
    });
  }

  /* ================= modes ================= */

  entrance() {
    const b = this.data.building;
    const hall = b.spaces.find(s => s.kind === 'hallway' && (s.floor ?? this.floorId) === this.floorId) || b.spaces[0];
    return polygonCentroid(hall.polygon);
  }

  comp() { return this.data.composites[this.floorId]; }

  floorElevation(id = this.floorId) { return this.data.building.floors.find(f => f.id === id)?.elevation || 0; }

  enterOverview(opts = {}) {
    if (this.xr?.presenting) this.xr.exit();
    if (this.mode === 'room' && this.room) {
      const p = this.camera.position;
      this.you = { x: p.x, z: p.z };
    }
    this.mode = 'overview';
    this.carrying = null;
    for (const r of this.rooms.values()) r.setVisible(false);
    this.overview.setVisible(true, this.floorId);
    this.overview.setYou(this.you.x, this.you.z, this.floorElevation());
    this.grid.visible = true;
    this.nav.setMode('orbit');
    const fr = this.overview.frame(this.floorId);
    this.nav.orbit.minDistance = 3;
    this.nav.orbit.maxDistance = fr.radius * 4;
    if (opts.instant) {
      this.camera.position.copy(fr.position);
      this.nav.orbit.target.copy(fr.target);
      this.camera.lookAt(fr.target);
    } else {
      this.nav.flyTo({ position: fr.position, target: fr.target, duration: 1.2 });
    }
    document.body.dataset.mode = 'overview';
    $('#backBtn').hidden = true;
    $('#minimap').hidden = true;
    $('#loadCard').hidden = true;
    this.hideInfo();
    this.openStage(this.stage === 2 || this.stage === 5 || this.stage === 1 ? 4 : this.stage);
    this.updateHint();
  }

  onSpaceClick(space) {
    if (space.sceneId && this.data.scenes[space.sceneId]) this.enterRoom(space.sceneId);
    else this.showPlanned(space);
  }

  showPlanned(space) {
    this.openStage(4, { planned: space });
  }

  async enterRoom(sceneId, opts = {}) {
    const rec = this.data.scenes[sceneId];
    if (!rec) { toast('That space has no scan yet.'); return; }
    const already = this.mode === 'room' && this.room?.id === sceneId;
    let room = this.rooms.get(sceneId);
    if (!room) {
      room = new RoomView(this, rec);
      this.rooms.set(sceneId, room);
      this.scene.add(room.group);
    }
    for (const r of this.rooms.values()) if (r !== room) r.setVisible(false);
    this.room = room;
    this.mode = 'room';
    this.custom = !!rec.custom;
    this.floorId = this.data.floorOf(sceneId) || this.floorId;
    this.nav.grid = this.custom ? (rec.grid || (rec.navgrid ? Grid.fromNavgrid(rec.navgrid) : null)) : this.comp()?.grid;
    this.nav.floorY = room.floorY;
    room.setVisible(true);
    room.setMarkersVisible(!this.custom || !!(rec.labels?.objects?.length));
    document.body.dataset.mode = 'room';
    $('#backBtn').hidden = false;
    $('#minimap').hidden = this.custom;
    this.minimap.floorId = this.floorId;
    this.openStage(this.stage === 4 ? 2 : this.stage);

    const loadP = room.loaded ? Promise.resolve(room) : this.loadRoomSplat(room);

    if (!already) {
      const sp = rec.json.spawn || {};
      const pos = sp.position || (() => { const c = room.bounds().getCenter(new THREE.Vector3()); return [c.x, 0, c.z]; })();
      const yaw = sp.yaw ?? 0;
      this.nav.setMode('orbit');
      this.nav.orbit.enabled = false;
      const eyeH = rec.json.metric ? EYE : (sp.position?.[1] || EYE);
      await this.nav.flyTo({ position: new THREE.Vector3(pos[0], room.floorY + eyeH, pos[2]), yaw, pitch: -0.05, duration: opts.instant ? 0.01 : 1.5 });
      if (this.room !== room) return;
      this.overview.setVisible(false, this.floorId);
      this.grid.visible = false;
      this.setNavMode(this.navMode);
    }
    if (opts.focus) {
      await loadP.catch(() => {});
      if (this.room === room) this.flyToPOI(opts.focus);
    }
  }

  loadRoomSplat(room) {
    const card = $('#loadCard');
    card.hidden = false;
    card.querySelector('.t').textContent = `Loading ${room.name}`;
    const bar = card.querySelector('i');
    const sub = card.querySelector('.s');
    bar.style.width = '0%';
    let total = 0;
    fetch(room.rec.splatUrl, { method: 'HEAD' }).then(r => { total = +r.headers.get('content-length') || 0; }).catch(() => {});
    this.loadingScene = room.id;
    const t0 = performance.now();
    return room.load((pct, status) => {
      if (this.room !== room) return;
      bar.style.width = Math.max(2, pct).toFixed(0) + '%';
      const p = Math.round(pct);
      sub.textContent = total ? `${p}% · ${mb(total * pct / 100)} / ${mb(total)}` : `${p}%`;
      if (pct >= 100) sub.textContent = 'Building splats…';
    }).then(r => {
      this.loadingScene = null;
      if (this.room === room) card.hidden = true;
      toast(`${room.name}: ${(room.splatCount || 0).toLocaleString()} gaussians in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
      if (this.custom) this.frameCustom();
      if (this.stage === 1 || this.stage === 2) this.openStage(this.stage);
      this.emit('roomloaded', room.id);
      return r;
    }).catch(err => {
      this.loadingScene = null;
      card.querySelector('.t').textContent = 'Could not load the splat';
      sub.textContent = String(err?.message || err);
      console.warn(err);
      throw err;
    });
  }

  setNavMode(m) {
    this.navMode = m;
    if (this.mode !== 'room') return;
    if (m === 'orbit') {
      const b = this.room.bounds();
      const c = b.getCenter(new THREE.Vector3());
      c.y = this.room.floorY + 1.0;
      this.nav.orbit.minDistance = 0.5;
      this.nav.orbit.maxDistance = 60;
      const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion);
      // orbit around a point in front of you so the switch doesn't jump
      const t = this.camera.position.clone().addScaledVector(fwd, 3);
      t.y = Math.max(this.room.floorY + 0.5, Math.min(t.y, this.room.floorY + 2));
      this.nav.orbit.target.copy(this.custom ? c : t);
    }
    this.nav.setMode(m);
    if (m === 'walk') {
      const p = this.camera.position;
      const e = new THREE.Euler().setFromQuaternion(this.camera.quaternion, 'YXZ');
      this.nav.placeWalker(p.x, p.z, e.y, Math.max(-1.2, Math.min(1.2, e.x)));
    }
    this.updateHint();
    if (this.stage === 2) this.openStage(2);
  }

  updateHint() {
    const el = $('#hint');
    if (this.mode === 'overview') el.innerHTML = isTouch() ? 'Drag to orbit · pinch to zoom · tap a room' : 'Drag to orbit · scroll to zoom · click a room or Upload Video';
    else if (this.navMode === 'walk') el.innerHTML = isTouch() ? 'MOVE stick to walk · LOOK stick or drag to look · tap a marker'
      : (this.nav.lock.isLocked ? '<kbd>W A S D</kbd> walk · <kbd>Shift</kbd> run · click a marker · <kbd>Esc</kbd> release mouse'
        : 'Use MOVE & LOOK joysticks · or drag view / <kbd>W A S D</kbd> · <kbd>Shift</kbd> run · <kbd>F</kbd> orbit');
    else el.innerHTML = 'Drag to orbit · right-drag to pan · <kbd>F</kbd> walk';
  }

  /* ================= POIs ================= */

  poiByKey(key) { return this.data.pois.find(p => p.key === key); }

  async selectPOI(poi, opts = {}) {
    if (poi.kind === 'space') { this.onSpaceClick(poi.space); return; }
    this.selected = poi;
    if (this.mode !== 'room' || this.room?.id !== poi.sceneId) {
      this.showInfo(poi);
      await this.enterRoom(poi.sceneId, { focus: opts.fly === false ? null : poi });
    } else if (opts.fly !== false) {
      this.flyToPOI(poi);
    }
    this.room?.refreshSelection();
    if (!opts.quiet) this.showInfo(poi);
    if (this.stage === 3) this.openStage(3);
  }

  // stand ~1.5 m from the object on a free cell, looking at it
  standPoint(poi) {
    const o = poi.obj;
    const c = bboxCenter(o);
    const grid = this.nav.grid;
    const cam = this.camera.position;
    let best = null, bd = Infinity;
    for (const r of [1.4, 1.9, 2.5, 1.0]) {
      for (let k = 0; k < 16; k++) {
        const a = (k / 16) * Math.PI * 2;
        const x = c[0] + Math.cos(a) * r, z = c[2] + Math.sin(a) * r;
        if (grid && !canStand(grid, x, z, 0.2)) continue;
        const d = Math.hypot(x - cam.x, z - cam.z);
        if (d < bd) { bd = d; best = [x, z]; }
      }
      if (best) break;
    }
    if (!best && grid) { const n = nearestPassable(grid, c[0], c[2], 4); if (n) best = grid.center(...n); }
    return best || [c[0] + 1.5, c[2] + 1.5];
  }

  async flyToPOI(poi) {
    const c = bboxCenter(poi.obj);
    const [x, z] = this.standPoint(poi);
    const eyeY = this.room.floorY + EYE;
    const yaw = Math.atan2(-(c[0] - x), -(c[2] - z));
    const pitch = Math.atan2(c[1] - eyeY, Math.hypot(c[0] - x, c[2] - z));
    if (this.navMode === 'orbit') {
      await this.nav.flyTo({ position: new THREE.Vector3(x, eyeY + 0.6, z), target: new THREE.Vector3(...c), duration: 1.0 });
    } else {
      await this.nav.flyTo({ position: new THREE.Vector3(x, eyeY, z), yaw, pitch: Math.max(-1.2, Math.min(1.2, pitch)), duration: 1.0 });
    }
  }

  activate(poi) {
    if (poi.type === 'toggle') this.toggle(poi);
    else if (poi.type === 'grab') this.toggleCarry(poi);
    this.showInfo(poi);
  }

  toggle(poi) {
    const room = this.rooms.get(poi.sceneId);
    if (!room) return;
    const on = !room.toggleState(poi);
    room.setToggle(poi, on);
    const w = toggleWords(poi);
    toast(`${poi.label}: ${on ? w[0] : w[1]} (saved in this browser)`);
    if (this.selected?.key === poi.key) this.showInfo(poi);
    if (this.stage === 5 || this.stage === 3) this.openStage(this.stage);
  }

  toggleCarry(poi) {
    if (this.mode !== 'room' || this.room.id !== poi.sceneId) return;
    if (this.carrying?.key === poi.key) { this.dropCarry(); return; }
    if (this.carrying) this.dropCarry();
    this.carrying = poi;
    toast(`Carrying the ${poi.label} proxy. Click again to put it down.`);
    this.showInfo(poi);
  }

  dropCarry() {
    const poi = this.carrying;
    if (!poi) return;
    const r = this.room.recOf(poi);
    const half = bboxSize(poi.obj).y / 2;
    r.proxy.position.y = this.room.floorY + half;
    this.room.saveGrab(poi);
    this.carrying = null;
    toast(`Put the ${poi.label} proxy down. Its new spot is saved.`);
    if (this.selected?.key === poi.key) this.showInfo(poi);
  }

  updateCarry() {
    if (!this.carrying || this.mode !== 'room') return;
    const r = this.room.recOf(this.carrying);
    if (!r?.proxy) return;
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion);
    const p = this.camera.position.clone().addScaledVector(fwd, 1.4);
    p.y = Math.max(p.y, this.room.floorY + bboxSize(this.carrying.obj).y / 2);
    r.proxy.position.lerp(p, 0.35);
  }

  /* ================= routing ================= */

  routeTo(target) {
    // target: poi | {space} | [x,z]
    let to, label, floor = this.floorId;
    if (Array.isArray(target)) { to = target; label = 'point'; }
    else if (target.kind === 'poi') { to = [target.obj.center[0], target.obj.center[2]]; label = target.label; floor = this.data.floorOf(target.sceneId); }
    else if (target.space) { to = polygonCentroid(target.space.polygon); label = target.space.name; floor = target.space.floor ?? floor; }
    if (floor !== this.floorId) { toast('Routing between floors needs stairs in building.json (not in the contract yet).', 'err'); return null; }
    const from = this.mode === 'room' ? [this.camera.position.x, this.camera.position.z] : [this.you.x, this.you.z];
    const comp = this.comp();
    if (!comp) return null;
    const t0 = performance.now();
    const r = astar(comp.grid, from, to);
    if (!r) { toast(`No walkable path to ${label}.`, 'err'); return null; }
    const via = spacesAlong(comp, r.cells).map(s => s.name);
    const y = (this.mode === 'room' ? this.room.floorY : this.floorElevation()) + 0.04;
    this.routeLine.set(r.points, y);
    this.route = { ...r, label, via, ms: performance.now() - t0, target };
    this.showRouteCard();
    this.emit('route', this.route);
    return this.route;
  }

  clearRoute() {
    this.route = null;
    this.routeLine.clear();
    $('#routeCard').hidden = true;
  }

  showRouteCard() {
    const r = this.route;
    const el = $('#routeCard');
    el.innerHTML = `<div class="rc-h">${iconSVG('pin', 14)}<b>Route to ${esc(r.label)}</b><button class="x" aria-label="Clear route">×</button></div>
      <div class="rc-m"><span><b>${fmtDist(r.length)}</b> walk</span><span>~<b>${fmtEta(r.length)}</b></span><span class="dim">${r.points.length - 1} legs · A* ${r.ms.toFixed(0)} ms</span></div>
      <div class="rc-v">${r.via.map(esc).join(' <i>→</i> ')}</div>`;
    el.hidden = false;
    el.querySelector('.x').onclick = () => this.clearRoute();
  }

  minimapClick(x, z) {
    if (this.mode !== 'room') return;
    const g = this.nav.grid;
    if (g && !canStand(g, x, z, 0.2)) {
      const n = nearestPassable(g, x, z, 1.5, v => v === FREE);
      if (!n) { toast('That spot is not walkable.'); return; }
      [x, z] = g.center(...n);
    }
    const yaw = this.camera.rotation.y;
    this.nav.flyTo({ position: new THREE.Vector3(x, this.room.floorY + EYE, z), yaw, pitch: 0, duration: 0.8 });
  }

  /* ================= custom scans & video pipeline (stage 1) ================= */

  async openCustom(buffer, name, roll = 0, extra = {}) {
    const old = this.rooms.get('custom');
    if (old) { this.rooms.delete('custom'); await old.dispose(); }
    this.customBuffer = buffer;
    this.customFileName = name.replace(/\.[^.]+$/, '') + '.ply';
    const url = URL.createObjectURL(new Blob([buffer]));
    const json = extra.sceneJson || {
      id: 'custom', name, toWorld: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], floorY: 0, refinements: [],
    };
    const navgrid = extra.navgrid || null;
    const grid = extra.grid || (navgrid ? Grid.fromNavgrid(navgrid) : null);
    const rec = {
      id: 'custom', custom: true, walkReady: !!extra.walkReady,
      fileName: this.customFileName, splatUrl: url,
      json, navgrid, grid, labels: extra.labels || null,
      space: { name: name + ' (your scan)' },
    };
    this.data.scenes.custom = rec;
    this.customRoll = roll;
    await this.enterRoom('custom', { instant: true });
    this.applyRoll(0);
  }

  applyRoll(delta) {
    const room = this.rooms.get('custom');
    if (!room) return;
    this.customRoll = (((this.customRoll || 0) + delta) % 4 + 4) % 4;
    room.splatRoot.matrix.makeRotationX(this.customRoll * Math.PI / 2);
    room.splatRoot.matrixWorldNeedsUpdate = true;
    if (delta) LS.idbGet('last').then(v => { if (v) { v.roll = this.customRoll; LS.idbSet('last', v); } });
    if (room.loaded) { room.measure(); this.frameCustom(); }
  }

  frameCustom() {
    const room = this.rooms.get('custom');
    if (!room?.measuredBounds) return;
    const b = room.measuredBounds;
    const c = b.getCenter(new THREE.Vector3()), s = b.getSize(new THREE.Vector3());
    if (room.rec.walkReady) {
      room.floorY = room.rec.json.floorY ?? 0;
      this.nav.floorY = room.floorY;
      this.navMode = 'walk';
      const sp = room.rec.json.spawn?.position || [0, 0, 0];
      this.nav.placeWalker(sp[0], sp[2], room.rec.json.spawn?.yaw || 0, 0);
      this.nav.setMode('walk');
      this.updateHint();
      return;
    }
    room.floorY = b.min.y;
    this.nav.floorY = b.min.y;
    this.navMode = 'orbit';
    this.nav.orbit.target.copy(c);
    this.camera.position.set(c.x, c.y + s.y * 0.1, c.z + Math.max(s.x, s.z) * 0.6);
    this.camera.lookAt(c);
    this.nav.setMode('orbit');
    this.updateHint();
  }

  async loadVideoFile(file) {
    const card = $('#loadCard');
    card.hidden = false;
    card.querySelector('.t').textContent = `Reconstructing 3D Room from ${file.name}`;
    const bar = card.querySelector('i');
    const sub = card.querySelector('.s');
    bar.style.width = '2%';
    sub.textContent = 'Starting video pipeline…';

    const onProg = (pct, msg) => {
      bar.style.width = Math.max(3, Math.min(100, pct)).toFixed(0) + '%';
      sub.textContent = `${Math.round(pct)}% · ${msg}`;
    };

    try {
      const mode = store.get('pipelineMode', 'browser');
      const cloudUrl = (store.get('cloudUrl', '') || '').trim();
      let res;
      if (mode === 'cloud' && cloudUrl) {
        try {
          res = await processVideoInCloud(file, cloudUrl, onProg);
        } catch (cloudErr) {
          console.warn('Cloud GPU backend failed, falling back to in-browser pipeline:', cloudErr);
          toast('Cloud URL unreachable — reconstructing directly in browser…');
          res = await processVideoInBrowser(file, onProg);
        }
      } else {
        res = await processVideoInBrowser(file, onProg);
      }

      const saved = await LS.idbSet('last', {
        name: file.name,
        buffer: res.buffer,
        roll: 0,
        walkReady: true,
        sceneJson: res.sceneJson,
        navgrid: res.navgrid,
        ts: Date.now(),
      });
      await this.openCustom(res.buffer, file.name, 0, {
        walkReady: true,
        sceneJson: res.sceneJson,
        navgrid: res.navgrid,
        grid: res.grid,
        labels: res.labels,
      });
      if (this.stage === 1) this.openStage(1);
      toast(saved
        ? `3D room ready! Use the MOVE & LOOK joysticks or WASD to walk.`
        : `3D room ready! Use the MOVE & LOOK joysticks to walk.`);
    } catch (e) {
      card.hidden = true;
      console.error(e);
      toast('Video reconstruction failed: ' + (e?.message || e), 'err');
    }
  }

  downloadCustomPly() {
    if (!this.customBuffer) { toast('No custom scan loaded yet.', 'err'); return; }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([this.customBuffer], { type: 'application/octet-stream' }));
    a.download = this.customFileName || 'scene.ply';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }

  async loadFile(file) {
    if (VIDEO_ACCEPT.test(file.name) || (file.type && file.type.startsWith('video/'))) {
      await this.loadVideoFile(file);
      return;
    }
    if (!LS.ACCEPT.test(file.name)) {
      toast('Upload a video (.mp4, .mov, .webm) or a 3D scan (.ply, .ksplat, .splat).', 'err');
      return;
    }
    const buffer = await LS.readFile(file).catch(e => { toast('Could not read file: ' + e, 'err'); return null; });
    if (!buffer) return;
    const saved = await LS.idbSet('last', { name: file.name, buffer, roll: 0, ts: Date.now() });
    await this.openCustom(buffer, file.name, 0);
    toast(saved ? 'Scan saved in this browser. It reopens from Stage 1.' : 'Loaded (could not cache it, private window?).');
  }

  /* ================= frame loop ================= */

  viewPosition() {
    return this.camera.getWorldPosition(new THREE.Vector3());
  }

  viewYaw() {
    const q = this.camera.getWorldQuaternion(new THREE.Quaternion());
    return new THREE.Euler().setFromQuaternion(q, 'YXZ').y;
  }

  frame() {
    const dt = Math.min(this.clock.getDelta(), 0.05);
    const t = this.clock.elapsedTime;
    if (!this.xr.presenting) this.nav.update(dt);
    this.xr.update();
    this.updateCarry();
    if (this.nav.lock.isLocked && this.mode === 'room' && this.room) {
      const hit = this.pickAt(innerWidth / 2, innerHeight / 2);
      this.room.hoveredPoi = hit?.object.userData.poi || null;
    }
    this.overview.update(t);
    this.room?.update(t);
    this.routeLine.update(t);
    this.renderer.render(this.scene, this.camera);
    if (!this.xr.presenting) this.labels.render(this.scene, this.camera);
    if (this.mode === 'room' && !this.custom) this.minimap.draw();
    this.fpsFrames = (this.fpsFrames || 0) + 1;
    this.fpsT = (this.fpsT || 0) + dt;
    if (this.fpsT >= 0.5) {
      this.fps = Math.round(this.fpsFrames / this.fpsT);
      this.fpsFrames = 0; this.fpsT = 0;
      const n = this.mode === 'room' && this.room?.splatCount;
      $('#perf').innerHTML = `<b class="${this.fps < 24 ? 'bad' : this.fps < 45 ? 'warn' : ''}">${this.fps}</b> fps${n ? ` · ${(n / 1000).toFixed(0)}k splats` : ''}`;
    }
  }

  /* ================= picking ================= */

  pickAt(clientX, clientY) {
    const ndc = new THREE.Vector2((clientX / innerWidth) * 2 - 1, -(clientY / innerHeight) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    this.raycaster.camera = this.camera;
    const objs = this.mode === 'overview' ? this.overview.pickables(this.floorId) : (this.room?.pickables || []);
    return this.raycaster.intersectObjects(objs, false).find(h => h.object.visible) || null;
  }

  onCanvasClick(x, y) {
    if (this.mode === 'overview') {
      const hit = this.pickAt(x, y);
      if (!hit) return;
      if (hit.object.userData.poi) this.selectPOI(hit.object.userData.poi);
      else if (hit.object.userData.space) this.onSpaceClick(hit.object.userData.space);
      return;
    }
    if (this.mode !== 'room') return;
    if (this.carrying) { this.dropCarry(); return; }
    const hit = this.pickAt(x, y);
    if (hit?.object.userData.poi) {
      const poi = hit.object.userData.poi;
      this.selectPOI(poi, { fly: false });
      if (hit.object.userData.grab || (poi.type === 'toggle' && hit.object.isMesh && !hit.object.isSprite)) this.activate(poi);
      return true;
    }
    return false;
  }

  /* ================= UI ================= */

  setupUI() {
    // rail
    $('#rail').addEventListener('click', e => {
      const b = e.target.closest('[data-stage]');
      if (!b) return;
      const n = +b.dataset.stage;
      if (n === this.stage && $('#panel').classList.contains('show')) { $('#panel').classList.remove('show'); b.classList.remove('on'); return; }
      this.openStage(n);
    });
    $('#panelClose').onclick = () => { $('#panel').classList.remove('show'); $$('#rail [data-stage]').forEach(b => b.classList.remove('on')); };
    $('#backBtn').onclick = () => this.enterOverview();
    $('#helpBtn').onclick = () => this.showGuide(true);
    const q = $('#quality');
    q.value = this.quality;
    q.onchange = () => this.setQuality(q.value);

    // labels toggle in topbar
    const labelBtn = $('#labelToggleBtn');
    const updateLabelBtn = () => {
      const d = store.get('labelDensity', 'off');
      document.body.classList.toggle('labels-off', d === 'off');
      if (labelBtn) {
        labelBtn.textContent = d === 'off' ? '🏷️ Labels: Off' : d === 'aim' ? '🏷️ Labels: Aim' : '🏷️ Labels: All';
        labelBtn.classList.toggle('on', d !== 'off');
      }
      if (this.room) this.room.setMarkersVisible(d !== 'off');
    };
    if (labelBtn) {
      updateLabelBtn();
      labelBtn.onclick = () => this.cycleLabelDensity(updateLabelBtn);
    }

    // search
    const input = $('#search'), res = $('#results');
    let items = [], active = -1;
    const render = () => {
      const r = search(this.index || [], input.value, 12);
      items = r.map(x => x.item);
      active = items.length ? 0 : -1;
      if (!input.value.trim()) { res.hidden = true; return; }
      res.innerHTML = items.length ? items.map((it, i) => {
        const key = it.kind === 'space' ? 'room' : iconKey(it.category, it.label);
        return `<button class="res ${i === active ? 'act' : ''}" data-i="${i}" type="button" style="--c:${iconColor(key)}">
          ${iconSVG(key, 15)}<span class="nm">${esc(it.label)}</span>
          <span class="meta">${it.kind === 'space' ? esc(it.description) : esc(it.category) + ' · ' + esc(it.room)}</span>
          ${it.kind === 'poi' ? `<span class="go" data-route="${i}" title="Route here">route</span>` : ''}</button>`;
      }).join('') : `<div class="empty">No match for “${esc(input.value)}”</div>`;
      res.hidden = false;
    };
    const choose = (i, route) => {
      const it = items[i]; if (!it) return;
      res.hidden = true; input.blur();
      if (route) { this.routeTo(it); if (it.kind === 'poi') { this.selected = it; this.showInfo(it); } }
      else this.selectPOI(it);
    };
    input.addEventListener('input', render);
    input.addEventListener('focus', () => { if (input.value) render(); });
    input.addEventListener('keydown', e => {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        active = Math.max(0, Math.min(items.length - 1, active + (e.key === 'ArrowDown' ? 1 : -1)));
        $$('.res', res).forEach((b, i) => b.classList.toggle('act', i === active));
      } else if (e.key === 'Enter') choose(active, e.shiftKey);
      else if (e.key === 'Escape') { res.hidden = true; input.blur(); }
    });
    res.addEventListener('click', e => {
      const r = e.target.closest('[data-route]');
      if (r) { choose(+r.dataset.route, true); return; }
      const b = e.target.closest('[data-i]'); if (b) choose(+b.dataset.i, false);
    });
    document.addEventListener('pointerdown', e => { if (!e.target.closest('#searchWrap')) res.hidden = true; });

    // canvas clicks (distinguish from drags)
    const dom = this.renderer.domElement;
    let down = null;
    dom.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY, performance.now()]; });
    dom.addEventListener('pointerup', e => {
      if (!down || this.nav.lock.isLocked) return;
      const moved = Math.hypot(e.clientX - down[0], e.clientY - down[1]);
      down = null;
      if (moved > 6) return;
      const handled = this.onCanvasClick(e.clientX, e.clientY);
      void handled;
    });
    dom.addEventListener('dblclick', () => {
      if (this.mode === 'room' && this.navMode === 'walk' && !this.carrying) {
        if (this.nav.lock.isLocked) this.nav.lock.unlock();
        else this.nav.lock.lock();
      }
    });
    // while pointer-locked, clicks interact with whatever is under the crosshair
    document.addEventListener('mousedown', e => {
      if (!this.nav.lock.isLocked || e.button !== 0) return;
      this.onCanvasClick(innerWidth / 2, innerHeight / 2);
    });
    this.nav.lock.addEventListener('lock', () => this.updateHint());
    this.nav.lock.addEventListener('unlock', () => this.updateHint());
    // hover in overview & room
    dom.addEventListener('pointermove', e => {
      if (e.buttons) return;
      if (this.mode === 'overview') {
        const hit = this.pickAt(e.clientX, e.clientY);
        this.overview.setHover(hit?.object.userData.space ? hit.object : null);
        dom.style.cursor = hit ? 'pointer' : '';
      } else if (this.mode === 'room' && this.room) {
        const hit = this.pickAt(e.clientX, e.clientY);
        this.room.hoveredPoi = hit?.object.userData.poi || null;
      }
    });

    // keys
    addEventListener('keydown', e => {
      if (e.target && /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
      if (e.code === 'Slash') { e.preventDefault(); $('#search').focus(); }
      else if (/^Digit[1-5]$/.test(e.code)) this.openStage(+e.code.slice(5));
      else if (e.code === 'KeyF' && this.mode === 'room') this.setNavMode(this.navMode === 'walk' ? 'orbit' : 'walk');
      else if (e.code === 'KeyB' && this.mode === 'room') this.enterOverview();
      else if (e.code === 'KeyG' && this.selected) this.routeTo(this.selected);
      else if (e.code === 'KeyR' && this.mode === 'room') this.respawn();
      else if (e.code === 'KeyL' && this.mode === 'room') this.cycleLabelDensity(updateLabelBtn);
      else if (e.code === 'KeyH') this.showGuide(true);
      else if (e.code === 'BracketLeft' && this.custom) this.applyRoll(-1);
      else if (e.code === 'BracketRight' && this.custom) this.applyRoll(1);
      else if (e.code === 'Escape') { this.hideInfo(); $('#guide').hidden = true; }
    });

    // drag & drop a scan or video anywhere
    addEventListener('dragover', e => { e.preventDefault(); document.body.classList.add('dropping'); });
    addEventListener('dragleave', e => { if (!e.relatedTarget) document.body.classList.remove('dropping'); });
    addEventListener('drop', e => {
      e.preventDefault(); document.body.classList.remove('dropping');
      const f = e.dataTransfer?.files?.[0]; if (f) this.loadFile(f);
    });
    $('#file').addEventListener('change', e => { const f = e.target.files[0]; if (f) this.loadFile(f); e.target.value = ''; });
    $('#videoFile')?.addEventListener('change', e => { const f = e.target.files[0]; if (f) this.loadVideoFile(f); e.target.value = ''; });
    $('#uploadVideoBtn')?.addEventListener('click', () => {
      this.openStage(1);
      $('#videoFile')?.click();
    });

    $('#guide').addEventListener('click', e => { if (e.target.closest('[data-close]') || e.target.id === 'guide') { $('#guide').hidden = true; store.set('guide.seen', true); } });
    this.nav.syncJoystickVisibility();
  }

  respawn() {
    const sp = this.room?.rec.json.spawn;
    if (!sp?.position) return;
    this.nav.flyTo({ position: new THREE.Vector3(sp.position[0], this.room.floorY + EYE, sp.position[2]), yaw: sp.yaw || 0, pitch: 0, duration: 0.8 });
  }

  setQuality(q) {
    this.quality = q;
    store.set('quality', q);
    const Q = QUALITY[q];
    this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, Q.pixelRatio * (devicePixelRatio > 1 ? 1.33 : 1)));
    this.renderer.setSize(innerWidth, innerHeight);
    // SH degree / alpha threshold / sort precision need a reload of the splat
    if (this.mode === 'room' && this.room && !this.room.rec.custom) {
      const room = this.room;
      room.dispose().then(() => {
        const fresh = new RoomView(this, room.rec);
        this.rooms.set(room.id, fresh);
        this.scene.add(fresh.group);
        this.room = fresh;
        fresh.setVisible(true);
        this.loadRoomSplat(fresh);
      });
      toast(`Quality: ${q}. Reloading the splat with SH degree ${Q.sh}.`);
    } else {
      for (const [id, r] of this.rooms) if (!r.rec.custom && r !== this.room) { r.dispose(); this.rooms.delete(id); }
      toast(`Quality: ${q}.`);
    }
  }

  cycleLabelDensity(cb) {
    const cur = store.get('labelDensity', 'off');
    const next = cur === 'off' ? 'aim' : cur === 'aim' ? 'all' : 'off';
    store.set('labelDensity', next);
    document.body.classList.toggle('labels-off', next === 'off');
    cb?.();
    const btn = $('#labelToggleBtn');
    if (btn) {
      btn.textContent = next === 'off' ? '🏷️ Labels: Off' : next === 'aim' ? '🏷️ Labels: Aim' : '🏷️ Labels: All';
      btn.classList.toggle('on', next !== 'off');
    }
    if (this.room) this.room.setMarkersVisible(next !== 'off');
    const txt = next === 'off' ? '3D Labels: Off (clean game view)' : next === 'aim' ? '3D Labels: Aim & Proximity' : '3D Labels: All';
    toast(txt);
    if (this.stage === 3) this.openStage(3);
  }

  showGuide(on) { $('#guide').hidden = !on; }

  hideInfo() { $('#infoCard').hidden = true; }

  showInfo(poi) {
    const el = $('#infoCard');
    const room = this.rooms.get(poi.sceneId);
    const key = iconKey(poi.category, poi.label);
    const on = room?.toggleState(poi);
    const w = toggleWords(poi);
    const carrying = this.carrying?.key === poi.key;
    const inRoom = this.mode === 'room' && this.room?.id === poi.sceneId;
    let action = '';
    if (poi.type === 'toggle') action = `<button class="primary" data-act="toggle">${on ? 'Set ' + w[1] : 'Set ' + w[0]}</button>`;
    if (poi.type === 'grab') action = inRoom ? `<button class="primary" data-act="grab">${carrying ? 'Put down' : 'Pick up proxy'}</button><button data-act="reset">Reset</button>` : '';
    el.innerHTML = `
      <div class="ic-h" style="--c:${iconColor(key)}">${iconSVG(key, 18)}<div><h3>${esc(poi.label)}</h3>
        <div class="sub">${esc(poi.category)} · ${esc(poi.room)} · <span class="tag t-${esc(poi.type)}">${esc(poi.type)}</span></div></div>
        <button class="x" data-act="close" aria-label="Close">×</button></div>
      ${poi.thumb ? `<img class="ic-img" alt="${esc(poi.label)} (frame crop)" src="${esc(poi.thumb)}">` : ''}
      <p>${esc(poi.description || 'No description.')}</p>
      ${poi.type === 'toggle' ? `<div class="kv"><span>State</span><b class="${on ? 'on' : ''}">${on ? w[0] : w[1]}</b></div>` : ''}
      ${poi.type === 'grab' ? `<p class="note">You move a proxy box that stands in for this object. The photoreal splat itself is baked and cannot move.</p>` : ''}
      <div class="kv"><span>Confidence</span><b>${poi.obj.score != null ? Math.round(poi.obj.score * 100) + '%' : 'n/a'}</b></div>
      <div class="row">${action}<button data-act="fly">${inRoom ? 'Fly to' : 'Go there'}</button><button data-act="route">Route here</button></div>`;
    el.hidden = false;
    el.onclick = e => {
      const a = e.target.closest('[data-act]')?.dataset.act;
      if (a === 'close') this.hideInfo();
      if (a === 'toggle') this.toggle(poi);
      if (a === 'grab') this.toggleCarry(poi);
      if (a === 'reset') { room?.resetGrab(poi); toast('Proxy back at its scanned position.'); }
      if (a === 'fly') { if (inRoom) this.flyToPOI(poi); else this.selectPOI(poi); }
      if (a === 'route') this.routeTo(poi);
    };
  }

  openStage(n, opts = {}) {
    this.stage = n;
    $$('#rail [data-stage]').forEach(b => b.classList.toggle('on', +b.dataset.stage === n));
    $('#pN').textContent = 'Stage ' + n;
    $('#pTitle').textContent = STAGES[n].t;
    $('#pDesc').textContent = STAGES[n].d;
    const body = $('#panelBody');
    body.innerHTML = '';
    body.dataset.stage = n;
    ({ 1: this.paneCapture, 2: this.paneNavigate, 3: this.paneObjects, 4: this.paneBuilding, 5: this.paneVR }[n]).call(this, body, opts);
    $('#panel').classList.add('show');
  }

  /* ---------- stage panels ---------- */

  paneCapture(body) {
    const pMode = store.get('pipelineMode', 'browser');
    const cUrl = store.get('cloudUrl', '');
    body.append(h(`<div class="sect">
      <p class="lead"><b>End-to-End Video → 3D Room</b>: Upload any room video (<code>.mp4</code>, <code>.mov</code>, <code>.webm</code>) to get an interactive 3D Gaussian Splat environment with joystick navigation — no local COLMAP or Brush install needed.</p>
      <label class="drop" for="videoFile"><strong>🎬 Upload Room Video (.mp4 / .mov / .webm)</strong><span>Click or drop a video anywhere — builds a walkable 3D room with joysticks</span></label>
    </div>`));

    const modeSect = h(`<div class="sect">
      <div class="slabel"><span>Reconstruction Engine</span><b>${pMode === 'cloud' ? 'Cloud GPU' : 'In-Browser'}</b></div>
      <div class="seg small" id="pipeModeSeg">
        <button data-pm="browser" class="${pMode !== 'cloud' ? 'on' : ''}">Instant Browser 3D</button>
        <button data-pm="cloud" class="${pMode === 'cloud' ? 'on' : ''}">Google Colab GPU</button>
      </div>
      <div id="cloudCfg" ${pMode === 'cloud' ? '' : 'hidden'}>
        <p class="lead">Run our 1-click Google Colab notebook on a free T4 GPU (no local install on Mac/Windows), paste the public URL below, and upload your video:</p>
        <input id="cloudUrlInp" class="cloud-inp" type="url" placeholder="https://xxxx.gradio.live or https://xxxx.trycloudflare.com" value="${esc(cUrl)}">
        <div class="row" style="margin-top:8px">
          <a class="cloud-badge" href="https://colab.research.google.com/github/atharv-namdeo/namma-space/blob/integration/colab/NammaSpace_Cloud_Pipeline.ipynb" target="_blank" rel="noopener">🚀 Open 1-Click Google Colab</a>
        </div>
      </div>
    </div>`);
    body.append(modeSect);
    $$('#pipeModeSeg [data-pm]', modeSect).forEach(b => {
      b.onclick = () => {
        store.set('pipelineMode', b.dataset.pm);
        this.openStage(1);
      };
    });
    $('#cloudUrlInp', modeSect)?.addEventListener('input', e => {
      store.set('cloudUrl', e.target.value.trim());
    });

    body.append(h(`<div class="sect"><label class="drop" for="file"><strong>Open a 3D Scan (.ply / .ksplat / .splat)</strong><span>Or drop a pre-built Gaussian splat file directly.</span></label>
      <div id="savedRow" class="row" hidden></div></div>`));
    LS.idbGet('last').then(v => {
      const row = $('#savedRow', body);
      if (!v?.buffer || !row) return;
      row.hidden = false;
      row.innerHTML = `<span class="dim">Saved: ${esc(v.name)} · ${mb(v.buffer.byteLength)}</span><button class="primary" id="reopen">Reopen</button><button id="forget">Forget</button>`;
      $('#reopen', row).onclick = () => this.openCustom(v.buffer, v.name, v.roll || 0, {
        walkReady: !!v.walkReady,
        sceneJson: v.sceneJson,
        navgrid: v.navgrid,
      });
      $('#forget', row).onclick = async () => { await LS.idbDel('last'); row.hidden = true; toast('Saved scan removed.'); };
    });
    if (this.custom) {
      body.append(h(`<div class="sect"><div class="row"><button id="rollL">Tilt −90°</button><button id="rollR">Tilt +90°</button><button id="dlPly" class="primary">Download .ply</button></div>
        <p class="lead">Use <kbd>[</kbd> <kbd>]</kbd> if a custom scan is sideways, or switch between <b>Walk</b> and <b>Orbit</b> in Stage 2.</p></div>`));
      $('#rollL', body).onclick = () => this.applyRoll(-1);
      $('#rollR', body).onclick = () => this.applyRoll(1);
      $('#dlPly', body).onclick = () => this.downloadCustomPly();
    }
    body.append(h(`<details class="sect"><summary>How to capture a room</summary><ol>
      <li>Walk a slow loop 1–2 m from the walls, phone at chest height, landscape.</li>
      <li>Cover corners, the floor and every object you want labelled from 2–3 heights.</li>
      <li>30–90 s per room; no fast pans; keep doors open so rooms link up.</li>
      <li>Upload the video above (Instant Browser or 1-Click Colab GPU), or run <code>python -m pipeline.run_all video.mp4</code>.</li></ol></details>`));
    if (this.data) {
      const scanned = Object.values(this.data.scenes).filter(s => !s.custom);
      body.append(h(`<div class="sect"><div class="kv"><span>Scenes</span><b>${scanned.length}</b></div>
        ${scanned.map(s => `<div class="kv"><span>${esc(s.space?.name || s.id)}</span><b>${esc(s.json.source || '')}</b></div>`).join('')}
        <div class="kv"><span>Metric scale</span><b>${scanned.every(s => s.json.metric) ? 'yes' : 'no (monocular)'}</b></div></div>`));
    }
  }

  paneNavigate(body) {
    if (this.mode !== 'room') {
      body.append(h(`<div class="sect"><p class="lead">Pick a scanned room to walk through it, or upload a video in Stage 1.</p><div class="list" id="scannedList"></div></div>`));
      const list = $('#scannedList', body);
      for (const s of this.data.building.spaces.filter(s => s.sceneId && this.data.scenes[s.sceneId])) {
        const b = h(`<button class="item" type="button">${iconSVG('room', 15)}<span class="nm">${esc(s.name)}</span><span class="go">enter</span></button>`);
        b.onclick = () => this.enterRoom(s.sceneId); list.append(b);
      }
      return;
    }
    const walk = this.navMode === 'walk';
    body.append(h(`<div class="sect"><div class="seg"><button data-m="walk" class="${walk ? 'on' : ''}">Walk</button><button data-m="orbit" class="${walk ? '' : 'on'}">Orbit</button></div>
      <p class="lead">Use the on-screen <b>MOVE</b> &amp; <b>LOOK</b> joysticks (with mouse, touch or Gamepad), or <kbd>W A S D</kbd> / arrows + drag view to look, <kbd>Shift</kbd> to run. Eye height ${EYE} m, collisions from the navgrid.</p>
      <div class="row"><button id="respawn">Back to spawn</button><label class="chk"><input type="checkbox" id="collide" ${this.nav.collide ? 'checked' : ''}> collisions</label><label class="chk"><input type="checkbox" id="joyHudChk" ${this.nav.joyHud ? 'checked' : ''}> joysticks</label></div></div>`));
    $$('.seg [data-m]', body).forEach(b => b.onclick = () => this.setNavMode(b.dataset.m));
    $('#respawn', body).onclick = () => this.respawn();
    $('#collide', body).onchange = e => { this.nav.collide = e.target.checked; };
    $('#joyHudChk', body).onchange = e => { this.nav.setJoyHud(e.target.checked); };
    const refs = this.room.rec.json.refinements || [];
    const sect = h(`<div class="sect"><div class="slabel"><span>Refined regions</span><b>${refs.length}</b></div><div class="list" id="refList"></div></div>`);
    body.append(sect);
    const list = $('#refList', sect);
    if (!refs.length) list.append(h(`<p class="lead">No region has been re-captured yet. The pipeline lists each re-shoot here with its box.</p>`));
    for (const ref of refs) {
      const on = !!this.room.regionBoxes.get(ref.id)?.visible;
      const b = h(`<div class="item ${on ? 'on' : ''}"><span class="sw" style="background:#ffb454"></span><span class="nm">${esc(ref.id)} <span class="dim">${esc(ref.date || '')}</span></span>
        <button data-a="hl">${on ? 'Hide' : 'Highlight'}</button><button data-a="look">Look</button></div>`);
      b.querySelector('[data-a=hl]').onclick = () => { this.room.toggleRegion(ref, !on); this.openStage(2); };
      b.querySelector('[data-a=look]').onclick = () => {
        this.room.toggleRegion(ref, true);
        const mn = new THREE.Vector3(...ref.region.min), mx = new THREE.Vector3(...ref.region.max);
        const c = mn.clone().add(mx).multiplyScalar(0.5), s = mx.clone().sub(mn);
        this.setNavMode('orbit');
        this.nav.flyTo({ position: c.clone().add(new THREE.Vector3(s.x * 0.8 + 1, s.y + 1.5, s.z * 0.8 + 1.5)), target: c, duration: 1 });
        this.openStage(2);
      };
      list.append(b);
    }
    const sc = this.room.rec.json;
    body.append(h(`<div class="sect"><div class="kv"><span>Source</span><b>${esc(sc.source || 'n/a')}</b></div>
      <div class="kv"><span>Gaussians</span><b>${this.room.splatCount ? this.room.splatCount.toLocaleString() : (this.room.loaded ? 'n/a' : 'loading…')}</b></div>
      <div class="kv"><span>Metric</span><b>${sc.metric ? 'yes' : 'no (scale guessed)'}</b></div></div>`));
  }

  paneObjects(body) {
    const inRoom = this.mode === 'room' && !this.custom;
    const list = inRoom ? this.data.pois.filter(p => p.sceneId === this.room.id) : this.data.pois;
    const density = store.get('labelDensity', 'off');
    body.append(h(`<div class="sect">
      <div class="slabel"><span>3D Markers Display</span><b>${density === 'off' ? 'Off (Clean View)' : density === 'aim' ? 'Aim & Nearby' : 'All Labels'}</b></div>
      <div class="seg small" id="densitySeg">
        <button data-d="off" class="${density === 'off' ? 'on' : ''}">Off (Clean)</button>
        <button data-d="aim" class="${density === 'aim' ? 'on' : ''}">Aim / Nearby</button>
        <button data-d="all" class="${density === 'all' ? 'on' : ''}">All Labels</button>
      </div>
      <p class="lead">${inRoom ? `${list.length} objects detected in <b>${esc(this.room.name)}</b>.` : `${list.length} labelled objects across the building.`} Search with <kbd>/</kbd> or press <kbd>L</kbd> to toggle labels.</p>
      <div class="seg small" id="typeF"><button data-t="" class="on">All</button><button data-t="info">Info</button><button data-t="toggle">Toggle</button><button data-t="grab">Grab</button></div>
      <div class="list" id="poiList"></div></div>`));
    $$('#densitySeg [data-d]', body).forEach(b => b.onclick = () => {
      store.set('labelDensity', b.dataset.d);
      const btn = $('#labelToggleBtn');
      if (btn) {
        btn.textContent = b.dataset.d === 'off' ? '🏷️ Labels: Off' : b.dataset.d === 'aim' ? '🏷️ Labels: Aim' : '🏷️ Labels: All';
        btn.classList.toggle('on', b.dataset.d !== 'off');
      }
      this.openStage(3);
    });
    const fill = t => {
      const box = $('#poiList', body); box.innerHTML = '';
      for (const p of list.filter(p => !t || p.type === t)) {
        const key = iconKey(p.category, p.label);
        const b = h(`<div class="item ${this.selected?.key === p.key ? 'on' : ''}" style="--c:${iconColor(key)}">${iconSVG(key, 15)}
          <span class="nm">${esc(p.label)} <span class="dim">${esc(inRoom ? p.category : p.room)}</span></span>
          <span class="tag t-${esc(p.type)}">${esc(p.type)}</span><button data-a="go">Go</button><button data-a="route">Route</button></div>`);
        b.querySelector('[data-a=go]').onclick = () => this.selectPOI(p);
        b.querySelector('[data-a=route]').onclick = () => { this.selected = p; this.routeTo(p); this.showInfo(p); };
        box.append(b);
      }
    };
    $$('#typeF button', body).forEach(b => b.onclick = () => { $$('#typeF button', body).forEach(x => x.classList.toggle('on', x === b)); fill(b.dataset.t); });
    fill('');
    const model = this.room?.rec.labels?.model;
    if (inRoom && model) body.append(h(`<div class="sect"><div class="kv"><span>Detector</span><b>${esc(model)}</b></div></div>`));
  }

  paneBuilding(body, opts = {}) {
    const b = this.data.building;
    if (opts.planned) {
      const s = opts.planned;
      body.append(h(`<div class="sect planned"><div class="ph">${iconSVG('room', 18)}<div><h3>${esc(s.name)}</h3><span class="tag soon">not scanned yet</span></div></div>
        <p class="lead">This ${esc(s.kind || 'space')} is on the plan but has no splat. Capture it and it drops into the building:</p>
        <ol><li>Stand at the door, record a slow 60 s loop of the ${esc(s.kind || 'room')} (Stage 1 tips).</li>
        <li>Include the doorway in the first and last seconds so it aligns to the hallway.</li>
        <li>Run the recon + labeling pipeline; add <code>sceneId</code> for <code>${esc(s.id)}</code> in building.json.</li></ol>
        <div class="row"><button class="primary" id="routePlanned">Route here</button><button id="backList">All spaces</button></div></div>`));
      $('#routePlanned', body).onclick = () => this.routeTo({ space: s });
      $('#backList', body).onclick = () => this.openStage(4);
      return;
    }
    if (b.floors.length > 1) {
      const seg = h(`<div class="sect"><div class="seg">${b.floors.map(f => `<button data-f="${esc(f.id)}" class="${f.id === this.floorId ? 'on' : ''}">${esc(f.name || f.id)}</button>`).join('')}</div></div>`);
      $$('[data-f]', seg).forEach(x => x.onclick = () => { this.floorId = x.dataset.f; this.enterOverview(); });
      body.append(seg);
    }
    const sp = b.spaces.filter(s => (s.floor ?? b.floors[0].id) === this.floorId);
    const nScanned = sp.filter(s => s.sceneId && this.data.scenes[s.sceneId]).length;
    body.append(h(`<div class="sect"><p class="lead"><b>${esc(b.name || 'Building')}</b>: ${sp.length} spaces, ${nScanned} scanned, ${b.doors.length} doors. ${this.mode === 'room' ? '' : 'Click a room on the plan, or:'}</p><div class="list" id="spaceList"></div>
      <div class="legend"><span><i class="sw scanned"></i>scanned</span><span><i class="sw planned"></i>planned</span><span><i class="sw door"></i>door</span><span><i class="sw you"></i>you</span></div></div>`));
    const list = $('#spaceList', body);
    for (const s of sp) {
      const scanned = s.sceneId && this.data.scenes[s.sceneId];
      const n = this.data.pois.filter(p => p.sceneId === s.sceneId).length;
      const it = h(`<div class="item" data-space="${esc(s.id)}">${iconSVG(s.kind === 'hallway' ? 'pin' : 'room', 15)}<span class="nm">${esc(s.name)} <span class="dim">${scanned ? n + ' objects' : 'planned'}</span></span>
        <button data-a="enter" class="${scanned ? 'primary' : ''}">${scanned ? 'Enter' : 'Info'}</button><button data-a="route">Route</button></div>`);
      it.querySelector('[data-a=enter]').onclick = () => this.onSpaceClick(s);
      it.querySelector('[data-a=route]').onclick = () => this.routeTo({ space: s });
      list.append(it);
    }
    if (this.data.demo) body.append(h(`<p class="lead dim">Demo data from <code>web/fixtures/</code>: web/scenes/building.json is not there yet. The splat is the real cliproom scan.</p>`));
  }

  paneVR(body) {
    const ok = this.xr?.supportedVR;
    body.append(h(`<div class="sect">${ok ? `<button class="primary wide" id="enterVR">Enter VR</button>` : `<div class="warnbox"><b>WebXR VR isn't available in this browser.</b> Everything below also works with the mouse. To try VR on a desktop, install the <a href="https://chromewebstore.google.com/detail/immersive-web-emulator/cgffilbpcibhmcfbgggfhfolhkfbhmik" target="_blank" rel="noopener">Immersive Web Emulator</a> extension and reload. On a Quest, open this link in the Meta Quest browser.</div>`}
      <p class="lead">In VR: push a thumbstick forward to aim the teleport arc (green only on free navgrid cells), let go to jump. Flick left/right for a 30° snap turn. Point and pull the trigger at a marker for its info panel; trigger on a toggle flips it; squeeze or trigger on a pink box grabs it.</p></div>`));
    if (ok) $('#enterVR', body).onclick = () => {
      if (this.mode !== 'room') { toast('Enter a scanned room first.'); return; }
      this.xr.enter().catch(e => toast('Could not start VR: ' + e.message, 'err'));
    };
    if (this.mode !== 'room' || this.custom) {
      body.append(h(`<p class="lead">Enter a scanned room to use its interactive objects.</p>`));
      return;
    }
    const twins = this.data.pois.filter(p => p.sceneId === this.room.id && p.type !== 'info');
    const sect = h(`<div class="sect"><div class="slabel"><span>Interactive objects</span><b>${twins.length}</b></div><div class="list" id="twinList"></div>
      <div class="row"><button id="resetTwins">Reset all states</button></div></div>`);
    body.append(sect);
    for (const p of twins) {
      const key = iconKey(p.category, p.label);
      const on = this.room.toggleState(p);
      const w = toggleWords(p);
      const it = h(`<div class="item" style="--c:${iconColor(key)}">${iconSVG(key, 15)}<span class="nm">${esc(p.label)}</span>
        ${p.type === 'toggle' ? `<button data-a="t" class="${on ? 'on' : ''}">${on ? w[0] : w[1]}</button>` : `<button data-a="g">${this.carrying?.key === p.key ? 'drop' : 'grab'}</button>`}</div>`);
      it.querySelector('button').onclick = () => { if (p.type === 'toggle') this.toggle(p); else { this.selectPOI(p, { fly: true }); this.toggleCarry(p); this.openStage(5); } };
      $('#twinList', sect).append(it);
    }
    $('#resetTwins', sect).onclick = () => {
      for (const p of twins) { if (p.type === 'toggle') this.room.setToggle(p, false); else this.room.resetGrab(p); }
      toast('Twin states reset.'); this.openStage(5);
    };
  }
}

const app = new App();
window.ns = {
  app,
  state: () => ({
    ready: !!app.data, mode: app.mode, demo: app.data?.demo, room: app.room?.id || null, loaded: !!app.room?.loaded,
    loading: app.loadingScene || null, progress: app.room?.progress || 0, splats: app.room?.splatCount || 0,
    selected: app.selected?.key || null, nav: app.navMode,
    route: app.route ? { length: app.route.length, points: app.route.points.length, via: app.route.via } : null,
    camera: app.camera.position.toArray().map(v => +v.toFixed(2)), fps: app.fps,
  }),
  search: q => search(app.index, q).map(r => ({ key: r.item.key, label: r.item.label, room: r.item.room })),
  route: key => { const p = app.poiByKey(key) || app.data.spaceItems.find(s => s.key === key || s.id === key); return p ? !!app.routeTo(p) : false; },
  select: key => app.selectPOI(app.poiByKey(key)),
  enter: spaceId => app.onSpaceClick(app.data.building.spaces.find(s => s.id === spaceId)),
  overview: () => app.enterOverview(),
  processVideo: file => app.loadVideoFile(file),
};
app.init();
