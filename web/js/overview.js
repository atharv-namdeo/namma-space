// Stage 4: building overview. Extrudes building.json polygons into a clean 3D
// floor plan (floors, low walls with door gaps, door markers, name chips),
// styles scanned vs planned spaces and handles hover / click picking.

import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { polygonCentroid, distToSegment, DOOR_HALF } from './navgrid.js';
import { esc, h } from './util.js';
import { iconSVG, iconKey, iconCanvas } from './icons.js';

const WALL_H = 1.1, WALL_T = 0.14;

const MAT = {
  scanned: { color: 0x1e6f93, emissive: 0x0b3346 },
  planned: { color: 0x2b3546, emissive: 0x0b0f16 },
  hallway: { color: 0x26313f, emissive: 0x0c1118 },
};

export class Overview {
  constructor(app) {
    this.app = app;
    this.group = new THREE.Group();
    this.group.name = 'overview';
    this.floors = new Map();          // floorId -> {group, pickables, chips}
    this.hovered = null;
    this.youMarker = this.makeYouMarker();
    this.group.add(this.youMarker);
  }

  isScanned(space) {
    return !!(space.sceneId && this.app.data.scenes[space.sceneId]);
  }

  build() {
    const { building } = this.app.data;
    for (const f of building.floors) {
      const g = new THREE.Group();
      g.position.y = f.elevation || 0;
      const fl = { group: g, pickables: [], chips: [], floor: f };
      for (const s of building.spaces.filter(s => (s.floor ?? building.floors[0].id) === f.id)) this.buildSpace(s, fl);
      for (const d of building.doors) {
        const sp = building.spaces.find(s => s.id === d.between?.[0]);
        if ((sp?.floor ?? building.floors[0].id) === f.id) this.buildDoor(d, fl);
      }
      this.buildPOIDots(fl);
      this.floors.set(f.id, fl);
      this.group.add(g);
    }
  }

  buildSpace(space, fl) {
    const scanned = this.isScanned(space);
    const kind = scanned ? 'scanned' : (space.kind === 'hallway' ? 'hallway' : 'planned');
    const shape = new THREE.Shape(space.polygon.map(([x, z]) => new THREE.Vector2(x, -z)));
    const geo = new THREE.ShapeGeometry(shape);
    geo.rotateX(-Math.PI / 2);
    const mat = new THREE.MeshStandardMaterial({
      color: MAT[kind].color, emissive: MAT[kind].emissive, roughness: 0.9, metalness: 0,
      transparent: true, opacity: scanned ? 0.95 : 0.8,
    });
    const floor = new THREE.Mesh(geo, mat);
    floor.position.y = -0.02;
    floor.userData = { space, kind, baseEmissive: MAT[kind].emissive };
    floor.receiveShadow = false;
    fl.group.add(floor);
    fl.pickables.push(floor);

    // walls with door gaps
    const doors = this.app.data.building.doors.filter(d => d.between?.includes(space.id));
    const wallMat = new THREE.MeshStandardMaterial({
      color: scanned ? 0x9fd9f2 : 0x6d7b90, roughness: 0.8, transparent: !scanned, opacity: scanned ? 1 : 0.55,
    });
    const edgeMat = new THREE.LineBasicMaterial({ color: scanned ? 0x49c9ff : 0x56657a });
    const P = space.polygon;
    const c = polygonCentroid(P);
    for (let a = 0; a < P.length; a++) {
      const A = P[a], B = P[(a + 1) % P.length];
      const L = Math.hypot(B[0] - A[0], B[1] - A[1]);
      if (L < 1e-3) continue;
      const ux = (B[0] - A[0]) / L, uz = (B[1] - A[1]) / L;
      // gaps along this edge
      const gaps = [];
      for (const d of doors) {
        const [dx, , dz] = d.position;
        if (distToSegment(dx, dz, A[0], A[1], B[0], B[1]) > 0.35) continue;
        const t = (dx - A[0]) * ux + (dz - A[1]) * uz;
        gaps.push([t - DOOR_HALF, t + DOOR_HALF]);
      }
      gaps.sort((p, q) => p[0] - q[0]);
      let t0 = 0;
      const segs = [];
      for (const [g0, g1] of gaps) { if (g0 > t0) segs.push([t0, g0]); t0 = Math.max(t0, g1); }
      if (t0 < L) segs.push([t0, L]);
      // inward normal so shared walls of neighbours sit side by side, not z-fighting
      let nx = -uz, nz = ux;
      const mx = (A[0] + B[0]) / 2, mz = (A[1] + B[1]) / 2;
      if ((c[0] - mx) * nx + (c[1] - mz) * nz < 0) { nx = -nx; nz = -nz; }
      for (const [s0, s1] of segs) {
        const len = s1 - s0;
        if (len < 0.05) continue;
        const mid = (s0 + s1) / 2;
        const box = new THREE.BoxGeometry(len, WALL_H, WALL_T);
        const w = new THREE.Mesh(box, wallMat);
        w.position.set(A[0] + ux * mid + nx * WALL_T / 2, WALL_H / 2, A[1] + uz * mid + nz * WALL_T / 2);
        w.rotation.y = -Math.atan2(uz, ux);
        fl.group.add(w);
        const e = new THREE.LineSegments(new THREE.EdgesGeometry(box), edgeMat);
        e.position.copy(w.position); e.rotation.copy(w.rotation);
        fl.group.add(e);
      }
    }

    // name chip
    const chip = h(`<button class="roomchip ${kind}" data-space="${esc(space.id)}" type="button">
      ${iconSVG(space.kind === 'hallway' ? 'pin' : 'room', 14)}<span class="nm">${esc(space.name)}</span>
      <span class="st">${scanned ? 'scanned · enter' : 'planned'}</span></button>`);
    chip.addEventListener('click', e => { e.stopPropagation(); this.app.onSpaceClick(space); });
    chip.addEventListener('pointerenter', () => this.setHover(floor));
    chip.addEventListener('pointerleave', () => this.setHover(null));
    const obj = new CSS2DObject(chip);
    obj.position.set(c[0], WALL_H + 0.6, c[1]);
    fl.group.add(obj);
    fl.chips.push(obj);
  }

  buildDoor(d, fl) {
    const [x, , z] = d.position;
    const g = new THREE.Group();
    const mat = new THREE.MeshStandardMaterial({ color: 0x53d7a0, emissive: 0x1f6b4d, roughness: 0.6 });
    const post = new THREE.BoxGeometry(0.08, 2.0, 0.08);
    const lintel = new THREE.BoxGeometry(DOOR_HALF * 2, 0.08, 0.08);
    const p1 = new THREE.Mesh(post, mat), p2 = new THREE.Mesh(post, mat), l = new THREE.Mesh(lintel, mat);
    p1.position.set(-DOOR_HALF, 1.0, 0); p2.position.set(DOOR_HALF, 1.0, 0); l.position.set(0, 2.0, 0);
    g.add(p1, p2, l);
    // orient along the wall it sits on
    const sp = this.app.data.building.spaces.find(s => s.id === d.between?.[0]);
    if (sp) {
      let best = Infinity, ang = 0;
      const P = sp.polygon;
      for (let a = 0; a < P.length; a++) {
        const A = P[a], B = P[(a + 1) % P.length];
        const dd = distToSegment(x, z, A[0], A[1], B[0], B[1]);
        if (dd < best) { best = dd; ang = -Math.atan2(B[1] - A[1], B[0] - A[0]); }
      }
      g.rotation.y = ang;
    }
    g.position.set(x, 0, z);
    g.userData.door = d;
    fl.group.add(g);
  }

  buildPOIDots(fl) {
    const { pois } = this.app.data;
    for (const p of pois) {
      if (this.app.data.floorOf(p.sceneId) !== fl.floor.id) continue;
      const tex = new THREE.CanvasTexture(iconCanvas(iconKey(p.category, p.label)));
      tex.colorSpace = THREE.SRGBColorSpace;
      const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
      s.scale.setScalar(0.55);
      s.position.set(p.obj.center[0], WALL_H + 0.25, p.obj.center[2]);
      s.renderOrder = 5;
      s.userData.poi = p;
      fl.group.add(s);
      fl.pickables.push(s);
    }
  }

  makeYouMarker() {
    const g = new THREE.Group();
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.35, 0.9, 20), new THREE.MeshStandardMaterial({ color: 0xff6b73, emissive: 0x5a1a1f }));
    cone.rotation.x = Math.PI; cone.position.y = 1.9;
    const ring = new THREE.Mesh(new THREE.RingGeometry(0.4, 0.55, 32), new THREE.MeshBasicMaterial({ color: 0xff6b73, transparent: true, opacity: 0.8, side: THREE.DoubleSide }));
    ring.rotation.x = -Math.PI / 2; ring.position.y = 0.03;
    g.add(cone, ring);
    g.userData.ring = ring; g.userData.cone = cone;
    g.visible = false;
    return g;
  }

  setYou(x, z, floorElev = 0) {
    this.youMarker.visible = true;
    this.youMarker.position.set(x, floorElev, z);
  }

  showFloor(id) {
    for (const [fid, fl] of this.floors) setVisibleDeep(fl.group, fid === id);
  }

  setVisible(v, floorId) {
    this.group.visible = v;
    for (const [fid, fl] of this.floors) setVisibleDeep(fl.group, v && fid === floorId);
    this.youMarker.visible = v && this.youMarker.visible;
  }

  pickables(floorId) { return this.floors.get(floorId)?.pickables || []; }

  setHover(mesh) {
    if (this.hovered === mesh) return;
    if (this.hovered?.material?.emissive) this.hovered.material.emissive.setHex(this.hovered.userData.baseEmissive);
    this.hovered = mesh;
    document.querySelectorAll('.roomchip.hover').forEach(e => e.classList.remove('hover'));
    if (mesh?.material?.emissive) {
      mesh.material.emissive.setHex(mesh.userData.kind === 'scanned' ? 0x2a8fbf : 0x34445a);
      document.querySelector(`.roomchip[data-space="${CSS.escape(mesh.userData.space.id)}"]`)?.classList.add('hover');
    }
  }

  update(t) {
    if (this.youMarker.visible) {
      const k = (t * 0.8) % 1;
      this.youMarker.userData.ring.scale.setScalar(1 + k * 1.2);
      this.youMarker.userData.ring.material.opacity = 0.8 * (1 - k);
      this.youMarker.userData.cone.position.y = 1.9 + Math.sin(t * 3) * 0.12;
    }
  }

  // camera framing for the whole floor
  frame(floorId) {
    const fl = this.floors.get(floorId);
    const box = new THREE.Box3();
    for (const s of this.app.data.building.spaces) {
      if ((s.floor ?? this.app.data.building.floors[0].id) !== floorId) continue;
      for (const [x, z] of s.polygon) box.expandByPoint(new THREE.Vector3(x, fl?.floor.elevation || 0, z));
    }
    const c = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const r = Math.max(size.x, size.z) * 0.62 + 4;
    return { target: c, position: new THREE.Vector3(c.x + r * 0.15, c.y + r * 1.05, c.z + r * 0.85), radius: r };
  }
}

// CSS2DRenderer (r160) ignores parent visibility, so hide chips explicitly
export function setVisibleDeep(obj, v) {
  obj.visible = v;
  obj.traverse(o => { if (o.isCSS2DObject) { o.visible = v; if (!v) o.element.style.display = 'none'; } });
}
