// Stage 5: WebXR immersive-vr digital twin. The splat is an ordinary scene
// object (DropInViewer), so it renders in stereo with the rest of the scene.
// Locomotion: teleport arc limited to free navgrid cells + snap turn.
// Interaction: controller ray picks POIs (info panel / toggle) and grabs proxy boxes.

import * as THREE from 'three';
import { XRControllerModelFactory } from 'three/addons/webxr/XRControllerModelFactory.js';
import { FREE, canStand } from './navgrid.js';
import { toggleWords } from './room.js';

const SNAP = Math.PI / 6;

export class XRMode {
  constructor(app) {
    this.app = app;
    this.renderer = app.renderer;
    this.rig = app.rig;
    this.camera = app.camera;
    this.session = null;
    this.controllers = [];
    this.raycaster = new THREE.Raycaster();
    this.raycaster.camera = this.camera;
    this.tmpM = new THREE.Matrix4();
    this.arc = makeArc();
    this.target = makeTarget();
    this.panel = new VRPanel();
    this.rig.add(this.panel.mesh);
    this.app.scene.add(this.arc, this.target);
    this.arc.visible = this.target.visible = false;
    this.supportedVR = false;
  }

  async checkSupport() {
    try { this.supportedVR = !!(navigator.xr && await navigator.xr.isSessionSupported('immersive-vr')); }
    catch { this.supportedVR = false; }
    return this.supportedVR;
  }

  async enter() {
    if (!this.supportedVR) throw new Error('WebXR immersive-vr is not available in this browser');
    const session = await navigator.xr.requestSession('immersive-vr', { optionalFeatures: ['local-floor', 'bounded-floor', 'hand-tracking'] });
    this.renderer.xr.setReferenceSpaceType('local-floor');
    await this.renderer.xr.setSession(session);
    this.session = session;
    this.setupControllers();
    this.onStart();
    session.addEventListener('end', () => this.onEnd());
  }

  exit() { this.session?.end(); }

  setupControllers() {
    if (this.controllers.length) return;
    const factory = new XRControllerModelFactory();
    for (let i = 0; i < 2; i++) {
      const ctrl = this.renderer.xr.getController(i);
      const ray = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, 0, -1)]),
        new THREE.LineBasicMaterial({ color: 0x49c9ff, transparent: true, opacity: 0.8 }));
      ray.scale.z = 4;
      ctrl.add(ray);
      const state = { ctrl, ray, gamepad: null, hand: '', aiming: false, turned: false, grabbed: null, hover: null };
      ctrl.addEventListener('connected', e => { state.gamepad = e.data.gamepad; state.hand = e.data.handedness; });
      ctrl.addEventListener('disconnected', () => { state.gamepad = null; });
      ctrl.addEventListener('selectstart', () => this.onSelectStart(state));
      ctrl.addEventListener('selectend', () => this.onSelectEnd(state));
      ctrl.addEventListener('squeezestart', () => this.onSelectStart(state, true));
      ctrl.addEventListener('squeezeend', () => this.onSelectEnd(state));
      this.rig.add(ctrl);
      const grip = this.renderer.xr.getControllerGrip(i);
      grip.add(factory.createControllerModel(grip));
      this.rig.add(grip);
      this.controllers.push(state);
    }
  }

  onStart() {
    const app = this.app, cam = this.camera;
    // move the rig to where the desktop camera stood, facing the same way
    this.saved = { pos: cam.position.clone(), rot: cam.rotation.clone() };
    const yaw = cam.rotation.y;
    this.rig.position.set(cam.position.x, app.nav.floorY, cam.position.z);
    this.rig.rotation.set(0, yaw, 0);
    cam.position.set(0, 1.6, 0);
    cam.rotation.set(0, 0, 0);
    document.body.classList.add('in-xr');
    app.emit('xr', true);
  }

  onEnd() {
    const app = this.app, cam = this.camera;
    const head = new THREE.Vector3();
    cam.getWorldPosition(head);
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(cam.getWorldQuaternion(new THREE.Quaternion()));
    this.rig.position.set(0, 0, 0);
    this.rig.rotation.set(0, 0, 0);
    for (const s of this.controllers) if (s.grabbed) this.release(s);
    this.panel.hide();
    this.arc.visible = this.target.visible = false;
    cam.position.set(head.x, app.nav.floorY + 1.6, head.z);
    cam.rotation.set(0, Math.atan2(-fwd.x, -fwd.z), 0, 'YXZ');
    this.session = null;
    document.body.classList.remove('in-xr');
    app.emit('xr', false);
  }

  get presenting() { return this.renderer.xr.isPresenting; }

  rayFrom(state) {
    this.tmpM.identity().extractRotation(state.ctrl.matrixWorld);
    this.raycaster.ray.origin.setFromMatrixPosition(state.ctrl.matrixWorld);
    this.raycaster.ray.direction.set(0, 0, -1).applyMatrix4(this.tmpM);
    this.raycaster.camera = this.renderer.xr.getCamera();
    return this.raycaster;
  }

  pick(state) {
    const objs = this.app.room?.pickables || [];
    if (!objs.length) return null;
    const hits = this.rayFrom(state).intersectObjects(objs, false).filter(h => h.object.visible);
    return hits[0] || null;
  }

  onSelectStart(state, squeeze = false) {
    const hit = this.pick(state);
    if (hit?.object.userData.grab) {
      const poi = hit.object.userData.poi;
      const r = this.app.room.recOf(poi);
      if (r?.proxy) { state.ctrl.attach(r.proxy); state.grabbed = poi; this.app.selectPOI(poi, { fly: false, quiet: true }); return; }
    }
    if (hit?.object.userData.poi) {
      const poi = hit.object.userData.poi;
      this.app.selectPOI(poi, { fly: false, quiet: true });
      if (poi.type === 'toggle' && !squeeze) this.app.toggle(poi);
      this.panel.show(this.app, poi, this.camera);
      return;
    }
    if (squeeze) return;
    // no hit: point at the floor to teleport there (works without a thumbstick)
    const p = this.floorHit(this.rayFrom(state).ray);
    if (p && this.validCell(p.x, p.z)) this.teleport(p);
    this.panel.hide();
  }

  onSelectEnd(state) { if (state.grabbed) this.release(state); }

  release(state) {
    const r = this.app.room?.recOf(state.grabbed);
    if (r?.proxy) {
      this.app.room.group.attach(r.proxy);
      this.app.room.saveGrab(state.grabbed);
    }
    state.grabbed = null;
  }

  floorHit(ray) {
    const y = this.app.nav.floorY;
    if (Math.abs(ray.direction.y) < 1e-4) return null;
    const t = (y - ray.origin.y) / ray.direction.y;
    if (t <= 0 || t > 30) return null;
    return ray.origin.clone().addScaledVector(ray.direction, t);
  }

  validCell(x, z) {
    const g = this.app.nav.grid;
    if (!g) return true;                 // custom scans have no navgrid
    return g.valueAt(x, z) === FREE && canStand(g, x, z, 0.15);
  }

  teleport(p) {
    const head = new THREE.Vector3();
    this.camera.getWorldPosition(head);
    this.rig.position.x += p.x - head.x;
    this.rig.position.z += p.z - head.z;
  }

  snapTurn(dir) {
    const head = new THREE.Vector3();
    this.camera.getWorldPosition(head);
    const off = this.rig.position.clone().sub(head);
    off.applyAxisAngle(new THREE.Vector3(0, 1, 0), dir * SNAP);
    this.rig.position.copy(head).add(off);
    this.rig.rotation.y += dir * SNAP;
  }

  update() {
    if (!this.presenting) return;
    let anyAim = false;
    for (const s of this.controllers) {
      const gp = s.gamepad;
      const ax = gp ? (gp.axes.length >= 4 ? gp.axes[2] : gp.axes[0] || 0) : 0;
      const ay = gp ? (gp.axes.length >= 4 ? gp.axes[3] : gp.axes[1] || 0) : 0;
      // snap turn
      if (Math.abs(ax) > 0.7 && !s.turned) { this.snapTurn(ax > 0 ? -1 : 1); s.turned = true; }
      if (Math.abs(ax) < 0.3) s.turned = false;
      // teleport arc while the stick is pushed forward, teleport on release
      if (ay < -0.6) {
        s.aiming = true; anyAim = true;
        this.updateArc(s);
      } else if (s.aiming && ay > -0.3) {
        s.aiming = false;
        if (this.arcValid) this.teleport(this.arcPoint);
      } else if (s.aiming) anyAim = true;
      // hover feedback
      const hit = this.pick(s);
      s.ray.material.color.setHex(hit ? 0xffffff : 0x49c9ff);
      s.ray.scale.z = hit ? hit.distance : 4;
    }
    if (!anyAim) { this.arc.visible = false; this.target.visible = false; }
    this.panel.face(this.camera);
  }

  updateArc(s) {
    const o = new THREE.Vector3().setFromMatrixPosition(s.ctrl.matrixWorld);
    this.tmpM.identity().extractRotation(s.ctrl.matrixWorld);
    const v = new THREE.Vector3(0, 0, -1).applyMatrix4(this.tmpM).multiplyScalar(7);
    const g = -9.8, y0 = this.app.nav.floorY;
    const pts = [];
    let hit = null;
    for (let k = 0; k <= 40; k++) {
      const t = k * 0.04;
      const p = new THREE.Vector3(o.x + v.x * t, o.y + v.y * t + 0.5 * g * t * t, o.z + v.z * t);
      if (p.y <= y0) { const prev = pts[pts.length - 1] || o; const f = (prev.y - y0) / ((prev.y - p.y) || 1); p.lerpVectors(prev, p, f); p.y = y0; pts.push(p); hit = p; break; }
      pts.push(p);
    }
    const pos = this.arc.geometry.attributes.position;
    for (let k = 0; k < pos.count; k++) { const p = pts[Math.min(k, pts.length - 1)]; pos.setXYZ(k, p.x, p.y, p.z); }
    pos.needsUpdate = true;
    this.arc.geometry.computeBoundingSphere();
    this.arcValid = !!hit && this.validCell(hit.x, hit.z);
    this.arcPoint = hit;
    const col = this.arcValid ? 0x53d7a0 : 0xff6b73;
    this.arc.material.color.setHex(col);
    this.arc.visible = true;
    this.target.visible = !!hit;
    if (hit) { this.target.position.copy(hit).setY(y0 + 0.02); this.target.material.color.setHex(col); }
  }
}

function makeArc() {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(41 * 3), 3));
  const l = new THREE.Line(g, new THREE.LineBasicMaterial({ color: 0x53d7a0 }));
  l.frustumCulled = false;
  return l;
}

function makeTarget() {
  const m = new THREE.Mesh(new THREE.RingGeometry(0.22, 0.32, 32), new THREE.MeshBasicMaterial({ color: 0x53d7a0, side: THREE.DoubleSide }));
  m.rotation.x = -Math.PI / 2;
  return m;
}

// floating info panel rendered to a canvas texture
class VRPanel {
  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = 768; this.canvas.height = 400;
    this.tex = new THREE.CanvasTexture(this.canvas);
    this.tex.colorSpace = THREE.SRGBColorSpace;
    this.mesh = new THREE.Mesh(new THREE.PlaneGeometry(0.77, 0.4), new THREE.MeshBasicMaterial({ map: this.tex, transparent: true, depthTest: false }));
    this.mesh.renderOrder = 30;
    this.mesh.visible = false;
    this.img = new Image();
    this.img.crossOrigin = 'anonymous';
  }

  show(app, poi, camera) {
    this.poi = poi; this.app = app;
    const draw = () => this.draw();
    if (poi.thumb && this.img.dataset.src !== poi.thumb) { this.img.dataset.src = poi.thumb; this.img.onload = draw; this.img.src = poi.thumb; }
    this.draw();
    // in front of the head, 0.9 m away, slightly below eye level (rig-local coords)
    const head = camera.position.clone();
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
    fwd.y = 0; fwd.normalize();
    this.mesh.position.copy(head).addScaledVector(fwd, 0.9).add(new THREE.Vector3(0, -0.15, 0));
    this.mesh.visible = true;
  }

  hide() { this.mesh.visible = false; this.poi = null; }

  face(camera) {
    if (this.mesh.visible) this.mesh.lookAt(camera.getWorldPosition(new THREE.Vector3()));
    if (this.mesh.visible && this.poi) this.draw(true);
  }

  draw(cheap) {
    const p = this.poi; if (!p) return;
    const state = p.type === 'toggle' ? this.app.room?.toggleState(p) : null;
    const key = JSON.stringify([p.key, state, this.img.complete && this.img.naturalWidth]);
    if (cheap && key === this.lastKey) return;
    this.lastKey = key;
    const g = this.canvas.getContext('2d'), W = 768, H = 400;
    g.clearRect(0, 0, W, H);
    g.fillStyle = 'rgba(12,18,28,0.94)'; roundRect(g, 0, 0, W, H, 28); g.fill();
    g.strokeStyle = '#49c9ff'; g.lineWidth = 4; roundRect(g, 2, 2, W - 4, H - 4, 26); g.stroke();
    let x = 32;
    if (p.thumb && this.img.complete && this.img.naturalWidth) {
      const s = Math.min(220 / this.img.naturalWidth, 220 / this.img.naturalHeight);
      g.drawImage(this.img, 32, 40, this.img.naturalWidth * s, this.img.naturalHeight * s);
      x = 280;
    }
    g.fillStyle = '#e8eef7'; g.font = '700 46px system-ui, sans-serif'; g.fillText(p.label, x, 84);
    g.fillStyle = '#8a97ab'; g.font = '500 26px system-ui, sans-serif'; g.fillText(`${p.category} · ${p.room}`, x, 124);
    g.fillStyle = '#cfd8e6'; g.font = '400 26px system-ui, sans-serif';
    wrap(g, p.description || '', x, 172, W - x - 32, 34, 4);
    g.font = '600 28px system-ui, sans-serif';
    if (p.type === 'toggle') { g.fillStyle = state ? '#ffd166' : '#8a97ab'; g.fillText(`State: ${toggleWords(p)[state ? 0 : 1]}  (trigger to flip)`, x, H - 40); }
    else if (p.type === 'grab') { g.fillStyle = '#ffb3f1'; g.fillText('Grab the pink proxy box to move it', x, H - 56); g.fillStyle = '#8a97ab'; g.font = '400 22px system-ui'; g.fillText('The photoreal splat itself cannot move.', x, H - 24); }
    else { g.fillStyle = '#53d7a0'; g.fillText('Info', x, H - 40); }
    this.tex.needsUpdate = true;
  }
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}

function wrap(g, text, x, y, maxW, lh, maxLines) {
  const words = text.split(/\s+/); let line = '', n = 0;
  for (const w of words) {
    const t = line ? line + ' ' + w : w;
    if (g.measureText(t).width > maxW && line) { g.fillText(line, x, y); y += lh; line = w; if (++n >= maxLines - 1) break; }
    else line = t;
  }
  if (line) g.fillText(line, x, y);
}
