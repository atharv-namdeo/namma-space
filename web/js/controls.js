// Stage 2 navigation: walk (PointerLock + WASD/arrows, Shift run, eye height
// stuck to the floor, navgrid collision with wall sliding), orbit, mobile
// joystick + drag-to-look, and smooth camera flights between viewpoints.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PointerLockControls } from 'three/addons/controls/PointerLockControls.js';
import { moveWithCollision } from './navgrid.js';
import { clamp, easeInOut, isTouch } from './util.js';

export const EYE = 1.6;
const WALK = 1.5, RUN = 3.4;

export class Navigator {
  constructor(app, camera, dom) {
    this.app = app;
    this.camera = camera;
    this.dom = dom;
    camera.rotation.order = 'YXZ';
    this.orbit = new OrbitControls(camera, dom);
    this.orbit.enableDamping = true;
    this.orbit.dampingFactor = 0.08;
    this.orbit.maxPolarAngle = Math.PI * 0.49;
    this.orbit.screenSpacePanning = false;
    this.lock = new PointerLockControls(camera, document.body);
    this.mode = 'orbit';                  // 'walk' | 'orbit'
    this.keys = Object.create(null);
    this.joy = { x: 0, y: 0, active: false };
    this.flight = null;
    this.floorY = 0;
    this.grid = null;                     // composite grid used for collision
    this.collide = true;
    this.bindKeys();
    this.bindTouch();
  }

  bindKeys() {
    addEventListener('keydown', e => {
      if (e.target && /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
      this.keys[e.code] = true;
    });
    addEventListener('keyup', e => { this.keys[e.code] = false; });
    addEventListener('blur', () => { this.keys = Object.create(null); });
  }

  // virtual joystick (left) + drag anywhere else to look
  bindTouch() {
    const joy = document.getElementById('joystick');
    const knob = joy?.querySelector('i');
    if (!joy) return;
    let jid = null, c0 = null;
    const R = 46;
    joy.addEventListener('pointerdown', e => {
      jid = e.pointerId; joy.setPointerCapture(e.pointerId);
      const r = joy.getBoundingClientRect(); c0 = [r.left + r.width / 2, r.top + r.height / 2];
      this.joy.active = true; move(e);
      e.preventDefault(); e.stopPropagation();
    });
    const move = e => {
      if (e.pointerId !== jid) return;
      let dx = e.clientX - c0[0], dy = e.clientY - c0[1];
      const L = Math.hypot(dx, dy);
      if (L > R) { dx *= R / L; dy *= R / L; }
      knob.style.transform = `translate(${dx}px,${dy}px)`;
      this.joy.x = dx / R; this.joy.y = dy / R;
    };
    joy.addEventListener('pointermove', move);
    const end = e => { if (e.pointerId !== jid) return; jid = null; this.joy = { x: 0, y: 0, active: false }; knob.style.transform = ''; };
    joy.addEventListener('pointerup', end);
    joy.addEventListener('pointercancel', end);

    // drag-to-look on the canvas when walking on touch screens
    let lid = null, last = null, moved = 0;
    this.dom.addEventListener('pointerdown', e => {
      if (this.mode !== 'walk' || e.pointerType === 'mouse') return;
      lid = e.pointerId; last = [e.clientX, e.clientY]; moved = 0;
    });
    this.dom.addEventListener('pointermove', e => {
      if (e.pointerId !== lid || this.mode !== 'walk') return;
      const dx = e.clientX - last[0], dy = e.clientY - last[1];
      last = [e.clientX, e.clientY]; moved += Math.abs(dx) + Math.abs(dy);
      this.look(-dx * 0.0042, -dy * 0.0042);
    });
    const lend = e => { if (e.pointerId === lid) { lid = null; this.lastDragMoved = moved; } };
    this.dom.addEventListener('pointerup', lend);
    this.dom.addEventListener('pointercancel', lend);
  }

  look(dyaw, dpitch) {
    const c = this.camera;
    c.rotation.y += dyaw;
    c.rotation.x = clamp(c.rotation.x + dpitch, -1.45, 1.45);
    c.rotation.z = 0;
  }

  setMode(m) {
    this.mode = m;
    this.orbit.enabled = m === 'orbit';
    if (m !== 'walk' && this.lock.isLocked) this.lock.unlock();
    document.body.classList.toggle('walking', m === 'walk');
    document.body.classList.toggle('touch', isTouch());
  }

  // place the walker; yaw: 0 looks down -Z (three.js convention)
  placeWalker(x, z, yaw = this.camera.rotation.y, pitch = 0) {
    this.camera.position.set(x, this.floorY + EYE, z);
    this.camera.rotation.set(pitch, yaw, 0, 'YXZ');
  }

  // fly to a pose; in walk mode the end pose is eye height, in orbit we also move the target
  flyTo({ position, yaw, pitch = 0, target = null, duration = 1.1 }) {
    const c = this.camera;
    const from = { p: c.position.clone(), q: c.quaternion.clone(), t: this.orbit.target.clone() };
    let toQ;
    if (target) {
      const m = new THREE.Matrix4().lookAt(position, target, new THREE.Vector3(0, 1, 0));
      toQ = new THREE.Quaternion().setFromRotationMatrix(m);
    } else {
      toQ = new THREE.Quaternion().setFromEuler(new THREE.Euler(pitch, yaw, 0, 'YXZ'));
    }
    return new Promise(res => {
      this.flight = { from, to: { p: position.clone(), q: toQ, t: target ? target.clone() : null }, t: 0, dur: duration, res };
    });
  }

  update(dt) {
    const c = this.camera;
    if (this.flight) {
      const f = this.flight;
      f.t += dt / f.dur;
      const k = easeInOut(Math.min(1, f.t));
      c.position.lerpVectors(f.from.p, f.to.p, k);
      c.quaternion.slerpQuaternions(f.from.q, f.to.q, k);
      if (f.to.t) this.orbit.target.lerpVectors(f.from.t, f.to.t, k);
      if (f.t >= 1) {
        this.flight = null;
        c.rotation.setFromQuaternion(c.quaternion, 'YXZ');
        c.rotation.z = 0;
        f.res();
      }
      return;
    }
    if (this.mode === 'orbit') { this.orbit.update(); return; }
    if (this.mode !== 'walk') return;

    const k = this.keys;
    let f = 0, r = 0;
    if (k.KeyW || k.ArrowUp) f += 1;
    if (k.KeyS || k.ArrowDown) f -= 1;
    if (k.KeyD || k.ArrowRight) r += 1;
    if (k.KeyA || k.ArrowLeft) r -= 1;
    if (k.KeyQ) this.look(1.6 * dt, 0);
    if (k.KeyE) this.look(-1.6 * dt, 0);
    if (this.joy.active) { f += -this.joy.y; r += this.joy.x; }
    const L = Math.hypot(f, r);
    if (L > 1) { f /= L; r /= L; }
    if (L > 0.01) {
      const speed = (k.ShiftLeft || k.ShiftRight || Math.hypot(this.joy.x, this.joy.y) > 0.95) ? RUN : WALK;
      const yaw = c.rotation.y;
      const fx = -Math.sin(yaw), fz = -Math.cos(yaw);
      const rx = Math.cos(yaw), rz = -Math.sin(yaw);
      const to = [c.position.x + (fx * f + rx * r) * speed * dt, c.position.z + (fz * f + rz * r) * speed * dt];
      const p = this.collide && this.grid ? moveWithCollision(this.grid, [c.position.x, c.position.z], to) : to;
      c.position.x = p[0]; c.position.z = p[1];
    }
    c.position.y = this.floorY + EYE;
  }
}
