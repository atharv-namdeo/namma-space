// Stage 2 navigation: walk (virtual dual joysticks on desktop & mobile,
// mouse/touch drag-to-look, WASD/arrows, Shift run, HTML5 Gamepad controller,
// eye height stuck to the floor, navgrid collision with wall sliding), orbit,
// and smooth camera flights between viewpoints.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PointerLockControls } from 'three/addons/controls/PointerLockControls.js';
import { moveWithCollision } from './navgrid.js';
import { clamp, easeInOut, isTouch, store } from './util.js';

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
    this.joyLook = { x: 0, y: 0, active: false };
    this.joyHud = store.get('joyHud', true);
    this.flight = null;
    this.floorY = 0;
    this.grid = null;                     // composite grid used for collision
    this.collide = true;
    this.bindKeys();
    this.bindJoysticks();
  }

  bindKeys() {
    addEventListener('keydown', e => {
      if (e.target && /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
      this.keys[e.code] = true;
    });
    addEventListener('keyup', e => { this.keys[e.code] = false; });
    addEventListener('blur', () => { this.keys = Object.create(null); });
  }

  bindSingleStick(el, stateObj) {
    const knob = el?.querySelector('i');
    if (!el || !knob) return;
    let pid = null, c0 = null;
    const R = 44;
    el.addEventListener('pointerdown', e => {
      pid = e.pointerId;
      try { el.setPointerCapture(e.pointerId); } catch { /* ignore */ }
      const r = el.getBoundingClientRect();
      c0 = [r.left + r.width / 2, r.top + r.height / 2];
      stateObj.active = true;
      el.classList.add('active');
      move(e);
      e.preventDefault();
      e.stopPropagation();
    });
    const move = e => {
      if (e.pointerId !== pid) return;
      let dx = e.clientX - c0[0], dy = e.clientY - c0[1];
      const L = Math.hypot(dx, dy);
      if (L > R) { dx *= R / L; dy *= R / L; }
      knob.style.transform = `translate(${dx}px,${dy}px)`;
      stateObj.x = dx / R;
      stateObj.y = dy / R;
    };
    el.addEventListener('pointermove', move);
    const end = e => {
      if (e.pointerId !== pid) return;
      pid = null;
      stateObj.x = 0; stateObj.y = 0; stateObj.active = false;
      el.classList.remove('active');
      knob.style.transform = '';
    };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
    el.addEventListener('lostpointercapture', end);
  }

  // Dual virtual joysticks (left = move, right = look) + drag on canvas to look
  bindJoysticks() {
    this.bindSingleStick(document.getElementById('joystick'), this.joy);
    this.bindSingleStick(document.getElementById('joystickLook'), this.joyLook);

    // Drag-to-look on the canvas when walking (works with mouse AND touch!)
    let lid = null, last = null, moved = 0;
    this.dom.addEventListener('pointerdown', e => {
      if (this.mode !== 'walk' || this.lock.isLocked) return;
      if (e.button !== undefined && e.button !== 0) return;
      lid = e.pointerId;
      last = [e.clientX, e.clientY];
      moved = 0;
    });
    this.dom.addEventListener('pointermove', e => {
      if (e.pointerId !== lid || this.mode !== 'walk' || this.lock.isLocked) return;
      const dx = e.clientX - last[0], dy = e.clientY - last[1];
      last = [e.clientX, e.clientY];
      moved += Math.abs(dx) + Math.abs(dy);
      this.look(-dx * 0.0045, -dy * 0.0045);
    });
    const lend = e => {
      if (e.pointerId === lid) {
        lid = null;
        this.lastDragMoved = moved;
      }
    };
    this.dom.addEventListener('pointerup', lend);
    this.dom.addEventListener('pointercancel', lend);
  }

  setJoyHud(on) {
    this.joyHud = !!on;
    store.set('joyHud', this.joyHud);
    this.syncJoystickVisibility();
  }

  syncJoystickVisibility() {
    const show = this.mode === 'walk' && (this.joyHud || isTouch());
    const jMove = document.getElementById('joystick');
    const jLook = document.getElementById('joystickLook');
    if (jMove) jMove.hidden = !show;
    if (jLook) jLook.hidden = !show;
    document.body.classList.toggle('joy-on', show);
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
    this.syncJoystickVisibility();
  }

  getEyeHeight() {
    const room = this.app.room;
    if (!room) return EYE;
    const json = room.rec.json || {};
    if (json.metric) return EYE;
    const spY = json.spawn?.position?.[1];
    if (spY && spY > 0.05 && spY < 1.3) return spY;
    const camH = json.alignment?.cameraHeight;
    if (camH && camH > 0.05 && camH < 1.3) return camH;
    return EYE;
  }

  // place the walker; yaw: 0 looks down -Z (three.js convention)
  placeWalker(x, z, yaw = this.camera.rotation.y, pitch = 0) {
    this.camera.position.set(x, this.floorY + this.getEyeHeight(), z);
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

  pollGamepad() {
    if (!navigator.getGamepads) return { mx: 0, my: 0, lx: 0, ly: 0, sprint: false };
    const pads = navigator.getGamepads();
    for (const p of pads) {
      if (!p || !p.connected) continue;
      const dz = v => (Math.abs(v) > 0.14 ? v : 0);
      const mx = dz(p.axes[0] || 0);
      const my = dz(p.axes[1] || 0);
      const lx = dz(p.axes[2] || 0);
      const ly = dz(p.axes[3] || 0);
      const sprint = !!(p.buttons?.[0]?.pressed || p.buttons?.[10]?.pressed || p.buttons?.[7]?.pressed);
      if (mx || my || lx || ly) return { mx, my, lx, ly, sprint };
    }
    return { mx: 0, my: 0, lx: 0, ly: 0, sprint: false };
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
    const gp = this.pollGamepad();

    // Right virtual joystick + Q/E + Gamepad right stick -> Look (yaw & pitch)
    if (k.KeyQ) this.look(1.6 * dt, 0);
    if (k.KeyE) this.look(-1.6 * dt, 0);
    if (this.joyLook.active) {
      this.look(-this.joyLook.x * 2.1 * dt, -this.joyLook.y * 1.5 * dt);
    }
    if (gp.lx || gp.ly) {
      this.look(-gp.lx * 2.2 * dt, -gp.ly * 1.6 * dt);
    }

    // Left virtual joystick + WASD/Arrows + Gamepad left stick -> Move
    let f = 0, r = 0;
    if (k.KeyW || k.ArrowUp) f += 1;
    if (k.KeyS || k.ArrowDown) f -= 1;
    if (k.KeyD || k.ArrowRight) r += 1;
    if (k.KeyA || k.ArrowLeft) r -= 1;
    if (this.joy.active) { f += -this.joy.y; r += this.joy.x; }
    if (gp.mx || gp.my) { f += -gp.my; r += gp.mx; }

    const L = Math.hypot(f, r);
    if (L > 1) { f /= L; r /= L; }
    if (L > 0.01) {
      const eyeH = this.getEyeHeight();
      const speedScale = Math.min(1.0, eyeH / EYE);
      const joyMag = Math.hypot(this.joy.x, this.joy.y);
      const baseSpeed = (k.ShiftLeft || k.ShiftRight || joyMag > 0.88 || gp.sprint) ? RUN : WALK;
      const speed = baseSpeed * Math.max(0.3, speedScale);
      const yaw = c.rotation.y;
      const fx = -Math.sin(yaw), fz = -Math.cos(yaw);
      const rx = Math.cos(yaw), rz = -Math.sin(yaw);
      const to = [c.position.x + (fx * f + rx * r) * speed * dt, c.position.z + (fz * f + rz * r) * speed * dt];
      const p = this.collide && this.grid ? moveWithCollision(this.grid, [c.position.x, c.position.z], to) : to;
      c.position.x = p[0]; c.position.z = p[1];
    }
    c.position.y = this.floorY + this.getEyeHeight();
  }
}
