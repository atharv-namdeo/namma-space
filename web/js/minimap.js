// 2D floor-plan minimap shown while inside a room: spaces, doors, POIs, the
// active route and your position/heading. Click to walk to a free spot.

import { polygonBounds } from './navgrid.js';

export class Minimap {
  constructor(app, canvas) {
    this.app = app;
    this.c = canvas;
    this.g = canvas.getContext('2d');
    this.floorId = null;
    canvas.addEventListener('click', e => this.onClick(e));
  }

  fit() {
    const { building } = this.app.data;
    const sp = building.spaces.filter(s => (s.floor ?? building.floors[0].id) === this.floorId);
    let x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
    for (const s of sp) { const b = polygonBounds(s.polygon); x0 = Math.min(x0, b.x0); z0 = Math.min(z0, b.z0); x1 = Math.max(x1, b.x1); z1 = Math.max(z1, b.z1); }
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const W = this.c.clientWidth || 180, H = this.c.clientHeight || 180;
    if (this.c.width !== W * dpr) { this.c.width = W * dpr; this.c.height = H * dpr; }
    const pad = 10;
    const s = Math.min((W - 2 * pad) / (x1 - x0 || 1), (H - 2 * pad) / (z1 - z0 || 1));
    const ox = (W - (x1 - x0) * s) / 2, oz = (H - (z1 - z0) * s) / 2;
    this.tf = { s, dpr, toPx: (x, z) => [(ox + (x - x0) * s) * dpr, (oz + (z - z0) * s) * dpr],
      toWorld: (px, py) => [x0 + (px - ox) / s, z0 + (py - oz) / s] };
    return sp;
  }

  draw() {
    if (!this.floorId) return;
    const sp = this.fit();
    const { g } = this;
    const { toPx, dpr } = this.tf;
    g.clearRect(0, 0, this.c.width, this.c.height);
    const cur = this.app.room?.rec.space?.id;
    for (const s of sp) {
      g.beginPath();
      s.polygon.forEach(([x, z], k) => { const [px, py] = toPx(x, z); k ? g.lineTo(px, py) : g.moveTo(px, py); });
      g.closePath();
      const scanned = s.sceneId && this.app.data.scenes[s.sceneId];
      g.fillStyle = s.id === cur ? 'rgba(73,201,255,.30)' : scanned ? 'rgba(73,201,255,.14)' : 'rgba(138,151,171,.10)';
      g.fill();
      g.lineWidth = 1.2 * dpr;
      g.strokeStyle = scanned ? 'rgba(73,201,255,.8)' : 'rgba(138,151,171,.6)';
      g.stroke();
    }
    g.fillStyle = '#53d7a0';
    for (const d of this.app.data.building.doors) {
      const [px, py] = toPx(d.position[0], d.position[2]);
      g.fillRect(px - 2.5 * dpr, py - 2.5 * dpr, 5 * dpr, 5 * dpr);
    }
    // POIs of the current room
    for (const r of this.app.room?.pois || []) {
      const [px, py] = toPx(r.poi.obj.center[0], r.poi.obj.center[2]);
      g.beginPath(); g.arc(px, py, (this.app.selected?.key === r.poi.key ? 3.5 : 2) * dpr, 0, Math.PI * 2);
      g.fillStyle = this.app.selected?.key === r.poi.key ? '#ffffff' : '#b48bff'; g.fill();
    }
    // route
    const pts = this.app.route?.points;
    if (pts?.length > 1) {
      g.beginPath();
      pts.forEach(([x, z], k) => { const [px, py] = toPx(x, z); k ? g.lineTo(px, py) : g.moveTo(px, py); });
      g.strokeStyle = '#49c9ff'; g.lineWidth = 2.5 * dpr; g.setLineDash([5 * dpr, 4 * dpr]); g.stroke(); g.setLineDash([]);
    }
    // you
    const cam = this.app.viewPosition();
    const yaw = this.app.viewYaw();
    const [px, py] = toPx(cam.x, cam.z);
    g.save(); g.translate(px, py); g.rotate(-yaw);
    g.beginPath(); g.moveTo(0, -8 * dpr); g.lineTo(5 * dpr, 6 * dpr); g.lineTo(0, 3 * dpr); g.lineTo(-5 * dpr, 6 * dpr); g.closePath();
    g.fillStyle = '#ff6b73'; g.fill(); g.strokeStyle = '#fff'; g.lineWidth = 1 * dpr; g.stroke();
    g.restore();
  }

  onClick(e) {
    if (!this.tf) return;
    const r = this.c.getBoundingClientRect();
    const [x, z] = this.tf.toWorld(e.clientX - r.left, e.clientY - r.top);
    this.app.minimapClick(x, z);
  }
}
