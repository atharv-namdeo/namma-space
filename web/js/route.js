// Animated route ribbon drawn on the floor (world frame, so the same line shows
// in the building overview and inside the splat).

import * as THREE from 'three';

const VERT = `
  attribute float dist;
  varying float vDist; varying float vSide;
  attribute float side;
  void main(){ vDist = dist; vSide = side; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`;
const FRAG = `
  uniform float uTime; uniform vec3 uColor; uniform float uOpacity;
  varying float vDist; varying float vSide;
  void main(){
    float s = fract((vDist - uTime * 1.6) / 0.9);
    // chevrons: offset the stripe by |side| so it points along the path
    float chev = fract((vDist - abs(vSide) * 0.35 - uTime * 1.6) / 0.9);
    float a = smoothstep(0.0, 0.08, chev) * (1.0 - smoothstep(0.42, 0.5, chev));
    float edge = smoothstep(1.0, 0.82, abs(vSide));
    vec3 col = mix(uColor * 0.55, vec3(1.0), a * 0.65);
    gl_FragColor = vec4(col, (0.55 + 0.45 * a) * edge * uOpacity);
  }`;

export class RouteLine {
  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'route';
    this.mat = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, transparent: true, depthWrite: false, depthTest: false,
      uniforms: { uTime: { value: 0 }, uColor: { value: new THREE.Color(0x49c9ff) }, uOpacity: { value: 1 } },
      side: THREE.DoubleSide,
    });
    this.mesh = null;
    this.pin = makePin();
    this.pin.visible = false;
    this.group.add(this.pin);
    this.points = null;
  }

  // pts: [[x,z],...], y: floor height
  set(pts, y = 0, width = 0.45) {
    this.clear();
    if (!pts || pts.length < 2) return;
    this.points = pts;
    const pos = [], dist = [], side = [], idx = [];
    let d = 0;
    const hw = width / 2;
    // densify corners a bit so the ribbon bends nicely
    for (let k = 0; k < pts.length; k++) {
      const p = pts[k];
      const a = pts[Math.max(0, k - 1)], b = pts[Math.min(pts.length - 1, k + 1)];
      let tx = b[0] - a[0], tz = b[1] - a[1];
      const L = Math.hypot(tx, tz) || 1; tx /= L; tz /= L;
      let nx = -tz, nz = tx;
      // miter scale at inner corners, clamped
      if (k > 0 && k < pts.length - 1) {
        const ax = p[0] - a[0], az = p[1] - a[1], la = Math.hypot(ax, az) || 1;
        const n1x = -az / la, n1z = ax / la;
        const dot = nx * n1x + nz * n1z;
        const m = 1 / Math.max(0.5, dot);
        nx *= m; nz *= m;
      }
      if (k > 0) d += Math.hypot(p[0] - pts[k - 1][0], p[1] - pts[k - 1][1]);
      pos.push(p[0] + nx * hw, y, p[1] + nz * hw, p[0] - nx * hw, y, p[1] - nz * hw);
      dist.push(d, d); side.push(1, -1);
      if (k > 0) { const i = 2 * k; idx.push(i - 2, i - 1, i, i - 1, i + 1, i); }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('dist', new THREE.Float32BufferAttribute(dist, 1));
    g.setAttribute('side', new THREE.Float32BufferAttribute(side, 1));
    g.setIndex(idx);
    this.mesh = new THREE.Mesh(g, this.mat);
    this.mesh.renderOrder = 20;
    this.mesh.frustumCulled = false;
    this.group.add(this.mesh);
    const last = pts[pts.length - 1];
    this.pin.position.set(last[0], y, last[1]);
    this.pin.visible = true;
    this.length = d;
  }

  clear() {
    if (this.mesh) { this.group.remove(this.mesh); this.mesh.geometry.dispose(); this.mesh = null; }
    this.pin.visible = false;
    this.points = null;
  }

  update(t) {
    this.mat.uniforms.uTime.value = t;
    if (this.pin.visible) this.pin.children[0].position.y = 1.1 + Math.sin(t * 3) * 0.1;
  }
}

function makePin() {
  const g = new THREE.Group();
  const m = new THREE.MeshBasicMaterial({ color: 0x49c9ff, depthTest: false, transparent: true });
  const head = new THREE.Mesh(new THREE.ConeGeometry(0.18, 0.45, 16), m);
  head.rotation.x = Math.PI;
  head.position.y = 1.1;
  head.renderOrder = 21;
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.25, 0.36, 32), m);
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.02;
  ring.renderOrder = 21;
  g.add(head, ring);
  return g;
}
