// Small DOM / storage helpers shared by every module.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function h(html) {
  const t = document.createElement('template');
  t.innerHTML = html.trim();
  return t.content.firstElementChild;
}

export function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

export const store = {
  get(k, d = null) { try { const v = localStorage.getItem('ns.' + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem('ns.' + k, JSON.stringify(v)); } catch { /* private mode */ } },
  del(k) { try { localStorage.removeItem('ns.' + k); } catch { /* ignore */ } },
};

let toastTimer = 0;
export function toast(msg, kind = '') {
  const t = $('#toast');
  t.textContent = msg;
  t.className = 'show ' + kind;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.className = ''; }, 4200);
}

export const mb = b => (b / 1048576).toFixed(1) + ' MB';
export const fmtDist = m => (m < 10 ? m.toFixed(1) : Math.round(m)) + ' m';
export function fmtEta(m, speed = 1.3) {
  const s = m / speed;
  return s < 60 ? Math.max(1, Math.round(s)) + ' s' : Math.floor(s / 60) + ' min ' + Math.round(s % 60) + ' s';
}

export const isTouch = () => matchMedia('(pointer: coarse)').matches || 'ontouchstart' in window;
export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const easeInOut = t => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

// tiny event emitter
export class Emitter {
  constructor() { this.l = {}; }
  on(e, f) { (this.l[e] ||= []).push(f); return () => this.off(e, f); }
  off(e, f) { this.l[e] = (this.l[e] || []).filter(x => x !== f); }
  emit(e, ...a) { (this.l[e] || []).forEach(f => f(...a)); }
}
