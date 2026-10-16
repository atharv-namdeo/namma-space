// Category icons as 24x24 SVG paths, usable in HTML (inline <svg>) and in
// canvas sprites (Path2D). Unknown categories fall back to a map pin.

const P = {
  furniture: 'M6 3h12v8H6zM5 11h14v3H5zM6 14v7M18 14v7M8 14v4h8v-4',
  chair: 'M7 3h10v9H7zM5 12h14v3H5zM6 15v6M18 15v6',
  electronics: 'M4 5h16v10H4zM2 18h20M9 15v3h6v-3',
  light: 'M9 18h6M10 21h4M12 3a6 6 0 0 0-3.5 10.9V16h7v-2.1A6 6 0 0 0 12 3z',
  fixture: 'M12 10a2 2 0 1 0 0 .1M12 3v5M12 12l-7 5M12 12l7 5M12 3h0',
  door: 'M6 21V3h12v18M3 21h18M14 12h1',
  window: 'M4 4h16v16H4zM12 4v16M4 12h16',
  plumbing: 'M12 3s6 7 6 11a6 6 0 0 1-12 0c0-4 6-11 6-11z',
  electrical: 'M13 2L5 14h6l-1 8 8-12h-6z',
  storage: 'M3 7l9-4 9 4v10l-9 4-9-4zM3 7l9 4 9-4M12 11v10',
  bag: 'M6 8h12l1 13H5zM9 8V6a3 3 0 0 1 6 0v2',
  robot: 'M6 8h12v9H6zM12 4v4M9 12h.01M15 12h.01M4 12v3M20 12v3M8 20h2M14 20h2',
  room: 'M3 21V5l9-3 9 3v16zM9 21v-6h6v6',
  pin: 'M12 22s7-7.6 7-13a7 7 0 0 0-14 0c0 5.4 7 13 7 13zM12 11.5a2.5 2.5 0 1 0 0-5 2.5 2.5 0 0 0 0 5z',
};

const ALIAS = {
  table: 'furniture', desk: 'furniture', workbench: 'furniture', sofa: 'furniture', shelf: 'storage', cabinet: 'storage',
  box: 'storage', laptop: 'electronics', monitor: 'electronics', computer: 'electronics', screen: 'electronics', tv: 'electronics',
  lamp: 'light', lighting: 'light', fan: 'fixture', sink: 'plumbing', basin: 'plumbing', tap: 'plumbing', socket: 'electrical',
  switch: 'electrical', outlet: 'electrical', backpack: 'bag', suitcase: 'bag', rover: 'robot', appliance: 'electronics',
};

export const COLORS = {
  furniture: '#b48bff', chair: '#b48bff', electronics: '#49c9ff', light: '#ffd166', fixture: '#ffd166', door: '#53d7a0',
  window: '#ffb454', plumbing: '#5fb3ff', electrical: '#ff8f5a', storage: '#d2a679', bag: '#e58ad8', robot: '#7cf0d0',
  room: '#49c9ff', pin: '#9fb2c8',
};

export function iconKey(category, label = '') {
  const c = (category || '').toLowerCase();
  if (P[c]) return c;
  if (ALIAS[c]) return ALIAS[c];
  for (const w of (label || '').toLowerCase().split(/\s+/).reverse()) {
    if (P[w]) return w;
    if (ALIAS[w]) return ALIAS[w];
  }
  return 'pin';
}

export const iconPath = key => P[key] || P.pin;
export const iconColor = key => COLORS[key] || COLORS.pin;

export function iconSVG(key, size = 16) {
  return `<svg class="ico" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${iconPath(key)}"/></svg>`;
}

// canvas texture image for 3D sprites (VR-visible markers)
const cache = new Map();
export function iconCanvas(key, state = '') {
  const id = key + '|' + state;
  if (cache.has(id)) return cache.get(id);
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  const col = state === 'on' ? '#ffe27a' : iconColor(key);
  g.beginPath(); g.arc(64, 64, 56, 0, Math.PI * 2);
  g.fillStyle = 'rgba(8,12,20,0.88)'; g.fill();
  g.lineWidth = 8; g.strokeStyle = col; g.stroke();
  if (state === 'on') { g.shadowColor = col; g.shadowBlur = 24; g.stroke(); g.shadowBlur = 0; }
  g.save(); g.translate(28, 28); g.scale(3, 3);
  g.strokeStyle = col; g.lineWidth = 2; g.lineCap = 'round'; g.lineJoin = 'round';
  g.stroke(new Path2D(iconPath(key)));
  g.restore();
  cache.set(id, c);
  return c;
}
