// Fuzzy search over POIs (and rooms) across every scene in the building.
// Scores each query token against label / category / room / description with
// prefix, substring, subsequence and 1-2 typo tolerance. Every token must match.

const FIELDS = [['label', 3], ['category', 2], ['room', 1.5], ['description', 1]];

const norm = s => (s || '').toString().toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '');
const words = s => norm(s).split(/[^a-z0-9]+/).filter(Boolean);

function editDistance(a, b, max) {
  if (Math.abs(a.length - b.length) > max) return max + 1;
  let prev = Array.from({ length: b.length + 1 }, (_, i) => i);
  let prev2 = null;
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    let rowMin = i;
    for (let j = 1; j <= b.length; j++) {
      let v = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      if (prev2 && i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) v = Math.min(v, prev2[j - 2] + 1);
      cur.push(v); rowMin = Math.min(rowMin, v);
    }
    if (rowMin > max) return max + 1;
    prev2 = prev; prev = cur;
  }
  return prev[b.length];
}

function subsequence(t, s) {
  let k = 0, first = -1, last = -1;
  for (let i = 0; i < s.length && k < t.length; i++) {
    if (s[i] === t[k]) { if (first < 0) first = i; last = i; k++; }
  }
  return k === t.length ? t.length / (last - first + 1) : 0;
}

function tokenScore(t, text, ws) {
  if (!text) return 0;
  if (ws.some(w => w === t)) return 1.2;
  if (ws.some(w => w.startsWith(t))) return 1.0;
  if (text.includes(t)) return 0.8;
  if (t.length >= 4) {
    const max = t.length >= 7 ? 2 : 1;
    let best = max + 1;
    for (const w of ws) {
      best = Math.min(best, editDistance(t, w.slice(0, t.length + max), max));
      if (best === 0) break;
    }
    if (best <= max) return best === 1 ? 0.6 : 0.4;
  }
  if (t.length >= 3) { const s = subsequence(t, text); if (s > 0.5) return 0.35 * s; }
  return 0;
}

export function buildIndex(items) {
  return items.map(item => {
    const f = {};
    for (const [k] of FIELDS) f[k] = { text: norm(item[k]), ws: words(item[k]) };
    return { item, f };
  });
}

export function search(index, query, limit = 25) {
  const toks = words(query);
  if (!toks.length) return [];
  const out = [];
  for (const e of index) {
    let total = 0, ok = true;
    for (const t of toks) {
      let best = 0;
      for (const [k, w] of FIELDS) best = Math.max(best, tokenScore(t, e.f[k].text, e.f[k].ws) * w);
      if (best <= 0) { ok = false; break; }
      total += best;
    }
    if (ok) out.push({ item: e.item, score: total + (e.item.kind === 'space' ? 0.1 : 0) });
  }
  out.sort((a, b) => b.score - a.score);
  return out.slice(0, limit);
}
