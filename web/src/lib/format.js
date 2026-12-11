export const LEAGUE_NAME = { w: "Women's", m: "Men's" };
export const SPORT = { w: 'womens-college-basketball', m: 'mens-college-basketball' };

export const sign = x => { const r = Math.round(x * 10) / 10; return (r > 0 ? '+' : r < 0 ? '−' : '') + Math.abs(r).toFixed(1); };
export const fr = x => x == null || !isFinite(x) ? '—' : sign(x);
export const f1 = x => x == null || !isFinite(x) ? '—' : x.toFixed(1);
export const f0 = x => x == null || !isFinite(x) ? '—' : Math.round(x).toString();
export const pct = x => Math.round(x * 100) + '%';
export const cls = x => x == null ? '' : x >= 0 ? 'num-good' : 'num-bad';

export const logo = id => `https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/${id}.png&h=80&w=80`;
export const headshot = (l, id) => `https://a.espncdn.com/combiner/i?img=/i/headshots/${SPORT[l]}/players/full/${id}.png&w=140&h=102`;

export function localDay(iso) { const d = new Date(iso); return isNaN(d) ? '' : d.toLocaleDateString('en-CA'); }
export const todayStr = () => new Date().toLocaleDateString('en-CA');
export const dayLong = d => new Date(d + 'T12:00:00').toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' });
export const dayShort = d => new Date(d + 'T12:00:00').toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
export const timeOf = iso => new Date(iso).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });

/* season 2027 → "2026–27" */
export const label = s => `${s - 1}–${String(s).slice(2)}`;

export const teamName = (C, id, short = true) => { const t = C.tById.get(id); return t ? (short ? t.short : t.name) : (C.others[id] || 'TBD'); };
export const recStr = t => t ? `${t.w}–${t.l}` : '';
export const confOf = t => t && t.conf ? t.conf : '';

/* generic comparator for sortable tables; k is a column key or accessor fn */
export function cmp(k, dir) {
  return (a, b) => {
    const va = typeof k === 'function' ? k(a) : a[k], vb = typeof k === 'function' ? k(b) : b[k];
    if (va == null) return 1;
    if (vb == null) return -1;
    if (typeof va === 'string') return dir === 'asc' ? va.localeCompare(vb) : vb.localeCompare(va);
    return dir === 'asc' ? va - vb : vb - va;
  };
}
