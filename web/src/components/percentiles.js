/* Position-relative percentiles for the player card, computed in the browser.
 *
 * The exporter (hoops/rates.py, hoops/profile.py) stores only league-wide
 * percentiles: p_<key> is the rank of the shrunk on-floor rate among players
 * with meta.profile.rates.min+ covered box minutes, oriented so 100 is good,
 * and `pro` is the prospect score's percentile among players with 100+ rated
 * minutes. The season payload also carries every player's rate values and
 * position, so the same ranking can be redone here inside one position group
 * — no pipeline change, and the stored league numbers stay the default.
 *
 * Qualification mirrors the exporter exactly: a player is in the pool for a
 * metric precisely when their stored percentile is present (rates.py ranks
 * `pool = sh.where(q & sh.notna())`, so a null percentile means below the
 * minutes floor or no rate at all). Re-using that mask keeps the position
 * pools on the same minutes threshold as the league ones.
 */

/* roster/ratings `position` strings seen in the payloads: G, F, C, PG, SG,
 * SF, PF, NA (plus empty). Hybrids ("G/F", "Guard/Forward") take the first
 * listed slot; anything unrecognized (NA, blank) has no group. */
const POS_MAP = {
  G: 'G', PG: 'G', SG: 'G', GUARD: 'G', POINT: 'G', SHOOTING: 'G',
  F: 'F', SF: 'F', PF: 'F', FORWARD: 'F', WING: 'F',
  C: 'C', CENTER: 'C', CENTRE: 'C',
};

export const GROUPS = ['G', 'F', 'C'];
export const GROUP_LABEL = { G: 'guards', F: 'forwards', C: 'centers' };

/* the player's position group, or null when the position is missing/unknown */
export function posGroup(p) {
  const raw = String((p && p.pos) || '').trim().toUpperCase();
  const first = raw.split(/[^A-Z]+/).filter(Boolean)[0];
  return (first && POS_MAP[first]) || null;
}

const CACHE_KEY = 'pos-pct-pools';

/* Per position group: the sorted qualified values of every metric, plus the
 * number of qualified players in the group. metrics: [{val, pct}] column
 * names (for the prospect score both are 'pro' — its percentile is a
 * monotone transform of the underlying score, so ranking it re-ranks the
 * score). Cached on the season context, so it is built once per season. */
export function posPools(C, metrics) {
  const hit = C.cache.get(CACHE_KEY);
  if (hit) return hit;
  const out = {};
  for (const g of GROUPS) {
    out[g] = { n: 0, cols: {} };
    for (const m of metrics) out[g].cols[m.val] = [];
  }
  for (const p of C.P) {
    const g = posGroup(p);
    if (!g) continue;
    let any = false;
    for (const m of metrics) {
      if (p[m.pct] == null || p[m.val] == null) continue;
      out[g].cols[m.val].push(p[m.val]);
      any = true;
    }
    if (any) out[g].n += 1;
  }
  for (const g of GROUPS) {
    for (const k of Object.keys(out[g].cols)) out[g].cols[k].sort((a, b) => a - b);
  }
  C.cache.set(CACHE_KEY, out);
  return out;
}

/* Percentile of v within a sorted pool, matching pandas
 * rank(pct=True, method="average") — ties take the average rank of their
 * block — and flipping when lower is better, as rates.py does for TOV%. */
export function pctIn(sorted, v, hib) {
  const n = sorted ? sorted.length : 0;
  if (!n || v == null) return null;
  let lo = 0, hi = n;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (sorted[mid] < v) lo = mid + 1; else hi = mid; }
  const less = lo;
  hi = n;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (sorted[mid] <= v) lo = mid + 1; else hi = mid; }
  const rank = less + (lo - less + 1) / 2;
  const pct = (100 * rank) / n;
  return hib === -1 ? 100 - pct : pct;
}

/* Percentile mode, remembered for the session so flipping between players
 * keeps the choice. Default 'all' — the card opens on league-wide numbers. */
const MODE_KEY = 'ft.pct-mode';
let MODE = (() => {
  try { return sessionStorage.getItem(MODE_KEY) === 'pos' ? 'pos' : 'all'; } catch { return 'all'; }
})();

export const pctMode = () => MODE;
export function setPctMode(m) {
  MODE = m === 'pos' ? 'pos' : 'all';
  try { sessionStorage.setItem(MODE_KEY, MODE); } catch { /* private mode */ }
}
