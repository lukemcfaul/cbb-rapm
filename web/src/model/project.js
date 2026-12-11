/* Projection model, a faithful port of the legacy app.js / src/hoops/project.py:
 *   each player's minutes = season MPG, scaled so the active rotation fills 200 (cap 40);
 *   team O = Σ ORAPM·min/40, D = Σ DRAPM·min/40;
 *   pts/100 = level ± HCA(home team)/2 + O_own − D_opp;  possessions = pace_h·pace_a / league pace.
 * HCA is the home team's own edge (meta.hca_team, per-100 from the multi-season
 * game-score fit), falling back to the league value, then the stint-fit hca. */
import { getAdj, projModel } from './edits.js';

/* the home team's home-court term in per-100 units (mirrors hoops.sim.game_projection) */
export function hcaFor(C, k, homeId) {
  const t = C.meta.hca_team && C.meta.hca_team[homeId];
  return t ?? C.meta.hca100 ?? k.hca;
}

/* scale season minutes so active players fill 200; locked minutes stay put (cap 40 each) */
export function allocate(rows) {
  const TEAM = 200, CAP = 40;
  rows.forEach(r => { r.min = 0; });
  const act = rows.filter(r => r.status === 'in');
  let left = TEAM;
  act.filter(r => r.locked != null).forEach(r => { r.min = Math.min(Math.max(r.locked, 0), CAP); left -= r.min; });
  let free = act.filter(r => r.locked == null && r.mpg > 0);
  while (free.length && left > 1e-6) {
    const tot = free.reduce((a, r) => a + r.mpg, 0);
    const capped = free.filter(r => r.mpg / tot * left >= CAP - 1e-9);
    if (!capped.length) { free.forEach(r => { r.min = r.mpg / tot * left; }); break; }
    capped.forEach(r => { r.min = CAP; left -= CAP; });
    free = free.filter(r => !capped.includes(r));
  }
  return rows;
}

export function rotation(C, tid) {
  const t = C.tById.get(tid);
  if (!t) return [];
  const a = getAdj(C, tid);
  return allocate(t.roster.map(([id, mpg, gp, missed]) => {
    // everyone starts IN at their season average; OUT only when the user says so
    const st = a.st[id] || 'in';
    return { id, p: C.byId.get(id), mpg, gp, missed, status: st,
             edited: id in a.st || id in a.min, locked: id in a.min ? a.min[id] : null };
  }));
}

export function strength(C, tid) {
  const m = projModel(C);
  const ck = `s:${tid}:${m}`;
  if (C.cache.has(ck)) return C.cache.get(ck);
  const t = C.tById.get(tid);
  let out;
  if (!t) {
    const k = C.meta.consts[m] || C.meta.consts.ridge;
    out = { O: 5 * k.nd1_o, D: 5 * k.nd1_d, pace: C.lgPace, nonD1: true, total: 200 };
  } else {
    const rot = rotation(C, tid);
    let O = 0, D = 0, total = 0;
    rot.forEach(r => {
      if (!r.min || !r.p) return;
      O += (r.p[`o_${m}`] || 0) * r.min / 40;
      D += (r.p[`d_${m}`] || 0) * r.min / 40;
      total += r.min;
    });
    out = { O, D, net: O + D, pace: t.pace || C.lgPace, total, rot };
  }
  C.cache.set(ck, out);
  return out;
}

export function normCdf(z) { // Abramowitz–Stegun 7.1.26
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z / 2);
  return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

export function project(C, g) {
  const m = projModel(C);
  const k = C.meta.consts[m] || C.meta.consts.ridge;
  const H = strength(C, g.home), A = strength(C, g.away);
  if (H.nonD1 && A.nonD1) return null;
  const bump = g.neutral ? 0 : hcaFor(C, k, g.home) / 2;
  const h100 = k.level + bump + H.O - A.D;
  const a100 = k.level - bump + A.O - H.D;
  const poss = H.pace * A.pace / C.lgPace;
  const hs = h100 * poss / 100, as = a100 * poss / 100;
  return { hs, as, margin: hs - as, poss, wpHome: normCdf((hs - as) / C.meta.sd), H, A };
}

/* projected margin with explicit minutes (used for completed games' box scores) */
export function projectWithMinutes(C, g, minsHome, minsAway) {
  const m = projModel(C), k = C.meta.consts[m] || C.meta.consts.ridge;
  const side = (tid, mins) => {
    if (!C.tById.get(tid) || !mins) return { O: 5 * k.nd1_o, D: 5 * k.nd1_d, pace: C.lgPace };
    const tot = mins.reduce((a, r) => a + r[1], 0) || 200;
    let O = 0, D = 0;
    mins.forEach(([id, mn]) => { const p = C.byId.get(id); if (p) { O += (p[`o_${m}`] || 0) * mn / tot * 5; D += (p[`d_${m}`] || 0) * mn / tot * 5; } });
    return { O, D, pace: C.tById.get(tid).pace || C.lgPace };
  };
  const H = side(g.home, minsHome), A = side(g.away, minsAway);
  const bump = g.neutral ? 0 : hcaFor(C, k, g.home) / 2;
  const poss = H.pace * A.pace / C.lgPace;
  const hs = (k.level + bump + H.O - A.D) * poss / 100, as = (k.level - bump + A.O - H.D) * poss / 100;
  return { hs, as, margin: hs - as, wpHome: normCdf((hs - as) / C.meta.sd) };
}

/* expected wins added over remaining scheduled games, per team */
export function expectedWins(C) {
  const ck = `xw:${projModel(C)}`;
  if (C.cache.has(ck)) return C.cache.get(ck);
  const xw = new Map(), left = new Map();
  C.G.forEach(g => {
    if (g.state !== 'S') return;
    const pr = project(C, g);
    if (!pr) return;
    [[g.home, pr.wpHome], [g.away, 1 - pr.wpHome]].forEach(([t, p]) => {
      if (!C.tById.get(t)) return;
      xw.set(t, (xw.get(t) || 0) + p); left.set(t, (left.get(t) || 0) + 1);
    });
  });
  const out = { xw, left };
  C.cache.set(ck, out);
  return out;
}
