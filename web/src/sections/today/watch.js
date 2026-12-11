/* Watchability scoring + lede composition for the Daily brief.
 * Pure functions (no React) so the logic is testable on its own.
 *
 * Watch score (0–100) = 35·closeness + 30·quality + 25·rankings + 10·stakes:
 *   closeness = 1 − |projected margin| / 18, floored at 0
 *   quality   = (netH + netA + 10) / 100, clamped to [0,1]  (team net ratings, pts/100;
 *               two top-ten-grade teams ≈ 1, an average pairing ≈ 0.1)
 *   rankings  = AP ranks via (26 − rank)/25 per team, blended 70/30 toward the
 *               better-ranked side (one marquee team is still a draw; 0 unranked)
 *   stakes    = conference games where both sides hold live sim title/top-4 odds:
 *               min(1, 2·√(pH·pA)), p = max(pTitle, 0.6·pTop4); 0 without sim data
 */
import { project } from '../../model/project.js';
import { teamName, f1, pct, dayLong } from '../../lib/format.js';

const clamp01 = x => Math.min(1, Math.max(0, x));
/* strength() omits .net for non-D1 sides; O+D is the same quantity there */
const netOf = S => (S.net != null ? S.net : S.O + S.D);

export const shiftDay = (d, n) => {
  const t = new Date(d + 'T12:00:00');
  t.setDate(t.getDate() + n);
  return t.toLocaleDateString('en-CA');
};

/* "#3 Texas at #8 LSU" (away first; "vs" on neutral floors) */
export function matchupText(C, g) {
  const nm = id => {
    const t = C.tById.get(id);
    return (t && t.ap ? `#${t.ap} ` : '') + teamName(C, id);
  };
  return `${nm(g.away)} ${g.neutral ? 'vs' : 'at'} ${nm(g.home)}`;
}

/* win prob as text; a near-lock prints ">99%", never a false "100%" */
export const pctW = p => (p > 0.99 ? '>99%' : p < 0.01 ? '<1%' : pct(p));

/* "LSU 72% · by 6.5" — the model's favorite, its win prob and margin */
export function favLine(C, g, pr) {
  const homeFav = pr.margin >= 0;
  const p = homeFav ? pr.wpHome : 1 - pr.wpHome;
  return `${teamName(C, homeFav ? g.home : g.away)} ${pctW(p)} · by ${f1(Math.abs(pr.margin))}`;
}

/* betting line as "Team −3.5" from the home-margin spread */
export function lineText(C, g) {
  if (g.line == null) return '';
  return g.line === 0 ? 'pick’em' : `${teamName(C, g.line > 0 ? g.home : g.away)} −${Math.abs(g.line).toFixed(1)}`;
}

/* one "why watch" tag, from the strongest ingredient */
function why(e) {
  const { pr, h, a } = e;
  const hAp = h && h.ap, aAp = a && a.ap;
  const dog = pr.wpHome < 0.5 ? h : a;
  const fav = pr.wpHome < 0.5 ? a : h;
  const dogWp = Math.min(pr.wpHome, 1 - pr.wpHome);
  if (hAp && aAp && hAp <= 10 && aAp <= 10) return 'Top-10 clash';
  if (fav && fav.ap && dog && !dog.ap && dogWp >= 0.3) return 'Upset alert';
  if (e.stakes >= 0.35 && h && h.conf) return `${h.conf} title stakes`;
  if (Math.abs(pr.margin) <= 3) return 'Projected one-possession game';
  if (hAp && aAp) return 'Top-25 matchup';
  if (e.qual >= 0.75) return 'Heavyweight matchup';
  const r = hAp ? h : aAp ? a : null;
  if (r) return `#${r.ap} ${r.short} in action`;
  if (Math.abs(pr.margin) < 10) return 'Projected single-digit game';
  return 'Best of the rest';
}

/* rank a day's scheduled games by watchability; simRows (parsed sim.teams) optional */
export function scoreSlate(C, games, simRows) {
  const simById = simRows ? new Map(simRows.map(r => [r.id, r])) : null;
  const out = [];
  games.forEach(g => {
    const pr = project(C, g); // null when both sides are non-D1
    if (!pr) return;
    const h = C.tById.get(g.home), a = C.tById.get(g.away);
    const close = Math.max(0, 1 - Math.abs(pr.margin) / 18);
    const qual = clamp01((netOf(pr.H) + netOf(pr.A) + 10) / 100);
    const rk = t => (t && t.ap ? (26 - t.ap) / 25 : 0);
    const rankv = 0.7 * Math.max(rk(h), rk(a)) + 0.3 * Math.min(rk(h), rk(a));
    let stakes = 0;
    if (g.conf && simById) {
      const live = r => (r ? Math.max(r.pTitle || 0, 0.6 * (r.pTop4 || 0)) : 0);
      const ph = live(simById.get(g.home)), pa = live(simById.get(g.away));
      if (ph > 0.02 && pa > 0.02) stakes = clamp01(2 * Math.sqrt(ph * pa));
    }
    const e = { g, pr, h, a, close, qual, rankv, stakes,
                score: 35 * close + 30 * qual + 25 * rankv + 10 * stakes };
    e.why = why(e);
    out.push(e);
  });
  return out.sort((x, y) => y.score - x.score || x.g.id - y.g.id);
}

/* the hero's one-line summary; every clause degrades to nothing when its data
 * is missing (no slate, no brief, unknown players) */
export function buildLede(C, { today, slateDay, slate, best, brief }) {
  const parts = [];
  if (slate.length && slateDay) {
    const dayWord = slateDay === today ? 'tonight'
      : slateDay === shiftDay(today, 1) ? 'tomorrow'
      : `on ${dayLong(slateDay)}`;
    let s = `${slate.length} game${slate.length === 1 ? '' : 's'} ${dayWord}`;
    if (best) s += ` — headlined by ${matchupText(C, best.g)}`;
    parts.push(s + '.');
  } else {
    parts.push('No games left on the schedule.');
  }
  if (brief && brief.meta) {
    const when = brief.meta.day === shiftDay(today, -1) ? 'Last night' : `On ${dayLong(brief.meta.day)}`;
    const s = (brief.surprises || [])[0];
    const p = (brief.performances || [])[0];
    if (s) {
      const hw = s.hs > s.as;
      const wName = teamName(C, hw ? s.home : s.away);
      const lName = teamName(C, hw ? s.away : s.home);
      const sc = `${Math.max(s.hs, s.as)}–${Math.min(s.hs, s.as)}`;
      if (s.upset) parts.push(`${when}, ${wName} stunned ${lName} ${sc}.`);
      else if (Math.abs(s.actual) < Math.abs(s.proj)) parts.push(`${when}, ${wName} survived a scare from ${lName}, ${sc}.`);
      else parts.push(`${when}, ${wName} rolled past ${lName} ${sc} — ${f1(s.shock)} points clear of the model's call.`);
    } else if (p) {
      const pl = C.byId.get(p.id);
      if (pl) parts.push(`${when}, ${pl.name} poured in ${p.pts} for ${teamName(C, p.team_id)}.`);
    }
  }
  return parts.join(' ');
}
