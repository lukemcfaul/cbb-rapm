import { load } from './loader.js';
import { localDay } from '../lib/format.js';

/* Season context: players, teams, schedule, odds for one league+season.
 * Mirrors the legacy app's context() so page ports behave identically. */
const CTX = {};

export async function context(INDEX, l, s) {
  const key = `${l}/${s}`;
  if (CTX[key]) return CTX[key];
  const [meta, players, teams, sched, odds] = await Promise.all(
    ['meta', 'players', 'teams', 'schedule'].map(f => load(`${key}/${f}`))
      .concat([s === Math.max(...INDEX.seasons[l]) ? load(`${key}/odds`) : null]));
  if (!meta) throw new Error(`No data for ${key}`);
  meta.profile = meta.profile || {};
  const P = players.rows.map(r => Object.fromEntries(players.cols.map((c, i) => [c, r[i]])));
  const byId = new Map(P.map(p => [p.id, p]));
  const T = teams.teams;
  const tById = new Map(T.map(t => [t.id, t]));
  const G = sched.games.map(r => Object.fromEntries(sched.cols.map((c, i) => [c, r[i]])));
  // betting line as the home margin it implies: finals carry ESPN's listed line, upcoming games the current one
  G.forEach(g => { g.ld = localDay(g.date); const o = odds && odds[g.id]; if (o) { g.odds = o; if (g.state !== 'F') g.line = o.spread; } });
  const C = { l, s, key, meta, P, byId, T, tById, G, others: sched.others, lgPace: teams.lg_pace,
              cache: new Map() };
  P.forEach(p => { p.team = tById.get(p.team_id); });
  CTX[key] = C;
  return C;
}
