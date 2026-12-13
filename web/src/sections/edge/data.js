/* Model Edge — the sister site's nightly picks, read at runtime.
 *
 * Floor Time and Model Edge are both published on lukemcfaul.github.io, so the
 * three files below are SAME-ORIGIN absolute paths in production — no CORS, no
 * build-time coupling, nothing for the pipeline to generate. They are fetched
 * with cache: "no-store" because the ledger is rewritten nightly.
 *
 * On a local dev server there is no /model-edge, so every fetch 404s. That is a
 * normal, expected state: each of the three requests is independent and every
 * consumer degrades to a designed placeholder. Append ?mock=1 to the URL to
 * render the populated layout against the sample data at the bottom of this
 * file (clearly flagged in the UI so it can't be mistaken for the real tally).
 */
import { useEffect, useState } from 'react';

export const SITE = 'https://lukemcfaul.github.io/model-edge/';
const LEDGER = '/model-edge/data/ledger.json';
const INDEX = '/model-edge/data/index.json';
const DAY = d => `/model-edge/data/days/${encodeURIComponent(d)}.json`;

export const MOCK = /[?&]mock=1(&|$)/.test(location.href);

/* ------------------------------------------------------------------ fetch */

async function json(path) {
  const r = await fetch(path, { cache: 'no-store' });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

/* One request per file per page load, shared by the page and the teaser. */
const inflight = {};
function get(path) {
  if (!inflight[path]) {
    inflight[path] = json(path);
    inflight[path].catch(() => {});   // keep late consumers from logging unhandled
  }
  return inflight[path];
}

const ok = v => ({ state: 'ok', data: v, error: null });
const bad = e => ({ state: 'err', data: null, error: e });
const PENDING = { state: 'loading', data: null, error: null };

/* { ledger, index, day } — each resolves on its own; one 404 never blocks the
 * other two. `day` is the newest file listed by index.json. */
export function useModelEdge() {
  const [st, setSt] = useState(() => (MOCK
    ? { ledger: ok(MOCK_LEDGER), index: ok({ days: [MOCK_DAY.date] }), day: ok(MOCK_DAY) }
    : { ledger: PENDING, index: PENDING, day: PENDING }));

  useEffect(() => {
    if (MOCK) return;
    let live = true;
    const put = (k, v) => { if (live) setSt(s => ({ ...s, [k]: v })); };

    get(LEDGER).then(d => put('ledger', ok(d)), e => put('ledger', bad(e)));
    get(INDEX).then(
      d => {
        put('index', ok(d));
        const newest = (d && Array.isArray(d.days) ? d.days : [])[0];
        if (!newest) return put('day', ok(null));
        get(DAY(newest)).then(x => put('day', ok(x)), e => put('day', bad(e)));
      },
      e => { put('index', bad(e)); put('day', bad(e)); });

    return () => { live = false; };
  }, []);

  return st;
}

/* ----------------------------------------------------------- derivations */

const num = x => (typeof x === 'number' && isFinite(x) ? x : 0);

/* tolerant of {wins,losses,pushes} or {w,l,p} */
export function record(r) {
  if (!r || typeof r !== 'object') return null;
  const w = num(r.wins ?? r.w), l = num(r.losses ?? r.l), p = num(r.pushes ?? r.p);
  const units = num(r.units);
  const graded = w + l + p;
  return {
    w, l, p, units, graded,
    winPct: w + l > 0 ? w / (w + l) : null,
    /* units are staked 1 per bet, so units/bets is the return on risk */
    roi: graded > 0 ? units / graded : null,
  };
}

export const bets = led => (led && Array.isArray(led.bets) ? led.bets : []);

export const graded = led => bets(led)
  .filter(b => b && b.result && b.result !== 'pending')
  .slice()
  .sort((a, b) => String(b.date || '').localeCompare(String(a.date || '')));

export const seasons = led => Object.entries((led && led.by_season) || {})
  .map(([k, v]) => ({ season: k, rec: record(v) }))
  .filter(r => r.rec)
  .sort((a, b) => b.season.localeCompare(a.season));

/* ------------------------------------------------------------ formatting */

export const recStr = r => (r && r.graded ? `${r.w}–${r.l}${r.p ? `–${r.p}` : ''}` : '0–0');
export const units = x => (x == null ? '—' : `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(x).toFixed(2)}u`);
export const pct1 = x => (x == null ? '—' : `${(x * 100).toFixed(1)}%`);
export const roiStr = x => (x == null ? '—' : `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(x * 100).toFixed(1)}%`);
export const edgeStr = x => (typeof x === 'number' && isFinite(x) ? `${Math.abs(x).toFixed(1)} pts` : '—');

/* The source publishes tips in Eastern; print them that way so the label is
 * unambiguous no matter where the reader sits. */
export function tipET(iso) {
  const d = new Date(iso);
  if (isNaN(d)) return '';
  return `${d.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit', timeZone: 'America/New_York' })} ET`;
}

/* "Creighton −1.5" / "pick’em", from the home-team line */
export function lineStr(b) {
  const x = b && b.line_home;
  if (typeof x !== 'number' || !isFinite(x)) return '—';
  const home = (b.home && b.home.name) || 'Home';
  if (x === 0) return 'pick’em';
  return `${home} ${x < 0 ? '−' : '+'}${Math.abs(x).toFixed(1)}`;
}

export const matchup = b => `${(b.away && b.away.name) || '—'} at ${(b.home && b.home.name) || '—'}`;

export const INJURY_MODE = {
  proxy_only: 'minutes-proxy injuries only',
  report: 'beat-report injuries',
  off: 'injuries not modeled',
};

/* ------------------------------------------------------------- mock data */
/* Only reachable behind ?mock=1, and the UI prints a warning banner when it is.
 * Shapes mirror the real files exactly. */

export const MOCK_LEDGER = {
  record: { wins: 14, losses: 10, pushes: 1, units: 2.73 },
  by_season: {
    2027: { wins: 9, losses: 5, pushes: 1, units: 3.41 },
    2026: { wins: 5, losses: 5, pushes: 0, units: -0.68 },
  },
  bets: [
    { date: '2026-12-11', game_id: 1, side_label: 'Gonzaga +1.5', line_home: -1.5, edge: -6.45, final_home: 71, final_away: 78, result: 'win', units: 0.91 },
    { date: '2026-12-11', game_id: 2, side_label: 'Purdue −6.5', line_home: -6.5, edge: 4.2, final_home: 80, final_away: 66, result: 'win', units: 0.91 },
    { date: '2026-12-10', game_id: 3, side_label: 'Iowa St +3.5', line_home: 3.5, edge: 3.8, final_home: 68, final_away: 63, result: 'loss', units: -1 },
    { date: '2026-12-09', game_id: 4, side_label: 'Houston −9.5', line_home: -9.5, edge: 5.1, final_home: 77, final_away: 67, result: 'push', units: 0 },
    { date: '2026-12-08', game_id: 5, side_label: 'Santa Clara +4.5', line_home: -4.5, edge: -4.7, final_home: 70, final_away: 72, result: 'win', units: 0.91 },
    { date: '2026-12-07', game_id: 6, side_label: 'Murray St −2.5', line_home: -2.5, edge: 3.2, final_home: 61, final_away: 60, result: 'loss', units: -1 },
    { date: '2026-12-13', game_id: 7, side_label: 'Duke −4.5', line_home: -4.5, edge: 3.6, result: 'pending', units: 0 },
  ],
};

export const MOCK_DAY = {
  date: '2026-12-12',
  injury_mode: 'proxy_only',
  slate_size: 102,
  candidates: 4,
  bets: [
    {
      tip_et: '2026-12-12T22:00:00-05:00', line_home: -1.5, edge: -6.45,
      side_label: 'Gonzaga +1.5',
      away: { name: 'Gonzaga', conf: 'Pac-12' }, home: { name: 'Creighton', conf: 'Big East' },
      injuries: [],
    },
    {
      tip_et: '2026-12-12T23:59:00-05:00', line_home: -4.5, edge: -4.7,
      side_label: 'Santa Clara +4.5',
      away: { name: 'Santa Clara', conf: 'WCC' }, home: { name: 'Murray St', conf: 'MVC' },
      injuries: [{ player: 'Sash Gavalyugov' }, { player: 'Fedor Zugic' }],
    },
  ],
  near_misses: [{ game_id: 9 }, { game_id: 10 }],
};
