/* Conference hub — picker (URL state ?c=, shareable), strength summary,
 * computed conference standings with sim title odds, a title-race bar list,
 * and an all-conferences overview. Conference records are computed from
 * conference-flagged regular-season finals between league members, matching
 * the sim file's convention (docs/SCHEMAS.md). sim/bracket may be absent
 * (past seasons) — both are tolerated as null. */
import { useEffect, useMemo, useState } from 'react';
import { load } from '../../data/loader.js';
import { strength, expectedWins } from '../../model/project.js';
import { useEdits } from '../../lib/hooks.js';
import { cmp, confOf, f1, fr, recStr, label, LEAGUE_NAME } from '../../lib/format.js';
import { href, go } from '../../router.js';
import { Logo, Rv, Th } from '../../components/ui.jsx';
import './styles-conf.css';

/* probability text: a live 0.4% chance never prints as a dead "0%" */
const pctP = x => x == null ? '—'
  : x >= 0.9995 ? '100%'
  : x > 0.99 ? '>99%'
  : x > 0 && x < 0.005 ? '<1%'
  : Math.round(x * 100) + '%';

/* number + quiet magnitude bar; the number always prints */
const Pb = ({ x }) => x == null ? <span className="muted">—</span> : (
  <span className="cf-pb">
    <span className="v">{pctP(x)}</span>
    <span className="t" aria-hidden="true"><i style={{ width: `${x > 0 ? Math.max(2, x * 100) : 0}%` }} /></span>
  </span>
);

export default function Conferences({ C, route }) {
  const editsV = useEdits();
  const [sim, setSim] = useState({ loading: true, data: null });
  const [bracket, setBracket] = useState(null);
  const [sort, setSort] = useState({ k: 'net', dir: 'desc' });
  const [osort, setOsort] = useState({ k: 'avg', dir: 'desc' });

  useEffect(() => {
    let live = true;
    setSim({ loading: true, data: null });
    setBracket(null);
    load(`${C.l}/${C.s}/sim`).then(d => { if (live) setSim({ loading: false, data: d }); });
    load(`${C.l}/${C.s}/bracket`).then(d => { if (live) setBracket(d); });
    return () => { live = false; };
  }, [C]);

  /* per-conference aggregates for the overview + the default pick */
  const overview = useMemo(() => {
    const by = new Map();
    C.T.forEach(t => {
      const c = confOf(t);
      if (!c) return;
      if (!by.has(c)) by.set(c, []);
      by.get(c).push(t);
    });
    const rows = [...by.entries()].map(([conf, ts]) => {
      const nets = ts.map(t => strength(C, t.id).net);
      const avg = nets.reduce((a, b) => a + b, 0) / ts.length;
      const top = ts[nets.indexOf(Math.max(...nets))];
      return {
        conf, n: ts.length, avg, top, topNet: Math.max(...nets),
        pace: ts.reduce((a, t) => a + (t.pace || 0), 0) / ts.length,
        ranked: ts.filter(t => t.ap).length,
        teams: ts,
      };
    });
    rows.sort(cmp('avg', 'desc')).forEach((r, i) => { r.rk = i + 1; });
    return rows;
  }, [C, editsV]);

  /* selected conference: ?c= URL state; default = strongest by average rating */
  const names = overview.map(r => r.conf);
  const sel = names.includes(route.q.c) ? route.q.c : (overview[0] ? overview[0].conf : '');
  const cur = overview.find(r => r.conf === sel);

  /* sim rows by team id (columnar file → objects); null when no sim exists */
  const simBy = useMemo(() => {
    if (!sim.data) return null;
    const m = new Map();
    sim.data.teams.forEach(a => {
      const r = Object.fromEntries(sim.data.cols.map((c, i) => [c, a[i]]));
      m.set(r.id, r);
    });
    return m;
  }, [sim.data]);

  /* standings: conference W–L computed from conference-flagged regular-season
   * finals where BOTH teams are members (postseason conf tournaments excluded,
   * matching the sim's convention) */
  const standings = useMemo(() => {
    if (!cur) return [];
    const members = new Set(cur.teams.map(t => t.id));
    const rec = new Map(cur.teams.map(t => [t.id, { cw: 0, cl: 0 }]));
    C.G.forEach(g => {
      if (g.state !== 'F' || !g.conf || g.post) return;
      if (!members.has(g.home) || !members.has(g.away)) return;
      const hw = g.hs > g.as;
      rec.get(hw ? g.home : g.away).cw++;
      rec.get(hw ? g.away : g.home).cl++;
    });
    const { xw, left } = expectedWins(C);
    const rows = cur.teams.map(t => {
      const S = strength(C, t.id);
      const r = rec.get(t.id);
      const sr = simBy ? simBy.get(t.id) : null;
      const x = xw.get(t.id) || 0, n = left.get(t.id) || 0;
      return {
        t, name: t.short, cw: r.cw, cl: r.cl,
        cwp: r.cw + r.cl ? r.cw / (r.cw + r.cl) : null,
        wpct: t.w + t.l ? t.w / (t.w + t.l) : 0,
        net: S.net, xw: t.w + x, xl: t.l + n - x,
        pTitle: sr ? sr.pTitle : null, pTop4: sr ? sr.pTop4 : null,
      };
    });
    rows.sort(cmp('net', 'desc')).forEach((r, i) => { r.rk = i + 1; });
    return rows;
  }, [C, cur, simBy, editsV]);

  const confGames = standings.reduce((a, r) => a + r.cw, 0); /* wins == losses by construction */

  /* projected NCAA bids for the selected conference, when a bracket exists */
  const bids = useMemo(() => {
    if (!bracket || !bracket.field || !cur) return null;
    const members = new Set(cur.teams.map(t => t.id));
    return bracket.field.filter(f => members.has(f.id)).length;
  }, [bracket, cur]);

  /* title race: top 6 by title odds, absolute 0–100% scale, % always printed */
  const race = useMemo(() => {
    if (!simBy) return [];
    return standings
      .filter(r => r.pTitle != null && r.pTitle >= 0.005)
      .sort(cmp('pTitle', 'desc'))
      .slice(0, 6);
  }, [standings, simBy]);

  const pick = c => go(route, 'conferences', null, { c });
  const shownStandings = [...standings].sort(cmp(sort.k, sort.dir));
  const shownOverview = [...overview].sort(cmp(osort.k, osort.dir));

  if (!cur) return <div className="empty">No conference data for {LEAGUE_NAME[route.l]} {label(route.s)}.</div>;

  return (
    <>
      <h1>Conferences</h1>
      <p className="lede">Each league's race in one place: computed conference standings, the model's view of every member, and title odds from the season simulation. Pick a conference — the link in your address bar follows.</p>

      <div className="bar">
        <label>Conference{' '}
          <select value={sel} onChange={e => pick(e.target.value)}>
            {names.map(c => <option key={c}>{c}</option>)}
          </select>
        </label>
        <span className="grow" />
        <span className="count">{cur.n} teams · #{cur.rk} of {overview.length} by average rating</span>
      </div>

      <h2>{sel}</h2>
      <div className="cf-tiles">
        <div className="cf-tile"><div className="lb">Average rating</div><div className="v">{fr(cur.avg)}</div><div className="d">points per 100 vs. average</div></div>
        <div className="cf-tile"><div className="lb">Best team</div><div className="v">{cur.top.short}</div><div className="d">{fr(cur.topNet)} net rating</div></div>
        <div className="cf-tile"><div className="lb">AP-ranked teams</div><div className="v">{cur.ranked}</div><div className="d">of {cur.n} members</div></div>
        <div className="cf-tile"><div className="lb">Projected NCAA bids</div><div className="v">{bids == null ? '—' : bids}</div><div className="d">{bids == null ? 'no bracket projection for this season' : 'from the projected 68-team field'}</div></div>
        <div className="cf-tile"><div className="lb">Average pace</div><div className="v">{f1(cur.pace)}</div><div className="d">possessions per game</div></div>
      </div>

      {race.length > 1 && (
        <>
          <h3>Title race</h3>
          <div className="cf-race">
            {race.map(r => (
              <a className="row" key={r.t.id} href={href(route, 'team', r.t.id)}>
                <Logo id={r.t.id} />
                <span className="nm">{r.name}</span>
                <span className="t" aria-hidden="true"><i style={{ width: `${Math.max(1, r.pTitle * 100)}%`, background: r.t.color ? '#' + r.t.color : 'var(--chart-h)' }} /></span>
                <span className="pv">{pctP(r.pTitle)}</span>
              </a>
            ))}
            <div className="cap">Chance of the best regular-season conference record, from {sim.data.meta.n_sims.toLocaleString()} season simulations. Ties split at random each run.</div>
          </div>
        </>
      )}

      <div className="tbl-wrap">
        <table>
          <thead><tr>
            <Th k="rk" dir="asc" sort={sort} setSort={setSort}>#</Th>
            <Th k="name" dir="asc" className="l" sort={sort} setSort={setSort}>Team</Th>
            <Th k="cwp" sort={sort} setSort={setSort}>Conf</Th>
            <Th k="wpct" sort={sort} setSort={setSort}>Overall</Th>
            <Th k="net" sort={sort} setSort={setSort}>Rating</Th>
            <Th k="xw" sort={sort} setSort={setSort}>Proj. record</Th>
            <Th k="pTitle" sort={sort} setSort={setSort}>Conf title</Th>
            <Th k="pTop4" sort={sort} setSort={setSort}>Top 4</Th>
          </tr></thead>
          <tbody>
            {shownStandings.map(r => (
              <tr key={r.t.id} className="click" onClick={() => go(route, 'team', r.t.id)}>
                <td className="rank">{r.rk}</td>
                <td className="l"><span className="who"><Logo id={r.t.id} /><span className="nm">{r.t.ap ? <span className="tag ap">{r.t.ap}</span> : null}{r.name}</span></span></td>
                <td>{r.cw}–{r.cl}</td>
                <td>{recStr(r.t)}</td>
                <td><b><Rv x={r.net} scale={25} /></b></td>
                <td>{Math.round(r.xw)}–{Math.round(r.xl)}</td>
                <td><Pb x={r.pTitle} /></td>
                <td><Pb x={r.pTop4} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">
        Conference records are computed from regular-season conference games between {sel} members ({confGames} played so far; conference-tournament games are excluded).
        Projected record adds the win probability of every remaining game — it reacts to injuries you mark.
        {sim.loading ? '' : sim.data
          ? ' Title and top-4 odds come from the season simulation; ties split at random each run.'
          : ' Title odds need the season simulation file, which only exists for the current season.'}
      </p>

      <div className="cf-sec">
        <h2>All conferences</h2>
        <div className="tbl-wrap">
          <table>
            <thead><tr>
              <Th k="rk" dir="asc" sort={osort} setSort={setOsort}>#</Th>
              <Th k="conf" dir="asc" className="l" sort={osort} setSort={setOsort}>Conference</Th>
              <Th k="n" sort={osort} setSort={setOsort}>Teams</Th>
              <Th k="avg" sort={osort} setSort={setOsort}>Avg rating</Th>
              <Th k="topNet" sort={osort} setSort={setOsort} className="l">Top team</Th>
              <Th k="ranked" sort={osort} setSort={setOsort}>AP ranked</Th>
              <Th k="pace" sort={osort} setSort={setOsort}>Avg pace</Th>
            </tr></thead>
            <tbody>
              {shownOverview.map(r => (
                <tr key={r.conf} className="click" onClick={() => pick(r.conf)}
                    aria-current={r.conf === sel ? 'true' : undefined}>
                  <td className="rank">{r.rk}</td>
                  <td className="l"><span className="nm">{r.conf}</span></td>
                  <td>{r.n}</td>
                  <td><Rv x={r.avg} scale={25} /></td>
                  <td className="l">
                    <a className="who" href={href(route, 'team', r.top.id)} onClick={e => e.stopPropagation()}>
                      <Logo id={r.top.id} /><span className="nm">{r.top.short}</span><span className="muted small">{fr(r.topNet)}</span>
                    </a>
                  </td>
                  <td>{r.ranked || <span className="muted">—</span>}</td>
                  <td>{f1(r.pace)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note">Click a row to open that conference above. Ratings are the player-based projection model, points per 100 possessions against an average D1 team.</p>
      </div>
    </>
  );
}
