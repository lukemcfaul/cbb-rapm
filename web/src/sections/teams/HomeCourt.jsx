/* Home-court advantage — port of legacy PAGES.homecourt (app.js:978).
 * Data key: "<league>/hca" (pooled over seasons, shrunk to the league mean). */
import { useEffect, useMemo, useState } from 'react';
import { load } from '../../data/loader.js';
import { cmp, confOf, cls, fr, label, LEAGUE_NAME } from '../../lib/format.js';
import { href } from '../../router.js';
import { Logo, Loading, Empty, Th } from '../../components/ui.jsx';
import './teams.css';

export default function HomeCourt({ C, route }) {
  const [hca, setHca] = useState({ loading: true });
  const [sort, setSort] = useState({ k: 'hca', dir: 'desc' });
  const [confFilter, setConfFilter] = useState('');
  const [q, setQ] = useState('');

  useEffect(() => {
    let live = true;
    setHca({ loading: true });
    load(`${route.l}/hca`).then(d => { if (live) setHca({ loading: false, data: d }); });
    return () => { live = false; };
  }, [route.l]);

  const H = hca.data;
  const confs = useMemo(() => [...new Set(C.T.map(confOf).filter(Boolean))].sort(), [C]);
  const rows0 = useMemo(() => {
    if (!H) return [];
    const rows = H.teams.map(x => ({ ...x, t: C.tById.get(x.id) })).filter(x => x.t)
      .map(x => ({ ...x, name: x.t.short, conf: x.t.conf, diff: x.hm != null && x.am != null ? x.hm - x.am : null }));
    rows.slice().sort(cmp('hca', 'desc')).forEach((r, i) => { r.rk = i + 1; });
    return rows;
  }, [H, C]);

  if (hca.loading) return <Loading />;
  if (!H) return <Empty>Home-court estimates haven't been built for this league yet.</Empty>;

  const lo = Math.min(...rows0.map(r => r.hca - r.se)) - 0.3, hi = Math.max(...rows0.map(r => r.hca + r.se)) + 0.3;
  const W = 170, X = v => 6 + (v - lo) / (hi - lo) * (W - 12);
  const spread = Math.sqrt(rows0.reduce((a, r) => a + (r.hca - H.common) ** 2, 0) / rows0.length);
  const seasons = `${label(H.seasons[0])} through ${label(H.seasons[H.seasons.length - 1])}`;
  const keep = Math.round(100 * 50 / (50 + H.alpha));

  const ql = q.toLowerCase();
  const rows = rows0
    .filter(r => (!confFilter || r.conf === confFilter) && (!ql || r.t.name.toLowerCase().includes(ql)))
    .sort(cmp(sort.k, sort.dir));

  return (
    <>
      <h1>Home-court advantage</h1>
      <p className="lede">How many points playing at home is worth to each {LEAGUE_NAME[route.l].toLowerCase()} team, estimated from every final score from {seasons}.</p>
      <div className="tm-stats">
        <div><b>{H.common.toFixed(1)}</b><span>League-average home edge, points</span></div>
        <div><b>±{spread.toFixed(1)}</b><span>Typical team difference from that</span></div>
        <div><b>{H.games.toLocaleString()}</b><span>Games used</span></div>
        <div><b>{keep}%</b><span>Of a team's raw signal kept, with 50 home games</span></div>
      </div>
      <div className="bar" style={{ marginTop: 18 }}>
        <input type="search" placeholder="Find a team" value={q} aria-label="Find a team" onChange={e => setQ(e.target.value)} />
        <label>Conference{' '}
          <select value={confFilter} onChange={e => setConfFilter(e.target.value)}>
            <option value="">All</option>
            {confs.map(c => <option key={c}>{c}</option>)}
          </select>
        </label>
        <span className="grow" />
        <span className="count">{rows.length} teams</span>
      </div>
      <div className="tbl-wrap">
        <table>
          <thead><tr>
            <Th k="rk" dir="asc" sort={sort} setSort={setSort}>#</Th>
            <Th k="name" dir="asc" className="l" sort={sort} setSort={setSort}>Team</Th>
            <Th k="conf" dir="asc" className="l" sort={sort} setSort={setSort}>Conf</Th>
            <Th k="hca" sort={sort} setSort={setSort}>Home edge</Th>
            <th className="l">Estimate ± 1 standard error</th>
            <Th k="raw" sort={sort} setSort={setSort}>Unshrunk</Th>
            <Th k="n" sort={sort} setSort={setSort}>Home games</Th>
            <Th k="hm" sort={sort} setSort={setSort}>Home margin</Th>
            <Th k="am" sort={sort} setSort={setSort}>Road margin</Th>
            <Th k="hw" sort={sort} setSort={setSort}>This season</Th>
          </tr></thead>
          <tbody>
            {rows.map(r => (
              <tr key={r.id} className="click" onClick={() => { location.hash = href(route, 'team', r.id); }}>
                <td className="rank">{r.rk}</td>
                <td className="l"><span className="who"><Logo id={r.id} /><span className="nm">{r.name}</span></span></td>
                <td className="l muted">{r.conf}</td>
                <td><b>{r.hca.toFixed(1)}</b></td>
                <td className="l">
                  <svg width={W} height="16" role="img" aria-label={`${r.hca.toFixed(1)} plus or minus ${r.se.toFixed(1)} points`}>
                    <line x1={X(H.common)} x2={X(H.common)} y1="0" y2="16" stroke="var(--border-strong)" strokeDasharray="2 2" />
                    <line x1={X(r.hca - r.se)} x2={X(r.hca + r.se)} y1="8" y2="8" stroke="var(--muted)" strokeWidth="2" />
                    <circle cx={X(r.hca)} cy="8" r="4" fill={r.hca >= H.common ? 'var(--good)' : 'var(--bad)'} />
                  </svg>
                </td>
                <td className="muted">{r.raw.toFixed(1)}</td>
                <td>{r.n}</td>
                <td className={cls(r.hm)}>{fr(r.hm)}</td>
                <td className={cls(r.am)}>{fr(r.am)}</td>
                <td className="small" style={{ whiteSpace: 'normal' }}>{r.hw}–{r.hl} home<br />{r.aw}–{r.al} road</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="prose">
        <h2>How it's estimated</h2>
        <p>One regression over {seasons}: each game's home margin equals the home team's strength minus the away team's strength, plus a home edge on non-neutral courts. Every team gets a separate strength in each season, so a team that's simply good everywhere doesn't look like it has a big home edge. Each team then gets one home-edge adjustment shared across those seasons.</p>
        <p>Those adjustments are pulled toward the league average, by an amount chosen by cross-validation (worth {H.alpha} games of average home court). The reason: a game's margin varies by about ±{H.sigma.toFixed(0)} points around expectation, so even 50 home games pin a team's home edge down only to within about ±{(H.sigma / Math.sqrt(50)).toFixed(1)} points. That's more than the real differences between teams. The <b>Unshrunk</b> column shows what the raw numbers say on their own; the wide range there is mostly noise. Home and road margins are actual points per game over the same seasons, against all opponents.</p>
        <p className="note">Projections elsewhere on the site still use the league-average home edge from the player model. Margins are capped at ±40 points so a few lopsided non-conference games don't dominate.</p>
      </div>
    </>
  );
}
