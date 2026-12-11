/* Bracketology — projected 68-team NCAA tournament field from the
 * "<l>/<s>/bracket" data file (docs/SCHEMAS.md wave-3 contract): auto-bids +
 * at-larges on an S-curve, with advancement odds from the bracket simulation.
 * Current season only; the loader resolves null elsewhere (and the file may
 * not exist yet even for the current season — handled the same way). */
import { useEffect, useMemo, useState } from 'react';
import { load } from '../../data/loader.js';
import { cmp, dayLong, label, recStr, teamName, LEAGUE_NAME } from '../../lib/format.js';
import { href } from '../../router.js';
import { Logo, Th, Loading, Empty } from '../../components/ui.jsx';
import './bracket-matchup.css';

/* standard bracket matchup order within a region, by seed */
const PAIRS = [[1, 16], [8, 9], [5, 12], [4, 13], [6, 11], [3, 14], [7, 10], [2, 15]];
const ROUNDS = [['r32', 'R32'], ['s16', 'S16'], ['e8', 'E8'], ['f4', 'F4'], ['f2', 'Final'], ['champ', 'Champ']];

/* probability text: never let a live 0.4% chance print as a dead "0%" */
const pctP = x => x == null ? '—'
  : x >= 0.9995 ? '100%'
  : x > 0.99 ? '>99%'
  : x > 0 && x < 0.005 ? '<1%'
  : Math.round(x * 100) + '%';

/* number + quiet magnitude bar; the number always prints */
const Pb = ({ x }) => x == null ? <span className="muted">—</span> : (
  <span className="bk-pb">
    <span className="v">{pctP(x)}</span>
    <span className="t" aria-hidden="true"><i style={{ width: `${x > 0 ? Math.max(2, x * 100) : 0}%` }} /></span>
  </span>
);

export default function Bracket({ C, route }) {
  const [bk, setBk] = useState({ loading: true, data: null });
  const [sort, setSort] = useState({ k: 'srank', dir: 'asc' });
  const [q, setQ] = useState('');
  const [confFilter, setConfFilter] = useState('');

  useEffect(() => {
    let live = true;
    setBk({ loading: true, data: null });
    load(`${C.l}/${C.s}/bracket`).then(d => { if (live) setBk({ loading: false, data: d }); });
    return () => { live = false; };
  }, [C]);

  const data = bk.data && bk.data.field && bk.data.regions ? bk.data : null;

  /* odds-table rows: field + advancement odds + team record */
  const rows = useMemo(() => {
    if (!data) return [];
    return data.field.map(f => {
      const t = C.tById.get(f.id);
      const o = (data.odds && data.odds[String(f.id)]) || {};
      return {
        ...f, t,
        name: t ? t.short : teamName(C, f.id),
        regionName: data.regions[f.region] ?? String(f.region),
        r32: o.r32 ?? null, s16: o.s16 ?? null, e8: o.e8 ?? null,
        f4: o.f4 ?? null, f2: o.f2 ?? null, champ: o.champ ?? null,
      };
    });
  }, [data, C]);
  const byId = useMemo(() => new Map(rows.map(r => [r.id, r])), [rows]);

  /* per-region seed lines in matchup order (1v16 … 2v15); a seed line can hold
   * two teams when they meet in the First Four for that slot */
  const regions = useMemo(() => {
    if (!data) return [];
    return data.regions.map((name, ri) => {
      const inR = rows.filter(r => r.region === ri);
      const bySeed = new Map();
      inR.sort(cmp('srank', 'asc')).forEach(r => {
        if (!bySeed.has(r.seed)) bySeed.set(r.seed, []);
        bySeed.get(r.seed).push(r);
      });
      return { name, pairs: PAIRS.map(p => p.map(s => ({ seed: s, teams: bySeed.get(s) || [] }))) };
    });
  }, [data, rows]);

  const confs = useMemo(() => [...new Set(rows.map(r => r.conf).filter(Boolean))].sort(), [rows]);
  const ql = q.toLowerCase();
  const shown = rows
    .filter(r => (!confFilter || r.conf === confFilter) &&
                 (!ql || (r.t ? r.t.name : r.name).toLowerCase().includes(ql)))
    .sort(cmp(sort.k, sort.dir));

  const meta = data && data.meta;
  const nFF = data ? rows.filter(r => r.firstfour).length : 0;

  return (
    <>
      <h1>Bracketology</h1>
      <p className="lede">
        A projected 68-team NCAA tournament field for {LEAGUE_NAME[route.l]} {label(route.s)}: every conference's
        projected auto-bid plus the model's at-larges, seeded on an S-curve, then the whole bracket simulated to get
        each team's odds of surviving every round.
      </p>

      {bk.loading ? <Loading /> : !data ? (
        <Empty>Bracketology generates for the current season. There's no projected bracket for {LEAGUE_NAME[route.l]} {label(route.s)}.</Empty>
      ) : (
        <>
          <p className="bk-meta">
            <b>Method:</b> {meta.method} · {meta.n_sims.toLocaleString()} bracket simulations · generated {dayLong(meta.generated)}
          </p>

          <h2>The bracket</h2>
          <div className="bk-regions">
            {regions.map(rg => (
              <div className="bk-region" key={rg.name}>
                <h3>{rg.name}</h3>
                {rg.pairs.map((pair, i) => (
                  <div className="bk-match" key={i}>
                    {pair.map(sl => <SeedLine key={sl.seed} route={route} seed={sl.seed} teams={sl.teams} />)}
                  </div>
                ))}
              </div>
            ))}
          </div>
          <p className="note">
            Seed lines are in matchup order (1v16, 8v9, …); the percentage is each team's chance of winning the whole
            tournament. <span className="tag">auto</span> marks a conference auto-bid
            {nFF ? <>; a seed line holding two teams is a First Four play-in game ({nFF} teams)</> : null}.
          </p>

          <h2>Advancement odds</h2>
          <div className="bar">
            <input type="search" placeholder="Find a team" value={q} aria-label="Find a team" onChange={e => setQ(e.target.value)} />
            <label>Conference{' '}
              <select value={confFilter} onChange={e => setConfFilter(e.target.value)}>
                <option value="">All</option>
                {confs.map(c => <option key={c}>{c}</option>)}
              </select>
            </label>
            <span className="grow" />
            <span className="count">{shown.length} of {rows.length} teams</span>
          </div>
          <div className="tbl-wrap">
            <table>
              <thead><tr>
                <Th k="srank" dir="asc" sort={sort} setSort={setSort}>#</Th>
                <Th k="name" dir="asc" className="l" sort={sort} setSort={setSort}>Team</Th>
                <Th k="seed" dir="asc" sort={sort} setSort={setSort}>Seed</Th>
                <Th k="regionName" dir="asc" className="l" sort={sort} setSort={setSort}>Region</Th>
                <Th k="conf" dir="asc" className="l" sort={sort} setSort={setSort}>Conf</Th>
                {ROUNDS.map(([k, lb]) => <Th key={k} k={k} sort={sort} setSort={setSort}>{lb}</Th>)}
              </tr></thead>
              <tbody>
                {shown.map(r => (
                  <tr key={r.id}>
                    <td className="rank">{r.srank}</td>
                    <td className="l">
                      <a className="who" href={href(route, 'team', r.id)}>
                        <Logo id={r.id} />
                        <span className="nm">{r.t && r.t.ap ? <span className="tag ap">{r.t.ap}</span> : null}{r.name}</span>
                        {r.autobid ? <span className="tag" title="Projected conference auto-bid">auto</span> : null}
                        {r.firstfour ? <span className="tag" title="First Four play-in">FF</span> : null}
                      </a>
                    </td>
                    <td>{r.seed}</td>
                    <td className="l muted">{r.regionName}</td>
                    <td className="l muted">{r.conf}</td>
                    {ROUNDS.map(([k]) => <td key={k}><Pb x={r[k]} /></td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">
            # is the S-curve rank (1–68, the committee-style overall order). Each round column is the probability of
            reaching it — R32 = winning the first game (First Four included), through winning the title.
          </p>

          {data.bubble ? (
            <>
              <h2>The bubble</h2>
              <div className="bk-bubble">
                <BubbleRow C={C} route={route} title="Last four in" ids={data.bubble.lastin} byId={byId} />
                <BubbleRow C={C} route={route} title="First four out" ids={data.bubble.firstout} byId={byId} />
                <BubbleRow C={C} route={route} title="Next four out" ids={data.bubble.nextout} byId={byId} />
              </div>
              <p className="note">The last at-larges in the projected field and the first teams left out, in S-curve order.</p>
            </>
          ) : null}
        </>
      )}
    </>
  );
}

/* one seed line in a region card; two teams = a First Four play-in */
function SeedLine({ route, seed, teams }) {
  return (
    <div className="bk-seedline">
      <span className="bk-seed" aria-label={`Seed ${seed}`}>{seed}</span>
      <div className="bk-teams">
        {teams.length ? teams.map(r => (
          <div className="bk-trow" key={r.id}>
            <Logo id={r.id} />
            <a className="nm" href={href(route, 'team', r.id)}>{r.name}</a>
            <span className="sub">{r.t ? recStr(r.t) : ''}{r.conf ? ` · ${r.conf}` : ''}</span>
            {r.autobid ? <span className="tag" title="Projected conference auto-bid">auto</span> : null}
            <span className="pc" title="Chance of winning the tournament">{pctP(r.champ)}</span>
          </div>
        )) : <div className="bk-trow"><span className="sub">TBD</span></div>}
        {teams.length > 1 ? <span className="bk-fftag">First Four</span> : null}
      </div>
    </div>
  );
}

/* one labeled bubble row: last four in / first four out / next four out */
function BubbleRow({ C, route, title, ids, byId }) {
  const list = Array.isArray(ids) ? ids : [];
  return (
    <div className="bk-bub">
      <h3>{title}</h3>
      <div className="chips">
        {list.length ? list.map(id => {
          const t = C.tById.get(id), r = byId.get(id);
          return (
            <a className="bk-chip" key={id} href={href(route, 'team', id)}>
              <Logo id={id} />
              <span className="nm">{t ? t.short : teamName(C, id)}</span>
              <span className="rec">
                {t ? recStr(t) : ''}{t && t.conf ? ` · ${t.conf}` : ''}{r ? ` · ${r.seed} seed` : ''}
              </span>
            </a>
          );
        }) : <span className="muted">—</span>}
      </div>
    </div>
  );
}
