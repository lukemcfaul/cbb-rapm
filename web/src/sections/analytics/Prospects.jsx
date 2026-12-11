/* Pro prospect board — faithful port of legacy PAGES.prospects (app.js:803).
 * Hand-weighted index (impact, box production, size, youth); rows open the
 * player card, whose By-season table links across seasons. */
import { useMemo, useState } from 'react';
import { cmp, confOf, f1, headshot } from '../../lib/format.js';
import { Empty, Img, Logo, Rv, Th } from '../../components/ui.jsx';
import PlayerCard, { htStr, archName } from '../../components/PlayerCard.jsx';
import './analytics.css';

export default function Prospects({ C, route }) {
  const [sort, setSort] = useState({ k: 'pro', dir: 'desc' });
  const [q, setQ] = useState('');
  const [clsFilter, setClsFilter] = useState('');
  const [posFilter, setPosFilter] = useState('');
  const [confFilter, setConfFilter] = useState('');
  const [pid, setPid] = useState(null);

  const m = C.meta.proj_model;
  const all = useMemo(() => C.P.filter(p => p.pro != null), [C]);
  const confs = useMemo(() => [...new Set(C.T.map(confOf).filter(Boolean))].sort(), [C]);
  const pos = useMemo(() => [...new Set(all.map(p => p.pos).filter(Boolean))].sort(), [all]);

  const shown = useMemo(() => {
    const ql = q.toLowerCase();
    return all.map(p => ({ ...p, tname: p.team ? p.team.short : '', r: p[`r_${m}`] }))
      .filter(r => (!clsFilter || r.cls === clsFilter) && (!posFilter || r.pos === posFilter) &&
        (!confFilter || (r.team && r.team.conf === confFilter)) &&
        (!ql || r.name.toLowerCase().includes(ql) || r.tname.toLowerCase().includes(ql)))
      .sort(cmp(sort.k, sort.dir));
  }, [all, m, q, clsFilter, posFilter, confFilter, sort]);

  if (!all.length) return <Empty>No prospect scores for this season.</Empty>;

  return (
    <>
      <h1>Pro prospect board</h1>
      <p className="lede">A rough ranking of who looks most like a future pro: on-court impact, box-score production, size for position, and youth. It is a hand-weighted index, not a model trained on draft results, so treat it as a starting list.</p>
      <div className="bar">
        <input type="search" placeholder="Find a player or team" value={q} aria-label="Find a player or team" onChange={e => setQ(e.target.value)} />
        <label>Class{' '}
          <select value={clsFilter} onChange={e => setClsFilter(e.target.value)}>
            <option value="">All</option>
            {['Fr', 'So', 'Jr', 'Sr'].map(c => <option key={c}>{c}</option>)}
          </select>
        </label>
        <label>Position{' '}
          <select value={posFilter} onChange={e => setPosFilter(e.target.value)}>
            <option value="">All</option>
            {pos.map(p => <option key={p}>{p}</option>)}
          </select>
        </label>
        <label>Conference{' '}
          <select value={confFilter} onChange={e => setConfFilter(e.target.value)}>
            <option value="">All</option>
            {confs.map(c => <option key={c}>{c}</option>)}
          </select>
        </label>
        <span className="grow" />
        <span className="count">{shown.length} players</span>
      </div>
      <div className="tbl-wrap">
        <table>
          <thead><tr>
            <Th k="prk" dir="asc" sort={sort} setSort={setSort}>#</Th>
            <Th k="name" dir="asc" className="l" sort={sort} setSort={setSort}>Player</Th>
            <Th k="tname" dir="asc" className="l" sort={sort} setSort={setSort}>Team</Th>
            <Th k="cls" dir="asc" sort={sort} setSort={setSort}>Class</Th>
            <Th k="ht" sort={sort} setSort={setSort}>Height</Th>
            <Th k="pos" dir="asc" sort={sort} setSort={setSort}>Pos</Th>
            <Th k="mpg" sort={sort} setSort={setSort}>MPG</Th>
            <Th k="ppg" sort={sort} setSort={setSort}>PPG</Th>
            <Th k="r" sort={sort} setSort={setSort}>RAPM</Th>
            <Th k="boxr" sort={sort} setSort={setSort}>Box-score est.</Th>
            <Th k="wa" sort={sort} setSort={setSort}>Wins added</Th>
            <Th k="pro" sort={sort} setSort={setSort}>Score</Th>
          </tr></thead>
          <tbody>
            {shown.slice(0, 300).map(r => (
              <tr key={r.id} className="click" onClick={() => setPid(r.id)}>
                <td className="rank">{r.prk}</td>
                <td className="l">
                  <span className="who">
                    {r.hs ? <Img src={headshot(route.l, r.id)} className="pl-hs" /> : <span className="pl-hs" />}
                    <span>
                      <span className="nm">{r.name}</span>
                      <div className="pl-sub">{archName(C, r)}</div>
                    </span>
                  </span>
                </td>
                <td className="l"><span className="who">{r.team_id ? <Logo id={r.team_id} /> : null}<span>{r.tname}</span></span></td>
                <td>{r.cls || '—'}</td>
                <td>{htStr(r.ht) || '—'}</td>
                <td className="muted">{r.pos}</td>
                <td>{f1(r.mpg)}</td>
                <td>{f1(r.ppg)}</td>
                <td><Rv x={r.r} /></td>
                <td><Rv x={r.boxr} /></td>
                <td>{r.wa == null ? '—' : r.wa.toFixed(1)}</td>
                <td><b>{r.pro.toFixed(1)}</b></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">Score is a percentile among players with 100+ rated minutes. Weights: 45% impact (the projection rating, discounted for few minutes), 35% box-score estimate of impact, 20% height relative to position, plus a bonus for freshmen and sophomores and a small penalty for seniors. Ages aren't in the data, so class year stands in for age.</p>
      <PlayerCard C={C} route={route} id={pid} onClose={() => setPid(null)} />
    </>
  );
}
