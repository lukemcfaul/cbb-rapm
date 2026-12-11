/* Lineup explorer — faithful port of legacy PAGES.lineups (app.js:915).
 * Every 2–5 player group's raw on-court numbers from data/<l>/<s>/lineups.js.
 * Combo rows are [size, names, poss, min, scored/100, allowed/100, net];
 * the page appends the team id at index 7 when showing all teams. */
import { useEffect, useMemo, useState } from 'react';
import { load } from '../../data/loader.js';
import { cmp, teamName } from '../../lib/format.js';
import { Empty, Rv, Th } from '../../components/ui.jsx';
import './analytics.css';

export default function Lineups({ C, route }) {
  const [L, setL] = useState();
  const [sort, setSort] = useState({ k: '6', dir: 'desc' });
  const [team, setTeam] = useState(route.q.team || null); // null = default (Stanford or first)
  const [size, setSize] = useState('5');
  const [q, setQ] = useState('');
  const [poss, setPoss] = useState(100);

  useEffect(() => {
    let live = true;
    setL(undefined);
    load(`${C.key}/lineups`).then(d => { if (live) setL(d); });
    return () => { live = false; };
  }, [C]);

  const teams = useMemo(() =>
    L ? C.T.filter(t => L.combos[t.id]).sort((a, b) => a.short.localeCompare(b.short)) : [],
  [C, L]);
  const defTeam = teams.length ? String((teams.find(t => /Stanford/.test(t.name)) || teams[0]).id) : '';
  const teamSel = team ?? defTeam;

  const rows = useMemo(() => {
    if (!L) return [];
    const ql = q.toLowerCase();
    const ids = teamSel ? [teamSel] : Object.keys(L.combos);
    const out = [];
    ids.forEach(t => (L.combos[t] || []).forEach(c => {
      if (size && c[0] !== +size) return;
      if (c[2] < poss) return;
      if (ql && !c[1].toLowerCase().includes(ql)) return;
      out.push([...c, t]);
    }));
    return out.sort(cmp(r => r[+sort.k], sort.dir));
  }, [L, teamSel, size, q, poss, sort]);

  if (L === undefined) return <div className="loading">Loading lineup combinations…</div>;
  if (!L) return <Empty>No lineup data for this season.</Empty>;

  return (
    <>
      <h1>Lineup explorer</h1>
      <p className="lede">Every group of two to five teammates that shared the floor, with points scored and allowed per 100 possessions while they were on together. These are raw on-court numbers, not adjusted for opponents.</p>
      <div className="bar">
        <label>Team{' '}
          <select value={teamSel} onChange={e => setTeam(e.target.value)}>
            <option value="">All teams</option>
            {teams.map(t => <option key={t.id} value={t.id}>{t.short}</option>)}
          </select>
        </label>
        <label>Size{' '}
          <select value={size} onChange={e => setSize(e.target.value)}>
            {['', '2', '3', '4', '5'].map(s => <option key={s} value={s}>{s ? s + ' players' : 'Any'}</option>)}
          </select>
        </label>
        <input type="search" placeholder="Includes player" value={q} aria-label="Includes player" onChange={e => setQ(e.target.value)} />
        <label>Min. possessions <input type="number" value={poss} min="0" step="25" style={{ width: 80 }} onChange={e => setPoss(+e.target.value || 0)} /></label>
        <span className="grow" />
        <span className="count">{rows.length} groups{rows.length > 400 ? ', showing 400' : ''}</span>
      </div>
      <div className="tbl-wrap">
        <table>
          <thead><tr>
            <Th k="1" dir="asc" className="l" sort={sort} setSort={setSort}>Players</Th>
            <Th k="0" sort={sort} setSort={setSort}>Size</Th>
            <Th k="2" sort={sort} setSort={setSort}>Poss</Th>
            <Th k="3" sort={sort} setSort={setSort}>Min</Th>
            <Th k="4" sort={sort} setSort={setSort}>Scored /100</Th>
            <Th k="5" sort={sort} setSort={setSort}>Allowed /100</Th>
            <Th k="6" sort={sort} setSort={setSort}>Net</Th>
          </tr></thead>
          <tbody>
            {rows.slice(0, 400).map((c, i) => (
              <tr key={i}>
                <td className="l pl-wrap">
                  {c[1]}
                  {teamSel ? null : <div className="pl-small muted">{teamName(C, +c[7])}</div>}
                </td>
                <td className="muted">{c[0]}</td>
                <td>{c[2]}</td>
                <td>{c[3]}</td>
                <td>{c[4].toFixed(1)}</td>
                <td>{c[5].toFixed(1)}</td>
                <td><b><Rv x={c[6]} scale={25} /></b></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
