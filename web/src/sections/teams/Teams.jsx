/* Team ratings table — reference port of legacy PAGES.teams (app.js:582).
 * Pattern for other page ports: derive rows from C + model fns, keep UI state
 * in useState, re-render on edits via useEdits(). */
import { useMemo, useState } from 'react';
import { strength, expectedWins } from '../../model/project.js';
import { editedTeams } from '../../model/edits.js';
import { useEdits } from '../../lib/hooks.js';
import { cmp, confOf, recStr, f1, fr, cls } from '../../lib/format.js';
import { href } from '../../router.js';
import { Logo, Rv, Th } from '../../components/ui.jsx';
import { ModelPicker, EditsNote } from '../../components/controls.jsx';

export default function Teams({ C, route }) {
  const editsV = useEdits();
  const [sort, setSort] = useState({ k: 'net', dir: 'desc' });
  const [confFilter, setConfFilter] = useState('');
  const [q, setQ] = useState('');

  const confs = useMemo(() => [...new Set(C.T.map(confOf).filter(Boolean))].sort(), [C]);

  const rows = useMemo(() => {
    const { xw, left } = expectedWins(C);
    const all = C.T.map(t => {
      const S = strength(C, t.id);
      const x = xw.get(t.id) || 0, n = left.get(t.id) || 0;
      return { t, name: t.short, conf: t.conf, net: S.net, O: S.O, D: S.D, pace: t.pace, margin: t.margin,
               wpct: t.w + t.l ? t.w / (t.w + t.l) : 0, xw: t.w + x, xl: t.l + n - x };
    });
    all.sort(cmp('net', 'desc')).forEach((r, i) => { r.rk = i + 1; });
    return all;
  }, [C, editsV]);

  const edited = editedTeams(C);
  const ql = q.toLowerCase();
  const shown = rows
    .filter(r => (!confFilter || r.conf === confFilter) && (!ql || r.t.name.toLowerCase().includes(ql)))
    .sort(cmp(sort.k, sort.dir));

  return (
    <>
      <h1>Team ratings</h1>
      <p className="lede">Each team's rating is its players' RAPM weighted by the minutes they're expected to play, in points per 100 possessions against an average D1 team. Injuries you mark change it.</p>
      <div className="bar">
        <input type="search" placeholder="Find a team" value={q} aria-label="Find a team" onChange={e => setQ(e.target.value)} />
        <label>Conference{' '}
          <select value={confFilter} onChange={e => setConfFilter(e.target.value)}>
            <option value="">All</option>
            {confs.map(c => <option key={c}>{c}</option>)}
          </select>
        </label>
        <ModelPicker C={C} />
        <span className="grow" />
        <EditsNote C={C} />
        <span className="count">{shown.length} teams</span>
      </div>
      <div className="tbl-wrap">
        <table>
          <thead><tr>
            <Th k="rk" dir="asc" sort={sort} setSort={setSort}>#</Th>
            <Th k="name" dir="asc" className="l" sort={sort} setSort={setSort}>Team</Th>
            <Th k="conf" dir="asc" className="l" sort={sort} setSort={setSort}>Conf</Th>
            <Th k="wpct" sort={sort} setSort={setSort}>Record</Th>
            <Th k="net" sort={sort} setSort={setSort}>Rating</Th>
            <Th k="O" sort={sort} setSort={setSort}>Offense</Th>
            <Th k="D" sort={sort} setSort={setSort}>Defense</Th>
            <Th k="pace" sort={sort} setSort={setSort}>Pace</Th>
            <Th k="margin" sort={sort} setSort={setSort}>Avg margin</Th>
            <Th k="xw" sort={sort} setSort={setSort}>Proj. record</Th>
          </tr></thead>
          <tbody>
            {shown.map(r => (
              <tr key={r.t.id} className="click" onClick={() => { location.hash = href(route, 'team', r.t.id); }}>
                <td className="rank">{r.rk}</td>
                <td className="l">
                  <span className="who">
                    <Logo id={r.t.id} />
                    <span className="nm">{r.t.ap ? <span className="tag ap">{r.t.ap}</span> : null}{r.t.short}</span>
                    {edited.includes(r.t.id) ? <span className="tag edit">edited</span> : null}
                  </span>
                </td>
                <td className="l muted">{r.conf}</td>
                <td>{recStr(r.t)}</td>
                <td><b><Rv x={r.net} scale={25} /></b></td>
                <td><Rv x={r.O} scale={15} /></td>
                <td><Rv x={r.D} scale={15} /></td>
                <td>{f1(r.pace)}</td>
                <td className={cls(r.margin)}>{fr(r.margin)}</td>
                <td>{Math.round(r.xw)}–{Math.round(r.xl)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">Offense and defense are points per 100 added and prevented. Avg margin is the actual scoring margin per game. Projected record adds the win probability of every remaining game to the current record.</p>
    </>
  );
}
