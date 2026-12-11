/* Transfer portal — faithful port of legacy PAGES.transfers (app.js:955).
 * Only exists for some league/seasons (INDEX.transfers gates the nav); a
 * missing data file resolves to null and renders Empty. */
import { useEffect, useMemo, useState } from 'react';
import { load } from '../../data/loader.js';
import { cmp, label } from '../../lib/format.js';
import { Empty, Rv, Th } from '../../components/ui.jsx';
import PlayerCard from '../../components/PlayerCard.jsx';
import './analytics.css';

export default function Transfers({ C, route }) {
  const [d, setD] = useState();
  const [sort, setSort] = useState({ k: 'rapm', dir: 'desc' });
  const [q, setQ] = useState('');
  const [pid, setPid] = useState(null);

  useEffect(() => {
    let live = true;
    setD(undefined);
    load(`${C.key}/transfers`).then(x => { if (live) setD(x); });
    return () => { live = false; };
  }, [C]);

  const rows = useMemo(() => {
    if (!d) return [];
    const ql = q.toLowerCase();
    return d.transfers
      .filter(x => !ql || [x.player, x.old_team, x.new_team].join(' ').toLowerCase().includes(ql))
      .sort(cmp(sort.k, sort.dir));
  }, [d, q, sort]);

  if (d === undefined) return <div className="loading">Loading…</div>;
  if (!d) return <Empty>No transfer list for this season.</Empty>;

  return (
    <>
      <h1>Transfer portal, {label(route.s)}</h1>
      <p className="lede">Players who left a D1 program after this season (source: the WBB Blog transfer tracker), with their {label(route.s)} rating.</p>
      <div className="bar">
        <input type="search" placeholder="Find a player or school" value={q} aria-label="Find a player or school" onChange={e => setQ(e.target.value)} />
        <span className="grow" />
        <span className="count">{rows.length} players</span>
      </div>
      <div className="tbl-wrap">
        <table>
          <thead><tr>
            <Th k="player" dir="asc" className="l" sort={sort} setSort={setSort}>Player</Th>
            <Th k="old_team" dir="asc" className="l" sort={sort} setSort={setSort}>From</Th>
            <Th k="new_team" dir="asc" className="l" sort={sort} setSort={setSort}>To</Th>
            <Th k="rapm" sort={sort} setSort={setSort}>RAPM</Th>
          </tr></thead>
          <tbody>
            {rows.map((x, i) => (
              <tr key={i} className={x.athlete_id ? 'click' : ''}
                  onClick={x.athlete_id ? () => setPid(x.athlete_id) : undefined}>
                <td className="l"><b>{x.player}</b></td>
                <td className="l">{x.old_team}</td>
                <td className="l">{x.new_team || '—'}</td>
                <td><Rv x={x.rapm} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <PlayerCard C={C} route={route} id={pid} onClose={() => setPid(null)} />
    </>
  );
}
