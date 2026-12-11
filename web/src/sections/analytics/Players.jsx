/* Player leaderboard — faithful port of legacy PAGES.players (app.js:725).
 * Three views (ratings / skills / shot profile), the full filter bar, the
 * same client-side CSV download, and the player-card modal on row click. */
import { useMemo, useState } from 'react';
import { cmp, confOf, f0, f1, fr, headshot } from '../../lib/format.js';
import { Img, Logo, Rv, Th } from '../../components/ui.jsx';
import PlayerCard, { SKILLS, RatePct, ratesOf, htStr, archName } from '../../components/PlayerCard.jsx';
import './analytics.css';

const INT_COLS = ['min', 'gp', 'sfga', 'rim', 'mid', 'thr'];

export default function Players({ C, route }) {
  const prof = C.meta.profile || {};
  const rates = ratesOf(C); /* on-floor rate skills; null on seasons that predate them */
  const VIEWS = useMemo(() => ({
    ratings: { label: 'Ratings', sort: 'r', cols: [['gp', 'GP'], ['min', 'Min'], ['mpg', 'MPG'], ['ppg', 'PPG'], ['o', 'ORAPM'], ['d', 'DRAPM'], ['r', 'RAPM'], ['wa', 'Wins added']] },
    skills: rates
      ? { label: 'Skills (on-floor rates)', sort: 'r_usg', cols: [['min', 'Min'], ...rates.map(d => [`r_${d.key}`, d.label])] }
      : { label: 'Skills (how they help)', sort: 'o_efg', cols: [['min', 'Min'], ...SKILLS] },
    shooting: { label: 'Shot profile', sort: 'sm', cols: [['sfga', 'Shots'], ['sq', 'Shot quality'], ['sm', 'Shot-making'], ['rim', 'Inside 10 ft %'], ['mid', 'Midrange %'], ['thr', 'Threes %']] },
  }), [rates]);
  const hibOf = useMemo(() => Object.fromEntries((rates || []).map(d => [`r_${d.key}`, d.hib])), [rates]);
  const [view, setView] = useState('ratings');
  const [sort, setSort] = useState({ k: 'r', dir: 'desc' });
  const [q, setQ] = useState('');
  const [confFilter, setConfFilter] = useState('');
  const [team, setTeam] = useState(route.q.team || '');
  const [posFilter, setPosFilter] = useState('');
  const [arch, setArch] = useState('');
  const [clsFilter, setClsFilter] = useState('');
  const [minMin, setMinMin] = useState(100);
  const [model, setModel] = useState('ridge');
  const [limit, setLimit] = useState(200);
  const [pid, setPid] = useState(null);

  /* any filter change resets the row cap, as the legacy bind() did */
  const filt = set => v => { set(v); setLimit(200); };

  const confs = useMemo(() => [...new Set(C.T.map(confOf).filter(Boolean))].sort(), [C]);
  const pos = useMemo(() => [...new Set(C.P.map(p => p.pos).filter(Boolean))].sort(), [C]);
  const views = Object.entries(VIEWS).filter(([k]) => k === 'ratings' || (k === 'skills' && (rates || prof.skills)) || (k === 'shooting' && prof.shots));
  const V = VIEWS[view];
  const minShots = view === 'shooting' ? 30 : 0;

  /* rank over everyone rated by this model, before any filter */
  const ranked = useMemo(() => {
    const rows = C.P.filter(p => p[`r_${model}`] != null)
      .map(p => ({ ...p, p, tname: p.team ? p.team.short : '', o: p[`o_${model}`], d: p[`d_${model}`], r: p[`r_${model}`] }));
    rows.sort(cmp('r', 'desc')).forEach((r, i) => { r.rk = i + 1; });
    return rows;
  }, [C, model]);

  const shown = useMemo(() => {
    const ql = q.toLowerCase();
    const rows = ranked.filter(r => (r.min || 0) >= minMin && (r.sfga || 0) >= minShots &&
      (!team || String(r.team_id) === String(team)) &&
      (!confFilter || (r.team && r.team.conf === confFilter)) && (!posFilter || r.pos === posFilter) &&
      (arch === '' || String(r.arch) === arch) && (!clsFilter || r.cls === clsFilter) &&
      (!ql || r.name.toLowerCase().includes(ql) || r.tname.toLowerCase().includes(ql)));
    return rows.sort(cmp(sort.k, sort.dir));
  }, [ranked, q, team, confFilter, posFilter, arch, clsFilter, minMin, minShots, sort]);

  const downloadCsv = () => {
    const rateCols = (rates || []).flatMap(d => [`r_${d.key}`, `p_${d.key}`]);
    const head = ['rank', 'athlete_id', 'name', 'team', 'conference', 'position', 'class', 'height_in', 'role', 'games', 'minutes', 'mpg', 'ppg', 'rpg', 'apg', 'orapm', 'drapm', 'rapm', 'wins_added',
      ...SKILLS.map(s => s[0]), ...rateCols, 'shots', 'shot_quality', 'shot_making', 'prospect_pct'];
    const qq = s => `"${String(s ?? '').replace(/"/g, '""')}"`;
    const lines = [head.join(',')].concat(shown.map(r => [r.rk, r.p.id, qq(r.name), qq(r.tname), qq(r.p.team ? r.p.team.conf : ''), r.pos, r.p.cls || '', r.p.ht ?? '', qq(archName(C, r.p)), r.gp, r.min, r.mpg, r.ppg, r.p.rpg, r.p.apg, r.o, r.d, r.r, r.p.wa ?? '',
      ...SKILLS.map(s => r.p[s[0]] ?? ''), ...rateCols.map(k => r.p[k] ?? ''), r.p.sfga ?? '', r.p.sq ?? '', r.p.sm ?? '', r.p.pro ?? ''].join(',')));
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/csv' }));
    a.download = `floor-time-${route.l === 'w' ? 'womens' : 'mens'}-${route.s}-${model}.csv`;
    a.click();
  };

  const cell = (r, k) =>
    k === 'o' || k === 'd' ? <td key={k}><Rv x={r[k]} scale={6} /></td>
    : k === 'r' ? <td key={k}><b><Rv x={r.r} /></b></td>
    : k === 'wa' ? <td key={k}><b>{r.wa == null ? '—' : r.wa.toFixed(1)}</b></td>
    : k === 'sm' ? <td key={k}><Rv x={r.sm} scale={12} /></td>
    : rates && k.startsWith('r_') ? <td key={k}><RatePct v={r[k]} pct={r[`p_${k.slice(2)}`]} hib={hibOf[k]} /></td>
    : k.includes('_') ? <td key={k}><Rv x={r[k]} scale={4} /></td>
    : <td key={k}>{INT_COLS.includes(k) ? f0(r[k]) : f1(r[k])}</td>;

  return (
    <>
      <h1>Player ratings</h1>
      <p className="lede">{view === 'skills'
        ? (rates
          ? 'Directly observed rates over on-floor opportunities: each player\'s own counts divided by the team or opponent chances that happened while they were on the floor. No regression, so sharing the floor with a star can\'t blur the credit. Bars are league percentiles (100 is best; usage is style, not goodness); small samples are stabilized toward the league rate.'
          : 'The same on-court regression as RAPM, run on shooting, turnovers, rebounding and free throws. Each number is how much the team\'s rate improves with the player on the floor, in percentage points; positive is always good.')
        : view === 'shooting'
        ? `From shot locations. Shot quality is the expected effective FG% of the shots a player takes (league average ${prof.lg_xefg ?? '—'}); shot-making is how far the actual eFG% runs above or below that.`
        : 'RAPM: points per 100 possessions a player adds to the team\'s margin, adjusted for every teammate and opponent on the floor. Wins added turns that and playing time into wins above a replacement-level player.'}</p>
      <div className="bar">
        <input type="search" placeholder="Find a player or team" value={q} aria-label="Find a player or team" onChange={e => filt(setQ)(e.target.value)} />
        {views.length > 1 ? (
          <label>Show{' '}
            <select value={view} onChange={e => { setView(e.target.value); setSort({ k: VIEWS[e.target.value].sort, dir: 'desc' }); }}>
              {views.map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
            </select>
          </label>
        ) : null}
        <label>Conference{' '}
          <select value={confFilter} onChange={e => filt(setConfFilter)(e.target.value)}>
            <option value="">All</option>
            {confs.map(c => <option key={c}>{c}</option>)}
          </select>
        </label>
        <label>Team{' '}
          <select value={team} onChange={e => filt(setTeam)(e.target.value)}>
            <option value="">All</option>
            {C.T.slice().sort((a, b) => a.short.localeCompare(b.short)).map(t => <option key={t.id} value={t.id}>{t.short}</option>)}
          </select>
        </label>
        <label>Position{' '}
          <select value={posFilter} onChange={e => filt(setPosFilter)(e.target.value)}>
            <option value="">All</option>
            {pos.map(p => <option key={p}>{p}</option>)}
          </select>
        </label>
        {prof.archetypes ? (
          <label>Role{' '}
            <select value={arch} onChange={e => filt(setArch)(e.target.value)}>
              <option value="">All</option>
              {prof.archetypes.map((a, i) => <option key={i} value={i}>{a.name}</option>)}
            </select>
          </label>
        ) : null}
        {prof.bio ? (
          <label>Class{' '}
            <select value={clsFilter} onChange={e => filt(setClsFilter)(e.target.value)}>
              <option value="">All</option>
              {['Fr', 'So', 'Jr', 'Sr'].map(c => <option key={c}>{c}</option>)}
            </select>
          </label>
        ) : null}
        <label>Min. minutes <input type="number" value={minMin} min="0" step="50" style={{ width: 80 }} onChange={e => filt(setMinMin)(+e.target.value || 0)} /></label>
        {view === 'ratings' ? (
          <label>Model{' '}
            <select value={model} onChange={e => filt(setModel)(e.target.value)}>
              {C.meta.models.map(m => <option key={m.key} value={m.key}>{m.label}</option>)}
            </select>
          </label>
        ) : null}
        <span className="grow" />
        <button className="btn" onClick={downloadCsv}>Download CSV</button>
        <span className="count">{shown.length} players{minShots ? ' with 30+ shots' : ''}</span>
      </div>
      <div className="tbl-wrap">
        <table>
          <thead><tr>
            <Th k="rk" dir="asc" sort={sort} setSort={setSort}>#</Th>
            <Th k="name" dir="asc" className="l" sort={sort} setSort={setSort}>Player</Th>
            <Th k="tname" dir="asc" className="l" sort={sort} setSort={setSort}>Team</Th>
            <Th k="pos" dir="asc" sort={sort} setSort={setSort}>Pos</Th>
            {V.cols.map(([k, n]) => <Th key={k} k={k} sort={sort} setSort={setSort}>{n}</Th>)}
          </tr></thead>
          <tbody>
            {shown.slice(0, limit).map(r => (
              <tr key={r.id} className="click" onClick={() => setPid(r.id)}>
                <td className="rank">{r.rk}</td>
                <td className="l">
                  <span className="who">
                    {r.hs ? <Img src={headshot(route.l, r.id)} className="pl-hs" /> : <span className="pl-hs" />}
                    <span>
                      <span className="nm">{r.name}</span>
                      {r.low ? <span className="tag" title="Under 200 minutes: heavily shrunk toward average">low min</span> : null}
                      <div className="pl-sub">{[r.cls, htStr(r.ht), archName(C, r)].filter(Boolean).join(' · ')}</div>
                    </span>
                  </span>
                </td>
                <td className="l"><span className="who">{r.team_id ? <Logo id={r.team_id} /> : null}<span>{r.tname}</span></span></td>
                <td className="muted">{r.pos}</td>
                {V.cols.map(([k]) => cell(r, k))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="pl-more"><button className="btn" hidden={shown.length <= limit} onClick={() => setLimit(limit + 300)}>Show more</button></div>
      {view === 'ratings' && prof.ppw ? (
        <p className="note">Wins added = (RAPM − replacement level of {fr(prof.repl)}) × possessions played ÷ 100 ÷ {prof.ppw} points per win. It uses the this-season-only ridge rating, so early in a season the totals are small.</p>
      ) : null}
      <PlayerCard C={C} route={route} id={pid} onClose={() => setPid(null)} />
    </>
  );
}
