/* Season sims — Monte Carlo season projections from the "<l>/<s>/sim" data file
 * (docs/SCHEMAS.md). Current season only; the loader resolves null elsewhere. */
import { Fragment, useEffect, useMemo, useState } from 'react';
import { load } from '../../data/loader.js';
import { cmp, confOf, f1, label, dayLong, teamName, LEAGUE_NAME } from '../../lib/format.js';
import { href } from '../../router.js';
import { Logo, Th, Loading, Empty } from '../../components/ui.jsx';
import './sims-market.css';

/* probability text: never let a live 0.4% chance print as a dead "0%" */
const pctP = x => x == null ? '—'
  : x >= 0.9995 ? '100%'
  : x > 0.99 ? '>99%'
  : x > 0 && x < 0.005 ? '<1%'
  : Math.round(x * 100) + '%';

/* number + quiet magnitude bar; the number always prints */
const Pb = ({ x }) => x == null ? <span className="muted">—</span> : (
  <span className="sm-pb">
    <span className="v">{pctP(x)}</span>
    <span className="t" aria-hidden="true"><i style={{ width: `${x > 0 ? Math.max(2, x * 100) : 0}%` }} /></span>
  </span>
);

export default function Sims({ C, route }) {
  const [sim, setSim] = useState({ loading: true, data: null });
  const [sort, setSort] = useState({ k: 'mw', dir: 'desc' });
  const [confFilter, setConfFilter] = useState('');
  const [q, setQ] = useState('');
  const [open, setOpen] = useState(null);

  useEffect(() => {
    let live = true;
    setSim({ loading: true, data: null });
    setOpen(null);
    load(`${C.l}/${C.s}/sim`).then(d => { if (live) setSim({ loading: false, data: d }); });
    return () => { live = false; };
  }, [C]);

  const rows = useMemo(() => {
    if (!sim.data) return [];
    const { cols, teams } = sim.data;
    const all = teams.map(a => {
      const r = Object.fromEntries(cols.map((c, i) => [c, a[i]]));
      const t = C.tById.get(r.id);
      return {
        ...r, t,
        name: t ? t.short : teamName(C, r.id),
        ml: r.w + r.l + r.remG - r.mw,
        mcl: r.confG > 0 ? r.confG - r.mcw : null,
        wpct: r.w + r.l ? r.w / (r.w + r.l) : 0,
      };
    });
    all.sort(cmp('mw', 'desc')).forEach((r, i) => { r.rk = i + 1; });
    return all;
  }, [sim.data, C]);

  /* conferences where the regular-season crown is still live */
  const races = useMemo(() => {
    const byConf = new Map();
    rows.forEach(r => {
      if (!r.conf || r.pTitle == null) return;
      if (!byConf.has(r.conf)) byConf.set(r.conf, []);
      byConf.get(r.conf).push(r);
    });
    const out = [];
    byConf.forEach((ts, conf) => {
      ts.sort(cmp('pTitle', 'desc'));
      if (ts.length < 2 || ts[0].pTitle >= 0.9) return;
      out.push({ conf, top: ts.slice(0, 3), gap: ts[0].pTitle - (ts[1] ? ts[1].pTitle : 0) });
    });
    out.sort((a, b) => a.gap - b.gap);
    return out;
  }, [rows]);

  const confs = useMemo(() => [...new Set(C.T.map(confOf).filter(Boolean))].sort(), [C]);
  const ql = q.toLowerCase();
  const shown = rows
    .filter(r => (!confFilter || r.conf === confFilter) && (!ql || (r.t ? r.t.name : r.name).toLowerCase().includes(ql)))
    .sort(cmp(sort.k, sort.dir));

  const meta = sim.data && sim.data.meta;
  const nRaces = races.length;
  const shownRaces = races.slice(0, 12);

  return (
    <>
      <h1>Season sims</h1>
      <p className="lede">
        Every remaining {LEAGUE_NAME[route.l]} {label(route.s)} game, simulated {meta ? meta.n_sims.toLocaleString() : '10,000'} times
        with the site's projection model. All teams share the same simulated games in each run, so conference races are
        properly correlated — when one contender wins a head-to-head, its rival loses it.
      </p>

      {sim.loading ? <Loading /> : !sim.data ? (
        <Empty>Simulations are generated for the current season. There's no simulation file for {LEAGUE_NAME[route.l]} {label(route.s)}.</Empty>
      ) : (
        <>
          {shownRaces.length > 0 && (
            <section>
              <h2>Title races</h2>
              <p className="sm-sub">
                Conferences where the regular-season crown is still live (leader under 90%), tightest first
                {nRaces > shownRaces.length ? ` — ${nRaces - shownRaces.length} more in the table below` : ''}.
              </p>
              <div className="sm-races">
                {shownRaces.map(rc => (
                  <div className="sm-race" key={rc.conf}>
                    <h3>{rc.conf}</h3>
                    {rc.top.map(r => (
                      <a className="row" key={r.id} href={href(route, 'team', r.id)}>
                        <Logo id={r.id} />
                        <span className="nm">{r.name}</span>
                        <Pb x={r.pTitle} />
                      </a>
                    ))}
                  </div>
                ))}
              </div>
            </section>
          )}

          <div className="bar">
            <input type="search" placeholder="Find a team" value={q} aria-label="Find a team" onChange={e => setQ(e.target.value)} />
            <label>Conference{' '}
              <select value={confFilter} onChange={e => setConfFilter(e.target.value)}>
                <option value="">All</option>
                {confs.map(c => <option key={c}>{c}</option>)}
              </select>
            </label>
            <span className="grow" />
            <span className="count">{shown.length} teams</span>
          </div>

          <div className="tbl-wrap">
            <table>
              <thead><tr>
                <Th k="rk" dir="asc" sort={sort} setSort={setSort}>#</Th>
                <Th k="name" dir="asc" className="l" sort={sort} setSort={setSort}>Team</Th>
                <Th k="conf" dir="asc" className="l" sort={sort} setSort={setSort}>Conf</Th>
                <Th k="wpct" sort={sort} setSort={setSort}>Record</Th>
                <Th k="mw" sort={sort} setSort={setSort}>Proj. record</Th>
                <Th k="p5" sort={sort} setSort={setSort}>Floor</Th>
                <Th k="p95" sort={sort} setSort={setSort}>Ceiling</Th>
                <Th k="mcw" sort={sort} setSort={setSort}>Proj. conf</Th>
                <Th k="pTitle" sort={sort} setSort={setSort}>Conf title</Th>
                <Th k="pTop4" sort={sort} setSort={setSort}>Top 4</Th>
              </tr></thead>
              <tbody>
                {shown.map(r => (
                  <Fragment key={r.id}>
                    <tr className="click" onClick={() => setOpen(open === r.id ? null : r.id)}
                        aria-expanded={open === r.id}>
                      <td className="rank">{r.rk}</td>
                      <td className="l">
                        <a className="who" href={href(route, 'team', r.id)} onClick={e => e.stopPropagation()}>
                          <Logo id={r.id} />
                          <span className="nm">{r.t && r.t.ap ? <span className="tag ap">{r.t.ap}</span> : null}{r.name}</span>
                        </a>
                      </td>
                      <td className="l muted">{r.conf}</td>
                      <td>{r.w}–{r.l}</td>
                      <td><b>{f1(r.mw)}–{f1(r.ml)}</b></td>
                      <td>{r.p5}</td>
                      <td>{r.p95}</td>
                      <td>{r.mcl == null ? <span className="muted">—</span> : <>{f1(r.mcw)}–{f1(r.mcl)}</>}</td>
                      <td><Pb x={r.pTitle} /></td>
                      <td><Pb x={r.pTop4} /></td>
                    </tr>
                    {open === r.id && (
                      <tr className="sm-dist-row">
                        <td colSpan={10} className="l">
                          <Dist r={r} d={sim.data.dist && sim.data.dist[String(r.id)]} />
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>

          <p className="note">
            Click a team for its full win distribution. Floor and ceiling are the 5th and 95th percentile final win
            totals; the projected record is the mean. Conference columns count regular-season conference games only,
            and ties for the title or a top-4 spot split at random each simulation. {meta.remaining_games.toLocaleString()} games
            simulated {meta.n_sims.toLocaleString()} times on {dayLong(meta.generated)} with the
            {meta.model === 'prior' ? ' ridge-plus-prior' : ` ${meta.model}`} ratings (margin SD ±{f1(meta.sd)} pts).
          </p>
        </>
      )}
    </>
  );
}

/* Win-count histogram from dist[id] = [lo, probs]. Single series in the team's
 * own color (sanctioned non-token color), median direct-labeled, exact odds on
 * hover — the summary text and main-table percentiles keep it hover-optional. */
function Dist({ r, d }) {
  if (!d) return <span className="muted">No distribution available for this team.</span>;
  const [lo, probs] = d;
  const n = probs.length;
  const max = Math.max(...probs);
  const bw = 16, gap = 2, padL = 4, padR = 4, top = 20, plotH = 80, axis = 18;
  const W = padL + n * (bw + gap) - gap + padR;
  const H = top + plotH + axis;
  const baseY = top + plotH;
  const color = r.t && r.t.color ? '#' + r.t.color : 'var(--chart-h)';
  const x0 = i => padL + i * (bw + gap);
  const step = n > 18 ? 2 : 1;
  const mi = r.p50 - lo;
  const mx = Math.min(Math.max(x0(mi) + bw / 2, 34), W - 34);

  return (
    <div className="sm-dist">
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img"
           aria-label={`Final win total distribution for ${r.name}: median ${r.p50}, 5th–95th percentile ${r.p5} to ${r.p95}`}>
        {probs.map((p, i) => {
          if (p <= 0) return null;
          const h = Math.max(1, (p / max) * plotH);
          const x = x0(i), y = baseY - h;
          const rr = Math.min(3, h / 2, bw / 2); /* rounded data-end, square baseline */
          return (
            <g className="bar" key={i} tabIndex={-1}>
              <title>{`${lo + i} wins — ${(p * 100).toFixed(1)}% of simulations`}</title>
              <rect x={x - 1} y={top - 6} width={bw + 2} height={plotH + 6} fill="transparent" />
              <path fill={color} d={`M${x},${baseY} L${x},${y + rr} Q${x},${y} ${x + rr},${y} L${x + bw - rr},${y} Q${x + bw},${y} ${x + bw},${y + rr} L${x + bw},${baseY} Z`} />
            </g>
          );
        })}
        <line x1={0} x2={W} y1={baseY} y2={baseY} stroke="var(--border-strong)" strokeWidth="1" />
        {probs.map((p, i) => (i % step !== 0 ? null : (
          <text key={`t${i}`} x={x0(i) + bw / 2} y={baseY + 13} textAnchor="middle"
                fontSize="10" fill="var(--muted)">{lo + i}</text>
        )))}
        {mi >= 0 && mi < n && (
          <>
            <line x1={x0(mi) + bw / 2} x2={x0(mi) + bw / 2} y1={14}
                  y2={baseY - Math.max(1, (probs[mi] / max) * plotH) - 2}
                  stroke="var(--accent)" strokeWidth="1.5" />
            <text x={mx} y={10} textAnchor="middle" fontSize="10.5" fontWeight="600"
                  fill="var(--text-2)">median {r.p50}</text>
          </>
        )}
      </svg>
      <div className="sum">
        <b>{r.name}</b> finishes with a median of <b>{r.p50} wins</b>; 90% of simulations land
        between {r.p5} and {r.p95} (mean {f1(r.mw)}), with {r.remG} games left.
        <span className="hint">Hover a bar for the exact share of simulations.</span>
      </div>
    </div>
  );
}
