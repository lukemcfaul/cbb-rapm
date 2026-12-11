/* Compare — side-by-side player comparison + similarity engine (wave 3).
 * URL state: ?p=<id>,<id>[,<id>] so comparisons are shareable; no ?p lands on
 * the league's top two by ridge RAPM. Gated like Players.jsx: seasons without
 * profile.skills / profile.shots fall back to a ratings-only comparison. */
import { useEffect, useMemo, useState } from 'react';
import { load } from '../../data/loader.js';
import { href } from '../../router.js';
import { cmp, f0, f1, fr, headshot } from '../../lib/format.js';
import { Img, Logo, Rv } from '../../components/ui.jsx';
import PlayerCard, { SKILLS, ratesOf, htStr, archName } from '../../components/PlayerCard.jsx';
import './compare-awards.css';

const MIN_FLOOR = 100; // same default minutes floor as the Players page
const CLS_N = { Fr: 1, So: 2, Jr: 3, Sr: 4 };
const FALLBACK = ['var(--chart-h)', 'var(--chart-a)', 'var(--accent)'];

/* value accessor: clsN is the only derived feature */
const fv = (p, k) => (k === 'clsN' ? CLS_N[p.cls] ?? null : p[k]);

const rgb = hex => [0, 2, 4].map(i => parseInt(hex.slice(i + 1, i + 3), 16));
const rgbDist = (a, b) => Math.hypot(...rgb(a).map((v, i) => v - rgb(b)[i]));

/* one color per selected player: team hex, falling back to neutrals when a
 * team has no color or two teams' colors are too close to tell apart */
function seriesColors(sel) {
  const used = [];
  return sel.map((p, i) => {
    let c = p && p.team && p.team.color ? '#' + p.team.color : null;
    if (c && used.some(u => rgbDist(u, c) < 70)) c = null;
    if (c) used.push(c);
    return c || FALLBACK[i];
  });
}

/* marker shapes double as a second identity channel beside color */
function Mark({ shape, x, y, c, title }) {
  const t = title ? <title>{title}</title> : null;
  if (shape === 1) return <rect x={x - 4} y={y - 4} width="8" height="8" fill={c} stroke="var(--surface)" strokeWidth="2">{t}</rect>;
  if (shape === 2) return <rect x={x - 4} y={y - 4} width="8" height="8" transform={`rotate(45 ${x} ${y})`} fill={c} stroke="var(--surface)" strokeWidth="2">{t}</rect>;
  return <circle cx={x} cy={y} r="4.5" fill={c} stroke="var(--surface)" strokeWidth="2">{t}</circle>;
}

/* shared radar: each axis is the player's league percentile on that skill.
 * axes: [{k, label, fmt}]; axPct(ax, p) -> 0-100. */
function Radar({ sel, colors, axes, axPct }) {
  const W = 560, H = 480, cx = W / 2, cy = 244, R = 160, N = axes.length;
  const pt = (i, r) => {
    const a = -Math.PI / 2 + (i * 2 * Math.PI) / N;
    return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  };
  const ring = f => axes.map((_, i) => pt(i, R * f).join(',')).join(' ');
  return (
    <svg className="cp-radar" viewBox={`0 0 ${W} ${H}`} role="img"
         aria-label="Skills radar; the table below carries the same values">
      {[0.25, 0.5, 0.75, 1].map(f => (
        <polygon key={f} points={ring(f)} fill="none" stroke="var(--border)" strokeWidth="1" />
      ))}
      {axes.map((_, i) => {
        const [x, y] = pt(i, R);
        return <line key={i} x1={cx} y1={cy} x2={x} y2={y} stroke="var(--border)" strokeWidth="1" />;
      })}
      {[25, 50, 75].map(v => (
        <text key={v} x={cx + 5} y={cy - (R * v) / 100 - 3} fontSize="10" fill="var(--muted)">{v}</text>
      ))}
      {axes.map((ax, i) => {
        const [x, y] = pt(i, R + 16);
        const anchor = x < cx - 6 ? 'end' : x > cx + 6 ? 'start' : 'middle';
        return (
          <text key={ax.k} x={x} y={y + (y > cy ? 8 : y < cy - R ? 0 : 4)} textAnchor={anchor}
                fontSize="12" fill="var(--text-2)">{ax.label}</text>
        );
      })}
      {sel.map((p, si) => {
        const pts = axes.map((ax, i) => pt(i, (R * axPct(ax, p)) / 100));
        return (
          <g key={p.id}>
            <polygon points={pts.map(q => q.join(',')).join(' ')} fill={colors[si]} fillOpacity=".08"
                     stroke={colors[si]} strokeWidth="2" strokeLinejoin="round" />
            {pts.map(([x, y], i) => (
              <Mark key={i} shape={si} x={x} y={y} c={colors[si]}
                    title={`${p.name} — ${axes[i].label}: ${axes[i].fmt(p[axes[i].k])} (${Math.round(axPct(axes[i], p))}th percentile)`} />
            ))}
          </g>
        );
      })}
    </svg>
  );
}

/* compact shot chart: same binning as the player card (2.5 ft cells on a half
 * court, 20 cells across, hoop at (25, 0); size = attempts, color = vs expected) */
function MiniShotChart({ bins }) {
  const S = 6, NX = 20, CELL = 2.5, W = 50 * S, H = 35 * S, Y = y => (y + 5) * S;
  const max = Math.max(...bins.map(b => b[1]));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" className="cp-shot" role="img" aria-label="Shot chart">
      <rect x=".5" y=".5" width={W - 1} height={H - 1} fill="var(--surface)" stroke="var(--border-strong)" />
      <rect x={19 * S} y="0" width={12 * S} height={Y(13.75)} fill="none" stroke="var(--border-strong)" />
      <path d={`M ${(25 - 21.65) * S} 0 L ${(25 - 21.65) * S} ${Y(4.7)} A ${22.15 * S} ${22.15 * S} 0 0 0 ${(25 + 21.65) * S} ${Y(4.7)} L ${(25 + 21.65) * S} 0`}
            fill="none" stroke="var(--border-strong)" />
      <circle cx={25 * S} cy={Y(0)} r={0.75 * S} fill="none" stroke="var(--accent)" strokeWidth="1.5" />
      {bins.map(([c, a, m, x10], i) => {
        const cx = ((c % NX) + 0.5) * CELL * S, cy = (Math.floor(c / NX) + 0.5) * CELL * S;
        const d = (m - x10 / 10) / a;
        const col = a < 3 ? 'var(--chart-a)' : d > 0.08 ? 'var(--good)' : d < -0.08 ? 'var(--bad)' : 'var(--chart-a)';
        return (
          <circle key={i} cx={cx} cy={cy} r={Math.max(2, 7 * Math.sqrt(a / max))} fill={col} fillOpacity=".8">
            <title>{m} of {a} made; {(x10 / 10).toFixed(1)} expected</title>
          </circle>
        );
      })}
    </svg>
  );
}

/* searchable player picker (name or team; respects the minutes floor) */
function Picker({ C, onPick }) {
  const [q, setQ] = useState('');
  const matches = useMemo(() => {
    const ql = q.trim().toLowerCase();
    if (ql.length < 2) return [];
    return C.P
      .filter(p => (p.min || 0) >= MIN_FLOOR &&
        (p.name.toLowerCase().includes(ql) || (p.team && p.team.short.toLowerCase().includes(ql))))
      .sort(cmp('min', 'desc')).slice(0, 10);
  }, [C, q]);
  return (
    <span className="cp-pick">
      <input type="search" placeholder="Add a player…" aria-label="Add a player"
             value={q} onChange={e => setQ(e.target.value)} />
      {matches.length ? (
        <span className="cp-drop">
          {matches.map(p => (
            <button key={p.id} className="cp-opt" onClick={() => { onPick(p.id); setQ(''); }}>
              {p.team_id ? <Logo id={p.team_id} /> : null}
              <span>{p.name}</span>
              <span className="cp-opt-sub">{p.team ? p.team.short : ''} · {f1(p.mpg)} mpg</span>
            </button>
          ))}
        </span>
      ) : null}
    </span>
  );
}

export default function Compare({ C, route }) {
  const prof = C.meta.profile || {};
  const rates = ratesOf(C); /* on-floor rate skills; null on seasons that predate them */
  const [pid, setPid] = useState(null);
  const [shotMap, setShotMap] = useState({});

  /* league pool + per-feature stats for percentiles (radar) and z-scores (similarity) */
  const pool = useMemo(() => C.P.filter(p => (p.min || 0) >= MIN_FLOOR && p.r_ridge != null), [C]);
  const FEATS = useMemo(() => {
    const f = [];
    if (rates) rates.forEach(d => f.push([`r_${d.key}`, 1]));
    else if (prof.skills) SKILLS.forEach(([k]) => f.push([k, 1]));
    f.push(['o_ridge', 1.5], ['d_ridge', 1.5], ['mpg', 1]);
    if (prof.bio) f.push(['ht', 1], ['clsN', 0.5]);
    return f;
  }, [prof, rates]);
  const stats = useMemo(() => {
    const out = {};
    FEATS.forEach(([k]) => {
      const vs = pool.map(p => fv(p, k)).filter(v => v != null);
      const mean = vs.reduce((a, v) => a + v, 0) / (vs.length || 1);
      const sd = Math.sqrt(vs.reduce((a, v) => a + (v - mean) ** 2, 0) / (vs.length || 1)) || 1;
      out[k] = { mean, sd, sorted: vs.slice().sort((a, b) => a - b) };
    });
    return out;
  }, [pool, FEATS]);

  const pctOf = (k, v) => {
    const s = stats[k] && stats[k].sorted;
    if (!s || !s.length || v == null) return 0;
    let lo = 0, hi = s.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (s[m] < v) lo = m + 1; else hi = m; }
    return (lo / s.length) * 100;
  };

  /* radar axes: the on-floor rates carry their own stored league percentiles
   * (100 = always good); legacy skill-RAPM seasons percentile-normalize here */
  const AXES = useMemo(() => (rates
    ? rates.map(d => ({ k: `r_${d.key}`, pk: `p_${d.key}`, label: d.label, fmt: f1 }))
    : SKILLS.map(([k, label]) => ({ k, label, fmt: fr }))), [rates]);
  const axPct = (ax, p) => (ax.pk ? (p[ax.pk] ?? 0) : pctOf(ax.k, p[ax.k]));

  /* selection: URL is the source of truth; default = top two by ridge RAPM */
  const defIds = useMemo(() => pool.slice().sort(cmp('r_ridge', 'desc')).slice(0, 2).map(p => p.id), [pool]);
  const ids = useMemo(() => {
    if (route.q.p == null) return defIds;
    return [...new Set(String(route.q.p).split(',').map(s => +s).filter(n => C.byId.has(n)))].slice(0, 3);
  }, [route.q.p, C, defIds]);
  const setIds = next => { location.hash = href(route, 'compare', null, { p: next.join(',') }); };
  const pull = id => { if (!ids.includes(id)) setIds(ids.length < 3 ? [...ids, id] : [...ids.slice(0, 2), id]); };

  const sel = ids.map(id => C.byId.get(id));
  const colors = seriesColors(sel);
  const n = Math.max(sel.length, 1);

  /* nearest neighbors by weighted z-scored distance over FEATS */
  const neighbors = useMemo(() => sel.map(p => {
    const out = [];
    pool.forEach(q => {
      if (q.id === p.id) return;
      let d2 = 0, ws = 0;
      FEATS.forEach(([k, w]) => {
        const a = fv(p, k), b = fv(q, k);
        if (a == null || b == null) return;
        const dz = (a - b) / stats[k].sd;
        d2 += w * dz * dz; ws += w;
      });
      if (ws > 0) out.push([q, Math.sqrt(d2 / ws)]);
    });
    return out.sort((a, b) => a[1] - b[1]).slice(0, 5);
  }), [sel.map(p => p.id).join(','), pool, FEATS, stats]); // eslint-disable-line react-hooks/exhaustive-deps

  /* shot bins per selected team */
  const wantShots = prof.shots && sel.some(p => p.sfga && p.team_id);
  useEffect(() => {
    if (!wantShots) return undefined;
    let live = true;
    const tids = [...new Set(sel.filter(p => p.sfga && p.team_id).map(p => p.team_id))];
    Promise.all(tids.map(t => load(`${C.key}/shots/${t}`).then(d => [t, d])))
      .then(r => { if (live) setShotMap(Object.fromEntries(r)); });
    return () => { live = false; };
  }, [C, ids.join(','), wantShots]); // eslint-disable-line react-hooks/exhaustive-deps

  const gridStyle = { '--cp-cols': n };
  const models = C.meta.models;

  return (
    <>
      <h1>Compare players</h1>
      <p className="lede">Two or three players side by side: ratings across every model, skill shapes on a shared percentile radar, shot profiles, and each player's nearest statistical neighbors. The URL carries the comparison, so copy it to share.</p>

      <div className="bar">
        {sel.map((p, i) => (
          <span key={p.id} className="cp-chip">
            {p.name}
            <button aria-label={`Remove ${p.name}`} onClick={() => setIds(ids.filter(x => x !== p.id))}>×</button>
          </span>
        ))}
        {ids.length < 3 ? <Picker C={C} onPick={pull} /> : null}
        <span className="grow" />
        <span className="count">{ids.length} of 3 slots</span>
      </div>

      {!(rates || prof.skills) || !prof.shots ? (
        <p className="note">This season predates the play-by-play skill and shot data, so this is a ratings-only comparison.</p>
      ) : null}

      {sel.length ? (
        <>
          <div className="cp-grid" style={gridStyle}>
            {sel.map((p, i) => (
              <div key={p.id} className="cp-col">
                <div className="cp-head">
                  {p.hs ? <Img src={headshot(route.l, p.id)} className="cp-hs" /> : <span className="cp-hs" />}
                  <span>
                    <button className="cp-nm" onClick={() => setPid(p.id)} title="Open full player card">{p.name}</button>
                    <div className="cp-sub">
                      {p.team ? <a href={href(route, 'team', p.team_id)}>{p.team.short}</a> : '—'}
                      {[p.pos, p.cls, htStr(p.ht), archName(C, p)].filter(Boolean).map(b => ` · ${b}`).join('')}
                    </div>
                  </span>
                  <button className="cp-x" aria-label={`Remove ${p.name}`} onClick={() => setIds(ids.filter(x => x !== p.id))}>×</button>
                </div>
                <div className="cp-kv">
                  <div><b>{f1(p.mpg)}</b><span>MPG</span></div>
                  <div><b>{f1(p.ppg)}</b><span>PPG</span></div>
                  <div><b>{f1(p.rpg)}</b><span>RPG</span></div>
                  <div><b>{f1(p.apg)}</b><span>APG</span></div>
                  {p.wa != null ? <div><b>{p.wa.toFixed(1)}</b><span>Wins added</span></div> : null}
                </div>
                <table>
                  <thead><tr><th className="l">Model</th><th>Off</th><th>Def</th><th>Total</th></tr></thead>
                  <tbody>
                    {models.map(m => (
                      <tr key={m.key}>
                        <td className="l muted">{m.label.split(' (')[0]}</td>
                        <td><Rv x={p['o_' + m.key]} scale={8} /></td>
                        <td><Rv x={p['d_' + m.key]} scale={8} /></td>
                        <td><b><Rv x={p['r_' + m.key]} scale={8} /></b></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="note">D1 rank {p.rank} of {C.P.length} (ridge) · {p.gp} games, {f0(p.min)} rated minutes.</p>
              </div>
            ))}
          </div>

          {rates || prof.skills ? (
            <>
              <h2>Skills radar</h2>
              <div className="cp-radar-card">
                <Radar sel={sel} colors={colors} axes={AXES} axPct={axPct} />
                <div className="cp-legend">
                  {sel.map((p, i) => (
                    <span key={p.id} className="cp-leg">
                      <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true"><Mark shape={i} x={7} y={7} c={colors[i]} /></svg>
                      {p.name}
                    </span>
                  ))}
                </div>
              </div>
              <div className="tbl-wrap">
                <table>
                  <thead><tr>
                    <th className="l">Skill</th>
                    {sel.map(p => <th key={p.id}>{p.name}</th>)}
                  </tr></thead>
                  <tbody>
                    {AXES.map(ax => (
                      <tr key={ax.k}>
                        <td className="l muted">{ax.label}</td>
                        {sel.map(p => (
                          <td key={p.id}>
                            {ax.pk ? f1(p[ax.k]) : <Rv x={p[ax.k]} scale={4} />}{' '}
                            <span className="muted">({p[ax.k] == null ? '—' : Math.round(axPct(ax, p))})</span>
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {rates ? (
                <p className="note">Each axis is the player's league percentile (players with {prof.rates.min}+ minutes) on that on-floor rate: the player's own counts over the opportunities that occurred while they were on the floor, stabilized toward the league rate for small samples. 100 is always best — turnover percentile is flipped, and usage is a style stat. The table shows the rate (eFG%, usage, AST%, TOV%, ORB%, DRB%, STL% and BLK% in percent; FT rate per 100 FGA) and the percentile. Hover a point for its exact numbers.</p>
              ) : (
                <p className="note">Each axis is the player's league percentile (players with {MIN_FLOOR}+ minutes) on that skill-RAPM — the same regression as RAPM, run on the four factors; positive is always good. The table shows the raw value in percentage points and the percentile. Hover a point for its exact numbers.</p>
              )}
            </>
          ) : null}

          {prof.shots ? (
            <>
              <h2>Shot profile</h2>
              <div className="cp-grid" style={gridStyle}>
                {sel.map(p => {
                  const bins = p.sfga && shotMap[p.team_id] ? shotMap[p.team_id][String(p.id)] : null;
                  return (
                    <div key={p.id} className="cp-col">
                      <div className="cp-kv">
                        <div><b>{f0(p.sfga)}</b><span>Shots charted</span></div>
                        <div><b>{f1(p.sq)}</b><span>Shot quality</span></div>
                        <div><b>{fr(p.sm)}</b><span>Shot-making</span></div>
                        <div><b>{p.sfga ? `${f0(p.rim)} / ${f0(p.mid)} / ${f0(p.thr)}` : '—'}</b><span>% rim / mid / three</span></div>
                      </div>
                      {bins ? <MiniShotChart bins={bins} /> : <p className="note">No charted shots.</p>}
                    </div>
                  );
                })}
              </div>
              <p className="note">Shot quality is the expected eFG% of the shots taken (league average {prof.lg_xefg}); shot-making is actual eFG% minus that. On the charts, bigger dots are more attempts; green is above-expected conversion from that spot, red below.</p>
            </>
          ) : null}

          <h2>Most similar players</h2>
          <div className="cp-grid" style={gridStyle}>
            {sel.map((p, i) => (
              <div key={p.id} className="cp-col">
                <div className="cp-sim-h">Nearest to {p.name}</div>
                <ol className="cp-sim">
                  {neighbors[i].map(([q, d]) => (
                    <li key={q.id}>
                      {q.hs ? <Img src={headshot(route.l, q.id)} className="aw-hs" /> : <span className="aw-hs" />}
                      <span>
                        <button className="cp-sim-nm" onClick={() => pull(q.id)} title="Add to the comparison">{q.name}</button>
                        <div className="cp-sub">{q.team ? q.team.short : ''}{q.cls ? ` · ${q.cls}` : ''} · {fr(q.r_ridge)} RAPM · {f1(q.mpg)} mpg</div>
                      </span>
                      <span className="cp-sim-d" title="Average z-scored feature distance; smaller is more similar">{d.toFixed(2)}z</span>
                    </li>
                  ))}
                </ol>
              </div>
            ))}
          </div>
          <p className="note">
            Similarity is the weighted z-scored distance over{rates ? ` the ${rates.length} on-floor rates (weight 1 each),` : prof.skills ? ' the eight skill-RAPM axes (weight 1 each),' : ''} offensive and defensive RAPM (ridge, weight 1.5 each), minutes per game (1){prof.bio ? ', height (1) and class (0.5)' : ''}, across all {pool.length} players with {MIN_FLOOR}+ minutes; missing features are skipped and the weights renormalized. Smaller is more similar. Clicking a name pulls that player into the comparison (filling an empty slot, or replacing the third column when full).
          </p>
        </>
      ) : (
        <div className="empty">Pick a player above to start a comparison.</div>
      )}

      <PlayerCard C={C} route={route} id={pid} onClose={() => setPid(null)} />
    </>
  );
}
