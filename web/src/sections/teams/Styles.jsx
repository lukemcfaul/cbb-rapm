/* Style map — every D1 team on one scatter, axes picked from a curated set of
 * style dimensions (four factors + pace + model ratings). Dots are team-colored
 * (the sanctioned non-token color) with a surface ring; quadrant hairlines sit
 * at the league medians with corner labels generated from the axis definitions.
 * Hover = nearest-point card (dense scatter), click = team page, and a
 * collapsed table twin keeps every plotted value reachable without a pointer. */
import { useMemo, useRef, useState } from 'react';
import { strength } from '../../model/project.js';
import { useEdits } from '../../lib/hooks.js';
import { f1, fr, confOf, recStr } from '../../lib/format.js';
import { href, go } from '../../router.js';
import { Logo } from '../../components/ui.jsx';
import './styles-conf.css';

/* the curated axis set. hi/lo are neutral one-phrase descriptors used to
 * auto-name the four quadrants ("Fast & efficient", "Slow & cold-shooting"). */
const AXES = [
  { k: 'pace',   name: 'Pace',                axis: 'Pace — possessions per game',               hi: 'Fast',             lo: 'Slow',            fmt: f1 },
  { k: 'o_efg',  name: 'Off. eFG%',           axis: 'Offensive eFG%',                            hi: 'Efficient',        lo: 'Cold-shooting',   fmt: f1 },
  { k: 'd_efg',  name: 'Def. eFG%',           axis: 'Opponent eFG% — lower is better',           hi: 'Permissive D',     lo: 'Stingy D',        fmt: f1 },
  { k: 'o_orb',  name: 'Off. rebound rate',   axis: 'Offensive rebound rate',                    hi: 'Glass-crashing',   lo: 'One-and-done',    fmt: f1 },
  { k: 'o_tov',  name: 'Turnover rate',       axis: 'Offensive turnover rate — lower is better', hi: 'Turnover-prone',   lo: 'Careful',         fmt: f1 },
  { k: 'd_tov',  name: 'Turnovers forced',    axis: 'Opponent turnover rate',                    hi: 'Turnover-forcing', lo: 'Low-pressure',    fmt: f1 },
  { k: 'o_ftr',  name: 'FT rate',             axis: 'Free-throw attempts per 100 shots',         hi: 'Foul-drawing',     lo: 'Line-shy',        fmt: f1 },
  { k: 'net',    name: 'Rating',              axis: 'Net rating — points per 100 vs. average',   hi: 'Strong',           lo: 'Weak',            fmt: fr },
  { k: 'O',      name: 'Offense',             axis: 'Offense — points added per 100',            hi: 'Potent offense',   lo: 'Limited offense', fmt: fr },
  { k: 'D',      name: 'Defense',             axis: 'Defense — points prevented per 100',        hi: 'Stout defense',    lo: 'Soft defense',    fmt: fr },
  { k: 'margin', name: 'Avg margin',          axis: 'Average scoring margin per game',           hi: 'Winning big',      lo: 'Losing big',      fmt: fr },
];
const axisOf = k => AXES.find(a => a.k === k);

/* geometry (viewBox units; the SVG scales responsively) */
const VW = 920, VH = 600, ML = 56, MR = 18, MT = 24, MB = 48;

function niceTicks(lo, hi, n = 5) {
  const span = hi - lo;
  if (!(span > 0)) return [lo];
  const mag = 10 ** Math.floor(Math.log10(span / n));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}
const median = a => {
  const s = [...a].sort((x, y) => x - y), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

export default function Styles({ C, route }) {
  const editsV = useEdits();
  const [xk, setXk] = useState('pace');
  const [yk, setYk] = useState('o_efg');
  const [confFilter, setConfFilter] = useState('');
  const [q, setQ] = useState('');
  const [hov, setHov] = useState(null);
  const svgRef = useRef(null);

  const confs = useMemo(() => [...new Set(C.T.map(confOf).filter(Boolean))].sort(), [C]);

  /* one datum per team: four-factors VALUES (ff entries are [value, rank] —
   * index 0 is the value), model strength, pace, margin. */
  const data = useMemo(() => {
    const rows = C.T.map(t => {
      const S = strength(C, t.id);
      const g = k => { const f = t.report && t.report.ff && t.report.ff[k]; return f ? f[0] : null; };
      return {
        t, pace: t.pace, margin: t.margin, net: S.net, O: S.O, D: S.D,
        o_efg: g('o_efg'), o_tov: g('o_tov'), o_orb: g('o_orb'), o_ftr: g('o_ftr'),
        d_efg: g('d_efg'), d_tov: g('d_tov'),
      };
    });
    [...rows].sort((a, b) => a.net - b.net).forEach((r, i, arr) => { r.pctl = arr.length > 1 ? i / (arr.length - 1) : 0.5; });
    return rows;
  }, [C, editsV]);

  const X = axisOf(xk), Y = axisOf(yk);
  const plotted = useMemo(() => data.filter(d => d[xk] != null && d[yk] != null && isFinite(d[xk]) && isFinite(d[yk])), [data, xk, yk]);
  const dropped = data.length - plotted.length;

  /* scales, medians, dot positions */
  const geo = useMemo(() => {
    if (!plotted.length) return null;
    const xs = plotted.map(d => d[xk]), ys = plotted.map(d => d[yk]);
    const pad = (lo, hi) => { const p = (hi - lo) * 0.06 || 1; return [lo - p, hi + p]; };
    const [x0, x1] = pad(Math.min(...xs), Math.max(...xs));
    const [y0, y1] = pad(Math.min(...ys), Math.max(...ys));
    const sx = v => ML + (v - x0) / (x1 - x0) * (VW - ML - MR);
    const sy = v => VH - MB - (v - y0) / (y1 - y0) * (VH - MT - MB);
    const pts = plotted
      .map(d => ({ d, cx: sx(d[xk]), cy: sy(d[yk]), r: 3 + d.pctl * 3 }))
      .sort((a, b) => a.d.net - b.d.net); /* better teams draw on top */
    return { sx, sy, x0, x1, y0, y1, pts, mx: median(xs), my: median(ys),
             xt: niceTicks(x0, x1, 6), yt: niceTicks(y0, y1, 5) };
  }, [plotted, xk, yk]);

  /* search highlight: first name match */
  const ql = q.trim().toLowerCase();
  const hit = ql && geo ? geo.pts.find(p => p.d.t.short.toLowerCase().includes(ql)) ||
                          geo.pts.find(p => p.d.t.name.toLowerCase().includes(ql)) : null;

  /* nearest-point hover layer (dense scatter: pointer only has to be closest,
   * never dead-center on a small dot) */
  const toVB = e => {
    const el = svgRef.current;
    if (!el) return null;
    const b = el.getBoundingClientRect();
    if (!b.width || !b.height) return null;
    return { x: (e.clientX - b.left) / b.width * VW, y: (e.clientY - b.top) / b.height * VH };
  };
  const nearest = pos => {
    if (!pos || !geo) return null;
    let best = null, bd = Infinity;
    geo.pts.forEach(p => {
      const dx = p.cx - pos.x, dy = p.cy - pos.y, dd = dx * dx + dy * dy;
      if (dd < bd) { bd = dd; best = p; }
    });
    return best && bd <= 28 * 28 ? best : null;
  };

  /* quadrant corner labels, generated from the axis descriptors */
  const corner = (xw, yw) => `${xw} & ${yw.toLowerCase()}`;

  /* the dots layer is memoized so hover re-renders stay cheap (~360 nodes) */
  const dots = useMemo(() => {
    if (!geo) return null;
    return geo.pts.map(p => {
      const { t } = p.d;
      const dim = confFilter && t.conf !== confFilter;
      return (
        <g key={t.id} className={`st-g${dim ? ' dim' : ''}`}>
          <circle className="st-dot" cx={p.cx} cy={p.cy} r={p.r} fill={t.color ? '#' + t.color : 'var(--chart-h)'} />
          {t.ap ? (
            <text className="st-lab" textAnchor="middle"
                  x={Math.max(ML + 12, Math.min(VW - MR - 12, p.cx))} y={p.cy - p.r - 3}>{t.short}</text>
          ) : null}
        </g>
      );
    });
  }, [geo, confFilter]);

  /* extremes strip: the edges of D1, straight from the plotted dataset */
  const extremes = useMemo(() => {
    const defs = [
      ['Fastest', 'pace', 'max'], ['Slowest', 'pace', 'min'],
      ['Best shooting', 'o_efg', 'max'], ['Stingiest shot defense', 'd_efg', 'min'],
      ['Most turnover-forcing', 'd_tov', 'max'], ['Most careful with the ball', 'o_tov', 'min'],
      ['Owns the offensive glass', 'o_orb', 'max'], ['Lives at the line', 'o_ftr', 'max'],
    ];
    return defs.map(([lb, k, mode]) => {
      const pool = data.filter(d => d[k] != null && isFinite(d[k]));
      if (!pool.length) return null;
      const d = pool.reduce((a, b) => (mode === 'max' ? b[k] > a[k] : b[k] < a[k]) ? b : a);
      return { lb, d, ax: axisOf(k) };
    }).filter(Boolean);
  }, [data]);

  const hovCard = hov && geo ? (
    <div className={`st-card${hov.cx > VW * 0.72 ? ' flip' : ''}`}
         style={{ left: `${hov.cx / VW * 100}%`, top: `${hov.cy / VH * 100}%` }}>
      <div className="hd"><Logo id={hov.d.t.id} />{hov.d.t.ap ? <span className="tag ap">{hov.d.t.ap}</span> : null}{hov.d.t.short}</div>
      <div className="sub">{hov.d.t.conf} · {recStr(hov.d.t)}</div>
      <div className="kv"><span>{X.name}</span><b>{X.fmt(hov.d[xk])}</b></div>
      <div className="kv"><span>{Y.name}</span><b>{Y.fmt(hov.d[yk])}</b></div>
      <div className="kv"><span>Rating</span><b>{fr(hov.d.net)}</b></div>
    </div>
  ) : null;

  const twin = [...plotted].sort((a, b) => b.net - a.net);

  return (
    <>
      <h1>Style map</h1>
      <p className="lede">Every D1 team on one chart. Pick any two style dimensions — pace, the four factors on either end, or the model's ratings — and see who plays fast, who grinds, who lives at the line, and where the contenders cluster. Click a dot to open the team.</p>

      <div className="bar">
        <label>X axis{' '}
          <select value={xk} onChange={e => setXk(e.target.value)} aria-label="X axis">
            {AXES.map(a => <option key={a.k} value={a.k}>{a.name}</option>)}
          </select>
        </label>
        <label>Y axis{' '}
          <select value={yk} onChange={e => setYk(e.target.value)} aria-label="Y axis">
            {AXES.map(a => <option key={a.k} value={a.k}>{a.name}</option>)}
          </select>
        </label>
        <label>Conference{' '}
          <select value={confFilter} onChange={e => setConfFilter(e.target.value)}>
            <option value="">All</option>
            {confs.map(c => <option key={c}>{c}</option>)}
          </select>
        </label>
        <input type="search" placeholder="Highlight a team" value={q} aria-label="Highlight a team" onChange={e => setQ(e.target.value)} />
        <span className="grow" />
        <span className="count">{plotted.length} teams{dropped ? ` · ${dropped} hidden (no four-factors data yet)` : ''}</span>
      </div>

      {!geo ? <div className="empty">No teams have both of these numbers yet.</div> : (
        <div className="st-wrap">
          <div className="st-plot">
            <svg ref={svgRef} viewBox={`0 0 ${VW} ${VH}`} role="img"
                 aria-label={`Scatter of ${plotted.length} D1 teams: ${X.axis} against ${Y.axis}. The table below lists every value.`}
                 style={{ cursor: hov ? 'pointer' : 'default' }}
                 onPointerMove={e => setHov(nearest(toVB(e)))}
                 onPointerLeave={() => setHov(null)}
                 onClick={e => { const n = nearest(toVB(e)); if (n) go(route, 'team', n.d.t.id); }}>
              {/* grid */}
              {geo.xt.map(v => <line key={`gx${v}`} x1={geo.sx(v)} x2={geo.sx(v)} y1={MT} y2={VH - MB} stroke="var(--border)" strokeWidth="1" />)}
              {geo.yt.map(v => <line key={`gy${v}`} x1={ML} x2={VW - MR} y1={geo.sy(v)} y2={geo.sy(v)} stroke="var(--border)" strokeWidth="1" />)}
              {/* median hairlines → quadrants */}
              <line x1={geo.sx(geo.mx)} x2={geo.sx(geo.mx)} y1={MT} y2={VH - MB} stroke="var(--border-strong)" strokeWidth="1" />
              <line x1={ML} x2={VW - MR} y1={geo.sy(geo.my)} y2={geo.sy(geo.my)} stroke="var(--border-strong)" strokeWidth="1" />
              {/* quadrant corner labels, auto-named from the axes */}
              <text className="st-corner" x={VW - MR - 8} y={MT + 14} textAnchor="end">{corner(X.hi, Y.hi)}</text>
              <text className="st-corner" x={ML + 8} y={MT + 14}>{corner(X.lo, Y.hi)}</text>
              <text className="st-corner" x={VW - MR - 8} y={VH - MB - 8} textAnchor="end">{corner(X.hi, Y.lo)}</text>
              <text className="st-corner" x={ML + 8} y={VH - MB - 8}>{corner(X.lo, Y.lo)}</text>
              {/* axes */}
              <line x1={ML} x2={VW - MR} y1={VH - MB} y2={VH - MB} stroke="var(--border-strong)" strokeWidth="1" />
              {geo.xt.map(v => <text key={`tx${v}`} className="st-tick" x={geo.sx(v)} y={VH - MB + 15} textAnchor="middle">{String(v)}</text>)}
              {geo.yt.map(v => <text key={`ty${v}`} className="st-tick" x={ML - 7} y={geo.sy(v) + 3.5} textAnchor="end">{String(v)}</text>)}
              <text className="st-axis" x={ML + (VW - ML - MR) / 2} y={VH - 8} textAnchor="middle">{X.axis}</text>
              <text className="st-axis" x={14} y={MT + (VH - MT - MB) / 2} textAnchor="middle"
                    transform={`rotate(-90 14 ${MT + (VH - MT - MB) / 2})`}>{Y.axis}</text>
              {/* dots */}
              {dots}
              {/* search highlight: bigger accent ring + label */}
              {hit ? (
                <g>
                  <circle cx={hit.cx} cy={hit.cy} r={hit.r + 4.5} fill="none" stroke="var(--accent)" strokeWidth="2" />
                  <text className="st-lab" textAnchor="middle" x={Math.max(ML + 12, Math.min(VW - MR - 12, hit.cx))} y={hit.cy - hit.r - 9}>{hit.d.t.short}</text>
                </g>
              ) : null}
              {/* hover ring */}
              {hov ? <circle cx={hov.cx} cy={hov.cy} r={hov.r + 3.5} fill="none" stroke="var(--text-2)" strokeWidth="1.5" /> : null}
            </svg>
            {hovCard}
          </div>
          <div className="st-foot">
            Hairlines mark the D1 medians ({X.name} {X.fmt(geo.mx)}, {Y.name} {Y.fmt(geo.my)}); bigger dots are better teams by net rating. AP top-25 teams are labeled. Hover for exact values, click to open a team.
          </div>
        </div>
      )}

      <h2>The edges of D1</h2>
      <div className="st-ext">
        {extremes.map(({ lb, d, ax }) => (
          <div className="row" key={lb}>
            <span className="lb">{lb}</span>
            <Logo id={d.t.id} />
            <a className="nm" href={href(route, 'team', d.t.id)}>{d.t.short}</a>
            <span className="v">{ax.fmt(d[ax.k])} {ax.name.toLowerCase()}</span>
          </div>
        ))}
      </div>

      <details className="st-twin">
        <summary>Table view — every plotted team</summary>
        <div className="tbl-wrap">
          <table>
            <thead><tr><th className="l">Team</th><th className="l">Conf</th><th>{X.name}</th><th>{Y.name}</th><th>Rating</th></tr></thead>
            <tbody>
              {twin.map(d => (
                <tr key={d.t.id} className="click" onClick={() => go(route, 'team', d.t.id)}>
                  <td className="l"><span className="who"><Logo id={d.t.id} /><span className="nm">{d.t.ap ? <span className="tag ap">{d.t.ap}</span> : null}{d.t.short}</span></span></td>
                  <td className="l muted">{d.t.conf}</td>
                  <td>{X.fmt(d[xk])}</td>
                  <td>{Y.fmt(d[yk])}</td>
                  <td>{fr(d.net)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <p className="note">Four-factors numbers are season totals (eFG%, turnover rate, offensive rebound rate, and FT attempts per 100 shots, on both ends); rating, offense, and defense come from the site's player-based projection model and react to injuries you mark. Defensive columns are what opponents do, so lower is better there.</p>
    </>
  );
}
