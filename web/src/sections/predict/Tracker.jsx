/* Pick tracker — the "<l>/tracker" data file (hoops.tracker).
 *
 * The sibling of Model vs. market, and the honest half of it: every pick here
 * was written down in the morning from that day's ratings, before tip, and
 * graded the next day against the line as recorded. Nothing is retro-filled and
 * nothing is regraded, which is exactly why the numbers are smaller than the
 * retrospective scorecard on the market page.
 *
 * League-level payload (like hca.js), so it ignores the season in the URL. */
import { useEffect, useMemo, useState } from 'react';
import { load } from '../../data/loader.js';
import { f1, cls, dayShort, dayLong, timeOf, localDay, LEAGUE_NAME } from '../../lib/format.js';
import { href } from '../../router.js';
import { Logo, Loading, Empty } from '../../components/ui.jsx';
import './sims-market.css';
import './tracker.css';

const pct1 = x => (x == null ? '—' : (x * 100).toFixed(1) + '%');
const units = x => (x == null ? '—' : `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(x).toFixed(2)}u`);
const RESULT = { win: ['Win', 'tk-win'], loss: ['Loss', 'tk-loss'], push: ['Push', 'tk-push'], void: ['No action', 'tk-void'] };

/* The side's own point spread: the home side lays what the home-margin line says. */
const sideSpread = e => (e.side === 'home' ? -e.line_home : e.line_home);
const spreadStr = x => (x === 0 ? 'pk' : `${x > 0 ? '+' : '−'}${Math.abs(x).toFixed(1)}`);
/* Current-season team names when we have them; the name stored at pick time otherwise
 * (a pick from an earlier season still reads correctly). */
const nameOf = (C, id, stored) => (C.tById.has(id) ? C.tById.get(id).short : (stored || String(id)));
const sideName = (C, e) => nameOf(C, e.side_id, e.teams && e.teams[e.side] && e.teams[e.side].name);

export default function Tracker({ C, route }) {
  const [tk, setTk] = useState({ loading: true, data: null });
  useEffect(() => {
    let live = true;
    setTk({ loading: true, data: null });
    load(`${route.l}/tracker`).then(d => { if (live) setTk({ loading: false, data: d }); });
    return () => { live = false; };
  }, [route.l]);

  const split = useMemo(() => {
    const es = (tk.data && tk.data.entries) || [];
    return { pending: es.filter(e => e.status === 'pending'), graded: es.filter(e => e.status === 'graded') };
  }, [tk.data]);

  return (
    <>
      <h1>Pick tracker</h1>
      <p className="lede">
        A forward betting ledger for the {LEAGUE_NAME[route.l].toLowerCase()} model: a pick is recorded in the
        morning, before tip, only when the model and the market disagree by more than 3.5 points (spreads capped
        at ±12) — then graded the next day and never touched again.
      </p>

      {tk.loading ? <Loading /> : !tk.data ? (
        <Empty>The pick ledger hasn't been built for this league yet.</Empty>
      ) : (
        <Body C={C} route={route} d={tk.data} {...split} />
      )}
    </>
  );
}

function Body({ C, route, d, pending, graded }) {
  const m = d.meta;
  const r = d.record;
  const be = m.break_even || 0.524;
  const started = m.start ? dayLong(m.start) : '—';

  return (
    <>
      <div className="tk-rules" role="note">
        <b>Recorded before tip, graded once.</b> Picks are written down each morning from that day's ratings, so
        nothing here was graded by a model that had already seen the result. Spreads are capped at ±{Math.round(m.cap)};
        every pick is one flat unit at {m.price} (a win pays {m.win_units}u, a push refunds). Started {started} —
        earlier games are <b>not</b> retro-filled. The season-to-date scorecard on the{' '}
        <a href={href(route, 'market')}>model-vs-market page</a> covers the same model retrospectively, and runs
        about 14 points better for exactly that reason.
      </div>

      {m.n === 0 ? <Zero /> : (
        <>
          <section className="sm-sec">
            <h2>The record</h2>
            <p className="sm-sub">
              {r.n ? `${r.n} settled ${r.n === 1 ? 'pick' : 'picks'}` : 'Nothing settled yet'}
              {pending.length ? `, ${pending.length} waiting on a final score.` : '.'}
            </p>
            <Headline r={r} be={be} pending={pending.length} />
          </section>

          {d.curve.length > 0 && (
            <section className="sm-sec">
              <h2>Units over time</h2>
              <p className="sm-sub">Running profit and loss, one point per day that settled a pick. Flat 1u bets at {m.price}.</p>
              <div className="tk-chart">
                <Curve curve={d.curve} />
              </div>
            </section>
          )}

          {/* the cuts are all zeros until something settles — show them then */}
          {r.n > 0 && (
            <section className="sm-sec">
              <h2>By disagreement</h2>
              <p className="sm-sub">
                The same settled picks, cut by how far the model was from the line. Bigger disagreements are the
                model's actual claim; the top row is every pick it recorded.
              </p>
              <div className="tk-pair">
                <Buckets rows={d.by_edge} be={be} />
                {d.by_month.length > 0 && <Months rows={d.by_month} />}
              </div>
            </section>
          )}

          {pending.length > 0 && (
            <section className="sm-sec">
              <h2>Pending ({pending.length})</h2>
              <p className="sm-sub">Recorded, not yet played. These count nowhere until there's a final score.</p>
              <Log C={C} route={route} rows={pending} />
            </section>
          )}

          {graded.length > 0 && (
            <section className="sm-sec">
              <h2>Graded picks</h2>
              <p className="sm-sub">Newest first, against the line as it was recorded.</p>
              <Log C={C} route={route} rows={graded} done />
            </section>
          )}
        </>
      )}

      <p className="note tk-foot">
        Lines come from ESPN's listed odds at the moment the pick was recorded, on the home-margin scale (positive =
        home favored). Edge is the model's projected home margin minus that line; the side shown is the one the edge
        points at. Break-even at {m.price} is {pct1(be)}. The ledger is append-only and committed to the repository
        every morning, so a pick cannot be edited after the fact. Generated {dayLong(m.generated)}.
      </p>
    </>
  );
}

/* Designed empty state: the ledger starts empty, and will on the morning of the
 * first slate too, so this has to read as "working" rather than "broken". */
const Zero = () => (
  <div className="placeholder tk-zero">
    <b>No picks recorded yet.</b>
    <p>
      The tracker fills in on the first morning the model finds a lined game inside the ±12 cap — usually a dozen or
      more per league on a full slate. Each one appears here as <i>pending</i> before tip, then flips to a result the
      next morning. Nothing is back-filled from games already played, so the first week will look thin on purpose.
    </p>
  </div>
);

function Headline({ r, be, pending }) {
  const beats = r.win_pct != null && r.win_pct >= be;
  return (
    <div className="sm-tiles">
      <div className="sm-tile">
        <div className="lb">Record (W–L–P)</div>
        <div className="v">{r.w}–{r.l}{r.p ? `–${r.p}` : ''}</div>
        <div className="d">{r.n ? `${r.n} graded` : 'nothing graded yet'}{pending ? ` · ${pending} pending` : ''}</div>
      </div>
      <div className="sm-tile">
        <div className="lb">Units</div>
        <div className={`v ${r.n ? cls(r.units) : ''}`}>{units(r.units)}</div>
        <div className="d">{r.roi == null ? 'at 1u a pick' : `${pct1(r.roi)} per unit risked`}</div>
      </div>
      <div className="sm-tile">
        <div className="lb">Win rate</div>
        <div className={`v ${r.win_pct == null ? '' : beats ? 'num-good' : 'num-bad'}`}>{pct1(r.win_pct)}</div>
        <div className="d">
          {r.win_pct == null ? `break-even is ${pct1(be)}`
            : `${beats ? 'above' : 'below'} the ${pct1(be)} break-even`}
        </div>
      </div>
      <div className="sm-tile">
        <div className="lb">Pushes & no-action</div>
        <div className="v">{r.p + r.void}</div>
        <div className="d">refunded, not counted in the win rate</div>
      </div>
    </div>
  );
}

/* Cumulative units: single series, so no legend — the heading names it. Zero is
 * a hard reference line (profit vs. loss is the whole question), the area is the
 * accent mixed into the surface, and every point carries a hover tooltip. The
 * tables below are the accessible twin. */
function Curve({ curve }) {
  const pts = [[null, 0, 0], ...curve];          // start the line at flat
  const W = 680, H = 230, pl = 46, pr = 52, pt = 16, pb = 30;
  const vals = pts.map(p => p[1]);
  const span = Math.max(1, ...vals.map(Math.abs));
  const hi = Math.max(span * 1.15, 1), lo = -hi;
  const X = i => pl + (pts.length === 1 ? 0 : (i / (pts.length - 1)) * (W - pl - pr));
  const Y = v => pt + (1 - (v - lo) / (hi - lo)) * (H - pt - pb);
  const step = hi <= 2 ? 1 : hi <= 6 ? 2 : hi <= 15 ? 5 : 10;
  const ticks = [];
  for (let t = -Math.floor(hi / step) * step; t <= hi; t += step) ticks.push(t);
  const line = pts.map((p, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('');
  const area = `${line}L${X(pts.length - 1).toFixed(1)},${Y(0).toFixed(1)}L${X(0).toFixed(1)},${Y(0).toFixed(1)}Z`;
  const last = pts[pts.length - 1];
  const dots = pts.length <= 40;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img"
         aria-label={`Cumulative units over time, ending at ${units(last[1])}; exact values in the tables below`}>
      {ticks.map(t => (
        <g key={t}>
          <line x1={pl} x2={W - pr} y1={Y(t)} y2={Y(t)} stroke="var(--border)" strokeWidth="1" />
          <text x={pl - 8} y={Y(t) + 3.5} textAnchor="end" fontSize="10" fill="var(--muted)">
            {t > 0 ? `+${t}` : t}
          </text>
        </g>
      ))}
      <line x1={pl} x2={W - pr} y1={Y(0)} y2={Y(0)} stroke="var(--border-strong)" strokeWidth="1.5" />
      <path d={area} fill="color-mix(in srgb, var(--accent) 14%, transparent)" />
      <path d={line} fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
      {pts.map((p, i) => (i === 0 ? null : (
        <g className="tk-pt" key={p[0]}>
          <title>{`${dayShort(p[0])}: ${units(p[1])} after ${p[2]} ${p[2] === 1 ? 'pick' : 'picks'} that day`}</title>
          <circle cx={X(i)} cy={Y(p[1])} r="12" fill="transparent" />
          {dots && <circle cx={X(i)} cy={Y(p[1])} r="4" fill="var(--accent)" stroke="var(--surface)" strokeWidth="2" />}
        </g>
      )))}
      <text x={X(pts.length - 1) + 9} y={Y(last[1]) + 4} fontSize="11.5" fontWeight="650"
            fill={last[1] > 0 ? 'var(--good)' : last[1] < 0 ? 'var(--bad)' : 'var(--muted)'}>
        {units(last[1])}
      </text>
      {curve.length > 0 && (
        <>
          <text x={X(1)} y={H - 8} textAnchor="middle" fontSize="10" fill="var(--muted)">{dayShort(curve[0][0])}</text>
          {curve.length > 1 && (
            <text x={X(pts.length - 1)} y={H - 8} textAnchor="middle" fontSize="10" fill="var(--muted)">
              {dayShort(curve[curve.length - 1][0])}
            </text>
          )}
        </>
      )}
    </svg>
  );
}

function Buckets({ rows, be }) {
  const max = Math.max(1, ...rows.map(b => b.n));
  return (
    <div className="tbl-wrap">
      <table>
        <thead><tr>
          <th className="l">Model off the line by</th><th>Picks</th><th>W</th><th>L</th><th>P</th>
          <th>Win %</th><th>Units</th>
        </tr></thead>
        <tbody>
          {rows.map(b => (
            <tr key={b.edge}>
              <td className="l">{b.edge === 0 ? 'Any recorded pick' : `≥ ${b.edge} pts`}</td>
              <td>
                <span className="sm-pb">
                  <span className="v">{b.n}</span>
                  <span className="t" aria-hidden="true"><i style={{ width: `${(b.n / max) * 100}%` }} /></span>
                </span>
              </td>
              <td>{b.w}</td><td>{b.l}</td>
              <td>{b.p ? b.p : <span className="muted">0</span>}</td>
              <td className={b.win_pct == null ? '' : b.win_pct >= be ? 'num-good' : 'num-bad'}>{pct1(b.win_pct)}</td>
              <td className={b.n ? cls(b.units) : 'muted'}>{units(b.units)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Months({ rows }) {
  return (
    <div className="tbl-wrap">
      <table>
        <thead><tr><th className="l">Month</th><th>Picks</th><th className="l">Record</th><th>Units</th></tr></thead>
        <tbody>
          {rows.map(mo => (
            <tr key={mo.month}>
              <td className="l">{new Date(mo.month + '-01T12:00:00').toLocaleDateString('en-US', { month: 'long', year: 'numeric' })}</td>
              <td>{mo.n}</td>
              <td className="l">{mo.w}–{mo.l}{mo.p ? `–${mo.p}` : ''}</td>
              <td className={cls(mo.units)}>{units(mo.units)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Log({ C, route, rows, done = false }) {
  /* only link out to games the loaded season actually has (older picks don't) */
  const known = new Set(C.G.map(g => g.id));
  return (
    <div className="tbl-wrap">
      <table>
        <thead><tr>
          <th className="l">Date</th><th className="l">Matchup</th><th className="l">Pick</th>
          <th>Model</th><th>Edge</th>
          {done ? <><th>Final</th><th className="l">Result</th><th>Units</th></> : <th className="l">Tip-off</th>}
        </tr></thead>
        <tbody>
          {rows.map(e => {
            const [word, cn] = RESULT[e.result] || ['—', ''];
            const h = e.teams.home, a = e.teams.away;
            const open = known.has(e.game_id);
            return (
              <tr key={e.game_id} className={open ? 'click' : ''}
                  onClick={open ? () => { location.hash = href(route, 'game', e.game_id); } : undefined}>
                <td className="l muted">{dayShort(e.date)}</td>
                <td className="l">
                  <span className="sm-mu">
                    <Logo id={a.id} /><span className="nm">{nameOf(C, a.id, a.name)}</span>
                    <span className="at">{e.neutral ? 'vs' : '@'}</span>
                    <Logo id={h.id} /><span className="nm">{nameOf(C, h.id, h.name)}</span>
                  </span>
                </td>
                <td className="l"><b>{sideName(C, e)} {spreadStr(sideSpread(e))}</b></td>
                <td className="muted">{nameOf(C, e.model_margin_home >= 0 ? h.id : a.id, e.model_margin_home >= 0 ? h.name : a.name)} by {f1(Math.abs(e.model_margin_home))}</td>
                <td>{f1(Math.abs(e.edge))}</td>
                {done ? (
                  <>
                    <td className="muted">{e.final_away == null ? '—'
                      : `${nameOf(C, e.final_away > e.final_home ? a.id : h.id,
                                  e.final_away > e.final_home ? a.name : h.name)} ${Math.max(e.final_away, e.final_home)}–${Math.min(e.final_away, e.final_home)}`}</td>
                    <td className="l"><span className={`tag ${cn}`}>{word}</span></td>
                    <td className={cls(e.units)}>{units(e.units)}</td>
                  </>
                ) : (
                  <td className="l muted">{dayShort(localDay(e.tip))}, {timeOf(e.tip)}</td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
