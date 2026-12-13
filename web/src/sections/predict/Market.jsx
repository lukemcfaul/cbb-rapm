/* Model vs. market — the "<l>/<s>/marketeval" data file (docs/SCHEMAS.md).
 * The season-to-date scorecard is RETROSPECTIVE (ratings trained on the graded
 * games) and is labeled as such; the honest out-of-sample history lives on the
 * About page. The edge board is the one genuine live comparison. */
import { useEffect, useMemo, useState } from 'react';
import { load } from '../../data/loader.js';
import { f1, fr, cls, pct, label, localDay, dayShort, dayLong, timeOf, teamName, LEAGUE_NAME } from '../../lib/format.js';
import { href } from '../../router.js';
import { Logo, Loading, Empty } from '../../components/ui.jsx';
import './sims-market.css';

const pct1 = x => x == null ? '—' : (x * 100).toFixed(1) + '%';

export default function Market({ C, route }) {
  const [mkt, setMkt] = useState({ loading: true, data: null });
  useEffect(() => {
    let live = true;
    setMkt({ loading: true, data: null });
    load(`${C.l}/${C.s}/marketeval`).then(d => { if (live) setMkt({ loading: false, data: d }); });
    return () => { live = false; };
  }, [C]);

  const edges = useMemo(() => {
    const e = mkt.data && mkt.data.edges;
    if (!e || !e.rows.length) return [];
    return e.rows.map(a => Object.fromEntries(e.cols.map((c, i) => [c, a[i]])));
  }, [mkt.data]);

  return (
    <>
      <h1>Model vs. market</h1>
      <p className="lede">
        Where the projection model and the betting market disagree on {LEAGUE_NAME[route.l]} {label(route.s)} games —
        today's biggest gaps against the posted lines, plus a season-to-date scorecard and a calibration check on the
        model's win probabilities.
      </p>

      {mkt.loading ? <Loading /> : !mkt.data ? (
        <Empty>Market evaluation is generated for the current season. There's nothing to compare for {LEAGUE_NAME[route.l]} {label(route.s)}.</Empty>
      ) : (
        <MarketBody C={C} route={route} data={mkt.data} edges={edges} />
      )}
    </>
  );
}

function MarketBody({ C, route, data, edges }) {
  const m = data.meta;
  const maxEdge = edges.length ? Math.max(...edges.map(e => Math.abs(e.edge))) : 1;
  const books = [...new Set(edges.map(e => e.book).filter(Boolean))];

  return (
    <>
      {m.retrospective && (
        <div className="sm-caveat" role="note">
          <b>Retrospective — not a betting record.</b> The scorecard below grades the model on the very games its
          ratings were trained on, which flatters every number. The honest test is the out-of-sample monthly
          model-vs-line history on the <a href={href(route, 'about')}>About page</a> — and that backtest found
          <b> no betting edge</b> over the closing line. The edge board, by contrast, is a genuine live comparison
          on games not yet played — and every pick it implies is written down before tip on the{' '}
          <a href={href(route, 'tracker')}>pick tracker</a>, which is the record that actually counts.
        </div>
      )}

      <section className="sm-sec">
        <h2>Edge board</h2>
        <p className="sm-sub">Upcoming games where the model and the current line disagree most. Positive edge = the model likes that team against the spread by that many points.</p>
        {edges.length === 0 ? (
          <Empty>No posted lines to compare right now — sportsbooks list games about a day ahead, so check back on game day (the board is also empty in the offseason).</Empty>
        ) : (
          <>
            <div className="tbl-wrap">
              <table>
                <thead><tr>
                  <th className="l">Matchup</th><th className="l">Tip-off</th><th>Line</th><th>Model margin</th>
                  <th>Edge</th><th>Model win prob</th><th>O/U</th><th>Model total</th>
                </tr></thead>
                <tbody>
                  {edges.map(e => {
                    const side = e.edge > 0 ? e.home : e.away;
                    const fav = e.wp >= 0.5 ? e.home : e.away;
                    return (
                      <tr key={e.id} className="click" onClick={() => { location.hash = href(route, 'game', e.id); }}>
                        <td className="l">
                          <span className="sm-mu">
                            <Logo id={e.away} /><span className="nm">{teamName(C, e.away)}</span>
                            <span className="at">{e.neutral ? 'vs' : '@'}</span>
                            <Logo id={e.home} /><span className="nm">{teamName(C, e.home)}</span>
                          </span>
                        </td>
                        <td className="l muted">{dayShort(localDay(e.date))}, {timeOf(e.date)}</td>
                        <td>{e.spread === 0 ? 'pick’em' : `${teamName(C, e.spread > 0 ? e.home : e.away)} −${Math.abs(e.spread).toFixed(1)}`}</td>
                        <td>{teamName(C, e.model >= 0 ? e.home : e.away)} by {f1(Math.abs(e.model))}</td>
                        <td>
                          <span className="sm-pb">
                            <span className="v"><b>{teamName(C, side)}</b> +{f1(Math.abs(e.edge))}</span>
                            <span className="t" aria-hidden="true"><i style={{ width: `${(Math.abs(e.edge) / maxEdge) * 100}%` }} /></span>
                          </span>
                        </td>
                        <td>{teamName(C, fav)} {pct(e.wp >= 0.5 ? e.wp : 1 - e.wp)}</td>
                        <td>{e.total == null ? <span className="muted">—</span> : f1(e.total)}</td>
                        <td>{f1(e.mtotal)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p className="note">Open a game to see the full projection and mark injuries. Lines{books.length ? ` from ${books.join(', ')}` : ''}; the board holds the 25 largest gaps, usually today's and tomorrow's games.</p>
          </>
        )}
      </section>

      <section className="sm-sec">
        <h2>Season-to-date scorecard{m.retrospective ? <span className="sm-retro">retrospective</span> : null}</h2>
        <p className="sm-sub">
          How the model would have graded on the {m.n_lined.toLocaleString()} completed games that had a listed line —
          with the caveat above: the ratings already knew these results.
        </p>

        {data.ats && data.ats.length ? (
          <div className="tbl-wrap" style={{ maxWidth: 640 }}>
            <table>
              <thead><tr>
                <th className="l">Against the spread</th><th>Bets</th><th>W</th><th>L</th><th>Push</th><th>Cover %</th>
              </tr></thead>
              <tbody>
                {data.ats.map(a => (
                  <tr key={a.edge}>
                    <td className="l">{a.edge === 0 ? 'Any lined game' : `Model disagrees by ≥ ${a.edge} pts`}</td>
                    <td>{a.bets}</td><td>{a.wins}</td><td>{a.losses}</td>
                    <td>{a.pushes ? a.pushes : <span className="muted">0</span>}</td>
                    <td>{a.pct == null ? <span className="muted">—</span> : (
                      <span className="sm-pb">
                        <span className="v">{pct1(a.pct)}</span>
                        <span className="t" aria-hidden="true"><i style={{ width: `${a.pct * 100}%` }} /></span>
                      </span>
                    )}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="note">Fewer than 10 lined finals so far — the ATS breakdown appears once there's a real sample.</p>
        )}

        {data.su && (
          <div className="sm-tiles">
            <div className="sm-tile">
              <div className="lb">Model picked the winner</div>
              <div className="v">{pct1(data.su.model.pct)}</div>
              <div className="d">{data.su.model.correct.toLocaleString()} of {data.su.model.n.toLocaleString()} lined games</div>
            </div>
            <div className="sm-tile">
              <div className="lb">Market favorite won</div>
              <div className="v">{pct1(data.su.market.pct)}</div>
              <div className="d">{data.su.market.correct.toLocaleString()} of {data.su.market.n.toLocaleString()} lined games</div>
            </div>
            <div className="sm-tile">
              <div className="lb">Head-to-head on disagreements</div>
              <div className="v">{pct1(data.su.disagree.pct)}</div>
              <div className="d">model right in {data.su.disagree.model_right} of {data.su.disagree.n} opposite picks</div>
            </div>
          </div>
        )}

        {data.err && (
          <div className="sm-tiles">
            <div className="sm-tile">
              <div className="lb">Model avg miss (MAE)</div>
              <div className="v">{data.err.model.mae.toFixed(2)}<small>pts</small></div>
              <div className={`d ${data.err.model.mae <= data.err.line.mae ? 'num-good' : 'num-bad'}`}>
                {fr(data.err.line.mae - data.err.model.mae)} vs the line's {data.err.line.mae.toFixed(2)}
              </div>
            </div>
            <div className="sm-tile">
              <div className="lb">Model RMSE</div>
              <div className="v">{data.err.model.rmse.toFixed(2)}<small>pts</small></div>
              <div className={`d ${data.err.model.rmse <= data.err.line.rmse ? 'num-good' : 'num-bad'}`}>
                {fr(data.err.line.rmse - data.err.model.rmse)} vs the line's {data.err.line.rmse.toFixed(2)}
              </div>
            </div>
            <div className="sm-tile">
              <div className="lb">Lined finals graded</div>
              <div className="v">{data.err.n.toLocaleString()}</div>
              <div className="d">of {m.n_final.toLocaleString()} completed D1 games</div>
            </div>
          </div>
        )}
        {(data.su || data.err) ? <p className="note">Margin errors are against the final home margin; a positive “vs the line” delta means the model missed by less. Break-even ATS at standard −110 juice is 52.4% — see the caveat above before reading anything into these.</p> : null}
      </section>

      <section className="sm-sec">
        <h2>Calibration</h2>
        <p className="sm-sub">
          Predicted home win probability vs. how often the home team actually won, over all {m.n_final.toLocaleString()} completed
          D1-vs-D1 games in 10 buckets. Well-calibrated points sit on the diagonal.
        </p>
        <div className="sm-cal">
          <div className="sm-plot">
            <CalPlot cal={data.cal} />
            <div className="cap">Point size = games in the bucket. Hover a point for exact numbers; the table has them all.</div>
          </div>
          <div className="tbl-wrap">
            <table>
              <thead><tr>
                <th className="l">Predicted</th><th>Games</th><th>Avg predicted</th><th>Actual</th><th>Act − pred</th>
              </tr></thead>
              <tbody>
                {data.cal.map(b => (
                  <tr key={b.lo}>
                    <td className="l">{Math.round(b.lo * 100)}–{Math.round(b.hi * 100)}%</td>
                    <td>{b.n}</td>
                    <td>{b.pred == null ? <span className="muted">—</span> : pct1(b.pred)}</td>
                    <td>{b.act == null ? <span className="muted">—</span> : pct1(b.act)}</td>
                    <td className={b.pred == null ? '' : cls((b.act - b.pred) * 100)}>
                      {b.pred == null ? <span className="muted">—</span> : `${fr((b.act - b.pred) * 100)} pp`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      <p className="note" style={{ marginTop: 18 }}>
        Lines are {m.line_source}; minutes assume {m.minutes}. Spreads are on the home-margin scale (positive = home
        favored). Generated {dayLong(m.generated)} with the {m.model === 'prior' ? 'ridge-plus-prior' : m.model} ratings
        (margin SD ±{f1(m.sd)} pts).
      </p>
    </>
  );
}

/* Calibration scatter: single series (accent), diagonal reference hairline,
 * point area by bucket count, 2px surface ring on every marker, oversized
 * transparent hit targets carrying the tooltip. Table twin sits beside it. */
function CalPlot({ cal }) {
  const pts = cal.filter(b => b.n > 0 && b.pred != null && b.act != null);
  if (!pts.length) return <Empty>No completed games yet.</Empty>;
  const maxN = Math.max(...pts.map(b => b.n));
  const W = 340, H = 320, pl = 46, pr = 14, pt = 12, pb = 40;
  const X = v => pl + v * (W - pl - pr);
  const Y = v => pt + (1 - v) * (H - pt - pb);
  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img"
         aria-label="Calibration plot of predicted vs actual home win rate; exact values in the adjacent table">
      {ticks.map(t => (
        <g key={t}>
          <line x1={X(t)} x2={X(t)} y1={Y(0)} y2={Y(1)} stroke="var(--border)" strokeWidth="1" />
          <line x1={X(0)} x2={X(1)} y1={Y(t)} y2={Y(t)} stroke="var(--border)" strokeWidth="1" />
          <text x={X(t)} y={Y(0) + 14} textAnchor="middle" fontSize="10" fill="var(--muted)">{Math.round(t * 100)}%</text>
          <text x={X(0) - 6} y={Y(t) + 3.5} textAnchor="end" fontSize="10" fill="var(--muted)">{Math.round(t * 100)}%</text>
        </g>
      ))}
      <line x1={X(0)} x2={X(0)} y1={Y(0)} y2={Y(1)} stroke="var(--border-strong)" strokeWidth="1" />
      <line x1={X(0)} x2={X(1)} y1={Y(0)} y2={Y(0)} stroke="var(--border-strong)" strokeWidth="1" />
      <line x1={X(0)} x2={X(1)} y1={Y(0)} y2={Y(1)} stroke="var(--border-strong)" strokeWidth="1" />
      <text x={X(0.62)} y={Y(0.62) - 7} textAnchor="middle" fontSize="9.5" fill="var(--muted)"
            transform={`rotate(-41 ${X(0.62)} ${Y(0.62) - 7})`}>perfectly calibrated</text>
      {pts.map(b => {
        const r = 4 + 7 * Math.sqrt(b.n / maxN);
        return (
          <g className="pt" key={b.lo}>
            <title>{`Predicted ${Math.round(b.lo * 100)}–${Math.round(b.hi * 100)}%: ${b.n} games · avg predicted ${(b.pred * 100).toFixed(1)}% · actual ${(b.act * 100).toFixed(1)}%`}</title>
            <circle cx={X(b.pred)} cy={Y(b.act)} r={Math.max(13, r + 6)} fill="transparent" />
            <circle cx={X(b.pred)} cy={Y(b.act)} r={r} fill="var(--accent)" stroke="var(--surface)" strokeWidth="2" />
          </g>
        );
      })}
      <text x={(X(0) + X(1)) / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--text-2)">Predicted home win probability</text>
      <text x={12} y={(Y(0) + Y(1)) / 2} textAnchor="middle" fontSize="10.5" fill="var(--text-2)"
            transform={`rotate(-90 12 ${(Y(0) + Y(1)) / 2})`}>Actual home-win rate</text>
    </svg>
  );
}
