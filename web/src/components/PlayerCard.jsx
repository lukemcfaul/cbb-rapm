/* Player card modal — faithful port of legacy openPlayer()/shotChart() (app.js:840).
 * Renders a <dialog> once the extra data files (trends, history, shots) arrive,
 * exactly as the legacy app awaited them before showModal(). */
import { useEffect, useRef, useState } from 'react';
import { load } from '../data/loader.js';
import { href } from '../router.js';
import { fr, f0, f1, cls, label, dayShort, headshot } from '../lib/format.js';
import { Img, Rv } from './ui.jsx';
import { GROUP_LABEL, posGroup, posPools, pctIn, pctMode, setPctMode } from './percentiles.js';
import './playercard.css';

/* legacy skill-RAPM columns: same regression as RAPM run on the four factors.
 * Kept for seasons whose data predates the on-floor rates (meta.profile.rates). */
export const SKILLS = [['o_efg', 'Shooting'], ['o_tov', 'Ball security'], ['o_orb', 'Off. rebounding'], ['o_ftr', 'Drawing fouls'],
  ['d_efg', 'Shot defense'], ['d_tov', 'Forcing turnovers'], ['d_reb', 'Def. rebounding'], ['d_ftr', 'Not fouling']];

/* on-floor rate skills: meta.profile.rates.list drives keys, labels and units
 * (values are p['r_'+key], league percentiles p['p_'+key], 100 = best). */
export const ratesOf = C => {
  const r = (C.meta.profile || {}).rates;
  return r && r.list && r.list.length ? r.list : null;
};

/* a position group smaller than this gets a muted "n=" note on the card */
const SMALL_GROUP = 20;

/* "vs all" / "vs guards" segmented control for the card's percentile section.
 * Disabled, with the reason, when no position is listed for the player. */
const PctToggle = ({ grp, mode, onMode, n }) => {
  const why = grp ? undefined : 'No position listed for this player, so only league-wide percentiles are available.';
  return (
    <span className="pl-pctmode" title={why}>
      <span className="seg">
        <button type="button" aria-pressed={mode === 'all'} onClick={() => onMode('all')}>vs all</button>
        <button type="button" aria-pressed={mode === 'pos'} disabled={!grp} title={why}
                onClick={() => onMode('pos')}>vs {grp ? GROUP_LABEL[grp] : 'position'}</button>
      </span>
      {grp && mode === 'pos' && n < SMALL_GROUP ? <span className="muted">n={n}</span> : null}
    </span>
  );
};

/* rate value + league-percentile bar: bar length = percentile; green/red above/
 * below the league median, neutral accent for style stats (hib = 0, e.g. usage) */
export const RatePct = ({ v, pct, hib }) =>
  v == null ? <span className="muted">—</span> : (
    <span className="rv" title={pct != null ? `${Math.round(pct)}th percentile` : undefined}>
      {f1(v)}
      <i style={{ width: pct != null ? Math.max((pct / 100) * 42, 2) : 0,
                  background: hib === 0 ? 'var(--accent)' : pct >= 50 ? 'var(--good)' : 'var(--bad)' }} />
    </span>
  );
export const htStr = h => h ? `${Math.floor(h / 12)}'${Math.round(h % 12)}"` : '';
export const archName = (C, p) => { const a = (C.meta.profile.archetypes || [])[p.arch]; return a ? a.name : ''; };

/* shot chart: 2.5 ft bins on a half court, hoop at (25, 0); dot size = attempts, color = makes vs expected */
function ShotChart({ bins }) {
  const S = 6, NX = 20, CELL = 2.5, W = 50 * S, H = 35 * S, Y = y => (y + 5) * S;
  const max = Math.max(...bins.map(b => b[1]));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: W, display: 'block' }} role="img" aria-label="Shot chart">
      <rect x=".5" y=".5" width={W - 1} height={H - 1} fill="var(--surface)" stroke="var(--border-strong)" />
      <rect x={19 * S} y="0" width={12 * S} height={Y(13.75)} fill="none" stroke="var(--border-strong)" />
      <path d={`M ${(25 - 21.65) * S} 0 L ${(25 - 21.65) * S} ${Y(4.7)} A ${22.15 * S} ${22.15 * S} 0 0 0 ${(25 + 21.65) * S} ${Y(4.7)} L ${(25 + 21.65) * S} 0`}
            fill="none" stroke="var(--border-strong)" />
      <circle cx={25 * S} cy={Y(0)} r={0.75 * S} fill="none" stroke="var(--accent)" strokeWidth="1.5" />
      <line x1={22 * S} x2={28 * S} y1={Y(-1.2)} y2={Y(-1.2)} stroke="var(--chart-h)" strokeWidth="1.5" />
      {bins.map(([c, a, m, x10], i) => {
        const cx = ((c % NX) + .5) * CELL * S, cy = (Math.floor(c / NX) + .5) * CELL * S;
        const d = (m - x10 / 10) / a;
        const col = a < 3 ? 'var(--chart-a)' : d > .08 ? 'var(--good)' : d < -.08 ? 'var(--bad)' : 'var(--chart-a)';
        return (
          <circle key={i} cx={cx} cy={cy} r={Math.max(2, 7 * Math.sqrt(a / max))} fill={col} fillOpacity=".8">
            <title>{m} of {a} made; {(x10 / 10).toFixed(1)} expected</title>
          </circle>
        );
      })}
    </svg>
  );
}

/* Usage: hold a player id in state; render <PlayerCard C route id onClose>.
 * id == null (or an unknown id, e.g. a transfer with no rating) renders nothing. */
export default function PlayerCard({ C, route, id, onClose }) {
  const p = id != null ? C.byId.get(id) : null;
  const prof = C.meta.profile || {};
  const wantShots = !!(p && prof.shots && p.team_id && p.sfga);
  const [data, setData] = useState(null);
  const [mode, setMode] = useState(pctMode);   /* 'all' | 'pos', kept for the session */
  const ref = useRef(null);
  const onMode = m => { setPctMode(m); setMode(m); };

  useEffect(() => {
    if (!p) return undefined;
    let live = true;
    setData(null);
    Promise.all([
      load(`${C.key}/trends`),
      load(`${route.l}/history`),
      wantShots ? load(`${C.key}/shots/${p.team_id}`) : null,
      load('index'),
    ]).then(r => { if (live) setData(r); });
    return () => { live = false; };
  }, [C, route.l, id]); // eslint-disable-line react-hooks/exhaustive-deps

  /* open as soon as the dialog exists (data loaded), like legacy showModal() */
  useEffect(() => {
    const dlg = ref.current;
    if (dlg && !dlg.open) dlg.showModal();
  });

  if (!p || !data) return null;
  const [trends, hist, shots, INDEX] = data;
  const models = C.meta.models;
  const tr = trends && trends.players[String(id)];
  const h = hist && hist[String(id)];
  const bins = shots && shots[String(id)];
  const arch = (prof.archetypes || [])[p.arch];
  const seasons = (INDEX && INDEX.seasons[route.l]) || [];
  const rates = ratesOf(C);

  /* percentiles: the payload stores league-wide ones (p_* and the prospect
   * score); the position-relative set is ranked here over the same qualified
   * pool, restricted to the player's group. The toggle lives in the rates
   * section, so position mode only applies when that section is on screen. */
  const hasRates = !!(rates && rates.some(d => p['r_' + d.key] != null));
  const grp = posGroup(p);
  const metrics = (rates || []).map(d => ({ val: 'r_' + d.key, pct: 'p_' + d.key, hib: d.hib }))
    .concat([{ val: 'pro', pct: 'pro', hib: 1 }]);
  const usePos = hasRates && !!grp && mode === 'pos';
  const pools = usePos ? posPools(C, metrics)[grp] : null;
  const groupN = pools ? pools.n : 0;
  const scope = usePos ? `among ${GROUP_LABEL[grp]} (n=${groupN})` : 'league-wide';
  const posPct = (key, v, hib) => (v == null ? null : pctIn(pools.cols[key], v, hib));
  const proPct = usePos && p.pro != null ? posPct('pro', p.pro, 1) : p.pro;

  const bio = [
    p.team ? <a key="t" href={href(route, 'team', p.team_id)}>{p.team.short}</a> : null,
    p.jersey ? `#${p.jersey}` : null,
    p.pos || null, p.cls || null, htStr(p.ht) || null,
  ].filter(Boolean);

  return (
    <dialog className="pl-dlg" ref={ref} onClose={onClose}
            onClick={e => { if (e.target === e.currentTarget) e.currentTarget.close(); }}>
      <div className="pl-md">
        <button className="pl-x" aria-label="Close" onClick={() => ref.current && ref.current.close()}>×</button>
        <div className="pl-md-h">
          {p.hs ? <Img src={headshot(route.l, id)} alt={p.name} /> : null}
          <div>
            <div className="pl-nm">{p.name}</div>
            <div className="muted">{bio.map((b, i) => <span key={i}>{i ? ' · ' : ''}{b}</span>)}</div>
            {arch ? <div className="pl-small"><b>{arch.name}</b> <span className="muted">{arch.blurb}</span></div> : null}
          </div>
        </div>
        <div className="pl-kv">
          <div><b>{f1(p.mpg)}</b><span>Minutes</span></div>
          <div><b>{f1(p.ppg)}</b><span>Points</span></div>
          <div><b>{f1(p.rpg)}</b><span>Rebounds</span></div>
          <div><b>{f1(p.apg)}</b><span>Assists</span></div>
          {p.wa != null ? <div><b>{p.wa.toFixed(1)}</b><span>Wins added</span></div> : null}
          {p.pro != null ? (
            <div title={`Prospect score percentile ${scope}`}>
              <b>{f0(proPct)}</b><span>Prospect score{usePos ? ` (vs ${GROUP_LABEL[grp]})` : ''}</span>
            </div>
          ) : null}
        </div>
        <h3>Ratings, points per 100 possessions</h3>
        <table><thead><tr><th className="l">Model</th><th>Offense</th><th>Defense</th><th>Total</th></tr></thead><tbody>
          {models.map(m => (
            <tr key={m.key}><td className="l">{m.label}</td>
              <td><Rv x={p['o_' + m.key]} scale={8} /></td><td><Rv x={p['d_' + m.key]} scale={8} /></td>
              <td><b><Rv x={p['r_' + m.key]} scale={8} /></b></td></tr>
          ))}
        </tbody></table>
        <p className="note">{p.gp} games, {f0(p.min)} rated minutes. D1 rank {p.rank} of {C.P.length} (ridge).
          {p.low ? ' Under 200 minutes, so the regression keeps this rating close to average.' : ''}</p>

        {hasRates ? (
          <>
            <div className="pl-h3row">
              <h3>Skills: on-floor rates</h3>
              <PctToggle grp={grp} mode={mode} onMode={onMode} n={groupN} />
            </div>
            <table><thead><tr><th className="l">Skill</th><th>Rate</th>
              <th className="l">{usePos ? `Percentile vs ${GROUP_LABEL[grp]}` : 'League percentile'}</th></tr></thead><tbody>
              {rates.map(d => {
                const v = p['r_' + d.key], lg = p['p_' + d.key];
                /* unqualified players have no stored percentile; keep them out of
                 * the position ranking too, so both modes use the same pool */
                const pct = lg == null ? null : usePos ? posPct('r_' + d.key, v, d.hib) : lg;
                return (
                  <tr key={d.key}>
                    <td className="l muted" title={d.desc}>{d.label}</td>
                    <td><b>{v == null ? '—' : f1(v)}</b>{v != null && d.unit === '%' ? '%' : ''}</td>
                    <td className="l">{pct == null ? <span className="muted">—</span> : (
                      <span className="rv" title={`${Math.round(pct)}th percentile ${scope}`}>
                        <i style={{ width: Math.max((pct / 100) * 56, 2),
                                    background: d.hib === 0 ? 'var(--accent)' : pct >= 50 ? 'var(--good)' : 'var(--bad)' }} />
                        {f0(pct)}
                      </span>
                    )}</td>
                  </tr>
                );
              })}
            </tbody></table>
            <p className="note">Each rate is the player's own counts over the opportunities that occurred while they were on the floor — no regression, so teammates can't blur the credit. Values are stabilized toward the league rate for small samples. Percentiles cover players with {prof.rates.min}+ minutes; 100 is best (usage is a style stat, neither good nor bad). Free-throw rate is FTA per 100 FGA.
              {usePos ? ` Position mode ranks this player only against the ${groupN} qualified ${GROUP_LABEL[grp]} in this league-season${groupN < SMALL_GROUP ? ', a small group — read these as rough' : ''}.` : ''}</p>
          </>
        ) : p.o_efg != null ? (
          <>
            <h3>How the impact happens</h3>
            <table><thead><tr><th className="l">On offense</th><th></th><th className="l">On defense</th><th></th></tr></thead><tbody>
              {[0, 1, 2, 3].map(i => (
                <tr key={i}>
                  <td className="l muted">{SKILLS[i][1]}</td><td><Rv x={p[SKILLS[i][0]]} scale={4} /></td>
                  <td className="l muted">{SKILLS[i + 4][1]}</td><td><Rv x={p[SKILLS[i + 4][0]]} scale={4} /></td>
                </tr>
              ))}
            </tbody></table>
            <p className="note">Change in the team's rate with this player on the floor, in percentage points, adjusted for teammates and opponents. Positive is good in every row.</p>
          </>
        ) : null}

        {p.sfga ? (
          <>
            <h3>Shots</h3>
            <div className="pl-kv">
              <div><b>{f0(p.sfga)}</b><span>Shots charted</span></div>
              <div><b>{f1(p.sq)}</b><span>Shot quality (expected eFG%)</span></div>
              <div><b className={cls(p.sm)}>{fr(p.sm)}</b><span>Shot-making vs expected</span></div>
              <div><b>{f0(p.rim)} / {f0(p.mid)} / {f0(p.thr)}</b><span>% inside 10 ft / mid / three</span></div>
            </div>
            {bins ? (
              <>
                <ShotChart bins={bins} />
                <p className="note">Bigger dots are more attempts. Green spots are makes above what the league converts from there; red is below. League-average shot quality is {prof.lg_xefg}.</p>
              </>
            ) : null}
          </>
        ) : null}

        {tr && trends.labels.length > 1 ? (
          <>
            <h3>First half vs second half of the season</h3>
            <table><thead><tr><th className="l">Games</th><th>Min</th><th>Off</th><th>Def</th><th>RAPM</th></tr></thead><tbody>
              {tr.map((r, i) => (
                <tr key={i} className={r[3] < 30 ? 'pl-dim' : ''}>
                  <td className="l">{dayShort(trends.labels[i][0])} – {dayShort(trends.labels[i][1])}</td>
                  <td>{f0(r[3])}</td><td><Rv x={r[0]} scale={8} /></td><td><Rv x={r[1]} scale={8} /></td><td><Rv x={r[2]} scale={8} /></td>
                </tr>
              ))}
            </tbody></table>
            <p className="note">Each half is refit on its own, so these shrink more and move more than the full-season number.</p>
          </>
        ) : null}

        {p.raw_net != null ? (
          <>
            <h3>Where the rating comes from</h3>
            <table><thead><tr><th className="l"></th><th>Off</th><th>Def</th><th>Total</th></tr></thead><tbody>
              {[['Raw on-court plus-minus', 'raw'], ['Teammate adjustment', 'tm'], ['Opponent adjustment', 'opp']].map(([n, k]) => (
                <tr key={k}><td className="l muted">{n}</td>
                  <td><Rv x={p[k + '_off']} scale={8} /></td><td><Rv x={p[k + '_def']} scale={8} /></td><td><Rv x={p[k + '_net']} scale={8} /></td></tr>
              ))}
              <tr><td className="l"><b>RAPM (ridge)</b></td>
                <td><Rv x={p.o_ridge} scale={8} /></td><td><Rv x={p.d_ridge} scale={8} /></td><td><Rv x={p.r_ridge} scale={8} /></td></tr>
            </tbody></table>
            <p className="note">Raw plus the adjustments roughly equals RAPM; the regression's shrinkage toward average makes up the rest.</p>
          </>
        ) : null}

        {h && h.length ? (
          <>
            <h3>By season</h3>
            <table><thead><tr><th className="l">Season</th><th className="l">Team</th><th>GP</th><th>Min</th><th>Off</th><th>Def</th><th>RAPM</th><th>Rank</th></tr></thead><tbody>
              {h.slice().reverse().map((r, i) => (
                <tr key={i}>
                  <td className="l">{seasons.includes(r[0]) ? <a href={`#/${route.l}/${r[0]}/players`}>{label(r[0])}</a> : label(r[0])}</td>
                  <td className="l">{r[1]}</td><td>{r[2]}</td><td>{f0(r[3])}</td>
                  <td><Rv x={r[4]} scale={8} /></td><td><Rv x={r[5]} scale={8} /></td><td><b><Rv x={r[6]} scale={8} /></b></td>
                  <td className="muted">{r[7]}</td>
                </tr>
              ))}
            </tbody></table>
          </>
        ) : null}
      </div>
    </dialog>
  );
}
