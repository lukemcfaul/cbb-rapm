/* Team scouting page — port of legacy PAGES.team (app.js:644) plus the
 * scoutingReport helper (app.js:626) and the roster editor (app.js:497).
 * Accepts an optional explicit teamId prop so Stanford.jsx can reuse it;
 * the default export signature stays { C, route }. */
import { useState } from 'react';
import { project, strength, expectedWins } from '../../model/project.js';
import { getAdj, setAdj, projModel } from '../../model/edits.js';
import { useEdits } from '../../lib/hooks.js';
import { cls, fr, f1, pct, recStr, label, teamName, dayShort, logo, LEAGUE_NAME } from '../../lib/format.js';
import { href, go } from '../../router.js';
import { Img, Logo, Empty, Rv } from '../../components/ui.jsx';
import { ModelPicker } from '../../components/controls.jsx';
import PlayerCard from '../../components/PlayerCard.jsx';
import './teams.css';

/* scouting report: four factors with D1 ranks, then the generated notes */
function ScoutingReport({ C, t }) {
  const r = t.report;
  if (!r) return null;
  const n = C.T.length;
  const F = [['efg', 'Shooting (eFG%)'], ['tov', 'Turnover rate'], ['orb', 'Off. rebound rate'], ['ftr', 'FT attempts per 100 shots']];
  const cell = v => v
    ? <><td>{v[0].toFixed(1)}</td><td className={v[1] <= n * .15 ? 'num-good' : v[1] > n * .85 ? 'num-bad' : 'muted'}>{v[1]}</td></>
    : <><td>—</td><td /></>;
  const list = (title, items) => items && items.length ? (
    <>
      <h3>{title}</h3>
      <ul>{items.map((x, i) => <li key={i}>{x}</li>)}</ul>
    </>
  ) : null;
  return (
    <>
      <h2>Scouting report</h2>
      <div className="two">
        <div className="prose">
          {list('Strengths', r.good)}
          {list('Weaknesses', r.bad)}
          {!r.good.length && !r.bad.length ? <p className="note">Nothing in the four factors ranks in the top or bottom 15% of D1.</p> : null}
          {list('Players to know', r.people)}
          {list('Specialists', r.notes)}
          {list('Style', r.style)}
          {r.depth ? <p className="note">Rotation: {r.depth}.</p> : null}
        </div>
        <div>
          <div className="tbl-wrap">
            <table>
              <thead><tr><th className="l">Four factors</th><th>Offense</th><th>Rank</th><th>Defense</th><th>Rank</th></tr></thead>
              <tbody>
                {F.map(([k, nm]) => (
                  <tr key={k}><td className="l">{nm}</td>{cell(r.ff['o_' + k])}{cell(r.ff['d_' + k])}</tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">Defense columns are what opponents do against this team. Ranks are out of {n} D1 teams, 1 is best. Player lines use this-season ratings.</p>
        </div>
      </div>
    </>
  );
}

/* roster editor: status switch + minutes per player. Mirrors legacy
 * mountEditor; the shared rotation()/allocate() in model/project.js does the
 * math and every consumer re-renders through useEdits(). */
export function RotationEditor({ C, route, tid, compact = false }) {
  const editsV = useEdits();
  const [pid, setPid] = useState(null); /* open player card */
  const t = C.tById.get(tid);
  const m = projModel(C);
  if (!t) {
    return (
      <div className="tm-ed">
        <div className="tm-ed-h"><Img src={logo(tid)} /><span className="nm">{teamName(C, tid)}</span></div>
        <div className="empty">Non-D1 team: no player ratings, so it's projected as a generic non-D1 lineup.</div>
      </div>
    );
  }
  const S = strength(C, tid);
  const rot = S.rot;
  const a = getAdj(C, tid);
  const edited = Object.keys(a.st).length + Object.keys(a.min).length;

  const toggle = r => {
    const a2 = getAdj(C, tid);
    const next = r.status === 'in' ? 'out' : 'in';
    if (next === 'in') delete a2.st[r.id]; else a2.st[r.id] = next;
    if (next === 'out') delete a2.min[r.id];
    setAdj(C, tid, a2);
  };
  const lock = (id, v) => {
    const a2 = getAdj(C, tid);
    a2.min[id] = Math.max(0, Math.min(40, +v || 0));
    setAdj(C, tid, a2);
  };
  const unlock = id => {
    const a2 = getAdj(C, tid);
    delete a2.min[id];
    setAdj(C, tid, a2);
  };

  return (
    <div className="tm-ed">
      <div className="tm-ed-h">
        <Img src={logo(tid)} />
        <span className="nm"><a href={href(route, 'team', tid)}>{t.short}</a></span>
        <span className="small muted">Net {fr(S.net)} · O {fr(S.O)} · D {fr(S.D)}</span>
      </div>
      <table>
        <thead>
          <tr>
            <th className="l">Status</th><th className="l">Player</th>
            {compact ? null : <><th>GP</th><th>PPG</th></>}
            <th>Avg min</th><th>Proj min</th>
            {compact ? <th>RAPM</th> : <><th>ORAPM</th><th>DRAPM</th><th>RAPM</th></>}
          </tr>
        </thead>
        <tbody>
          {rot.map(r => {
            const p = r.p || { name: String(r.id) };
            return (
              <tr key={r.id} className={r.status === 'out' ? 'out' : ''}>
                <td className="st">
                  <button className="tm-sw" role="switch" aria-checked={r.status === 'in'}
                          aria-label={`${p.name} playing`} onClick={() => toggle(r)} />
                </td>
                <td className="l">
                  {r.p ? <a href="#" onClick={e => { e.preventDefault(); setPid(r.id); }}>{p.name}</a> : p.name}{' '}
                  <span className="muted small">{p.pos || ''}</span>
                  {r.missed ? <span className="tag" title="Team games since this player last played">missed last {r.missed}</span> : null}
                </td>
                {compact ? null : <><td>{r.gp}</td><td>{f1(p.ppg)}</td></>}
                <td>{f1(r.mpg)}</td>
                <td>
                  <span className="tm-mins">
                    <input type="number" min="0" max="40" step="1" inputMode="numeric"
                           key={`${r.id}:${m}:${editsV}`}
                           defaultValue={r.status === 'in' ? Math.round(r.min) : 0}
                           className={r.locked != null ? 'locked' : ''}
                           disabled={r.status === 'out'}
                           aria-label={`${p.name} minutes`}
                           onKeyDown={e => { if (e.key === 'Enter') e.currentTarget.blur(); }}
                           onBlur={e => { const v = Math.max(0, Math.min(40, +e.target.value || 0)); if (v !== Math.round(r.min)) lock(r.id, v); }} />
                    <button title="Back to automatic minutes" aria-label="Unlock minutes" onClick={() => unlock(r.id)}>↺</button>
                  </span>
                </td>
                {compact
                  ? <td><Rv x={p[`r_${m}`]} /></td>
                  : <><td><Rv x={p[`o_${m}`]} scale={6} /></td><td><Rv x={p[`d_${m}`]} scale={6} /></td><td><Rv x={p[`r_${m}`]} /></td></>}
              </tr>
            );
          })}
        </tbody>
        <tfoot>
          <tr>
            <td /><td className="l">Rotation total</td>
            {compact ? null : <><td /><td /></>}
            <td />
            <td>{Math.round(S.total)}{Math.round(S.total) !== 200 ? <> <span className="tag tm-out">≠ 200</span></> : null}</td>
            <td colSpan={3} />
          </tr>
        </tfoot>
      </table>
      <div className="tm-ed-f">
        <span>{edited ? `${edited} edit${edited > 1 ? 's' : ''} saved for ${t.short}` : 'Using season averages for everyone'}</span>
        {edited ? <button className="btn" onClick={() => setAdj(C, tid, { st: {}, min: {} })}>Reset team</button> : null}
      </div>
      <PlayerCard C={C} route={route} id={pid} onClose={() => setPid(null)} />
    </div>
  );
}

export default function Team({ C, route, teamId }) {
  useEdits();
  const tid = teamId != null ? +teamId : +route.id;
  const t = C.tById.get(tid);
  if (!t) {
    return <Empty>This team has no ratings for {label(route.s)}. Pick one from <a href={href(route, 'teams')}>Teams</a>.</Empty>;
  }
  const games = C.G.filter(g => g.home === tid || g.away === tid).sort((a, b) => a.date.localeCompare(b.date));

  const S = strength(C, tid);
  const all = C.T.map(x => strength(C, x.id).net).sort((a, b) => b - a);
  const rk = all.findIndex(v => v <= S.net) + 1;
  const { xw, left } = expectedWins(C);
  const x = xw.get(tid) || 0, n = left.get(tid) || 0;

  return (
    <>
      <div className="tm-thead">
        <Img src={logo(tid)} alt={t.name} />
        <div>
          <h1>{t.ap ? <span className="muted" style={{ fontSize: '.6em' }}>{t.ap} </span> : null}{t.name}</h1>
          <div className="muted">{t.conf} · {recStr(t)}{t.cw + t.cl ? ` (${t.cw}–${t.cl} conference)` : ''} · {LEAGUE_NAME[route.l]} {label(route.s)}</div>
        </div>
      </div>
      <div className="tm-stats">
        <div><b className={cls(S.net)}>{fr(S.net)}</b><span>Rating, #{rk} of {C.T.length}</span></div>
        <div><b className={cls(S.O)}>{fr(S.O)}</b><span>Offense per 100</span></div>
        <div><b className={cls(S.D)}>{fr(S.D)}</b><span>Defense per 100</span></div>
        <div><b>{f1(t.pace)}</b><span>Possessions per game</span></div>
        <div><b className={cls(t.margin)}>{fr(t.margin)}</b><span>Actual margin per game</span></div>
        <div><b>{n ? `${Math.round(t.w + x)}–${Math.round(t.l + n - x)}` : recStr(t)}</b><span>{n ? 'Projected final record' : 'Final record'}</span></div>
      </div>
      <ScoutingReport C={C} t={t} />
      <div className="bar"><ModelPicker C={C} /></div>
      <h2>Rotation and injuries</h2>
      <p className="note">Mark injured players OUT or set minutes; the team rating, schedule projections, and every page on the site update.</p>
      <RotationEditor C={C} route={route} tid={tid} compact={false} />
      <div className="two">
        <div>
          <h2>Schedule</h2>
          <div className="tbl-wrap">
            <table>
              <thead><tr><th className="l">Date</th><th className="l">Opponent</th><th>Result</th><th>Win %</th></tr></thead>
              <tbody>
                {games.map(g => {
                  const home = g.home === tid, opp = home ? g.away : g.home;
                  const ot = C.tById.get(opp);
                  const where = g.neutral ? 'vs' : home ? '' : '@';
                  let res = null, wp = null;
                  if (g.state === 'F') {
                    const us = home ? g.hs : g.as, them = home ? g.as : g.hs;
                    res = <><b className={us > them ? 'num-good' : 'num-bad'}>{us > them ? 'W' : 'L'}</b> {us}–{them}</>;
                  } else if (g.state === 'S') {
                    const pr = project(C, g);
                    if (pr) {
                      const us = home ? pr.hs : pr.as, them = home ? pr.as : pr.hs, p = home ? pr.wpHome : 1 - pr.wpHome;
                      res = <><span className="muted">proj</span> {Math.round(us)}–{Math.round(them)}</>;
                      wp = <span className={p >= .5 ? 'num-good' : 'num-bad'}>{pct(p)}</span>;
                    }
                  } else {
                    res = <span className="muted">{g.state === 'P' ? 'Postponed' : 'Canceled'}</span>;
                  }
                  return (
                    <tr key={g.id} className="click" onClick={() => go(route, 'game', g.id)}>
                      <td className="l muted">{dayShort(g.ld)}</td>
                      <td className="l">
                        <span className="who">
                          <Logo id={opp} />
                          <span className="nm">{where ? `${where} ` : ''}{ot && ot.ap ? <span className="tag ap">{ot.ap}</span> : null}{teamName(C, opp)}</span>
                          {g.conf ? <span className="tag">conf</span> : null}
                        </span>
                      </td>
                      <td>{res}</td>
                      <td>{wp}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
        <div>
          <h2>Best five-player lineups</h2>
          {t.lineups.length ? (
            <>
              <div className="tbl-wrap">
                <table>
                  <thead><tr><th className="l">Lineup</th><th>Poss</th><th>Net</th></tr></thead>
                  <tbody>
                    {t.lineups.map(([names, poss, mins, o, d, net], i) => (
                      <tr key={i}>
                        <td className="l" style={{ whiteSpace: 'normal' }}>
                          {names.join(', ')}
                          <div className="small muted">{o.toFixed(1)} scored, {d.toFixed(1)} allowed per 100</div>
                        </td>
                        <td>{poss}</td>
                        <td className={cls(net)}><b>{fr(net)}</b></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="note">Raw on-court numbers, at least 50 possessions each way. <a href={href(route, 'lineups', null, { team: tid })}>All combinations</a></p>
            </>
          ) : <p className="note">No five-player group has 50 possessions together yet.</p>}
        </div>
      </div>
    </>
  );
}
