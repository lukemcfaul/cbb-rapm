/* Game — faithful React port of legacy PAGES.game (app.js:407).
 * Arena scoreboard with the projection, win prob, and betting line; both
 * rotations with the injury/minutes editor (edits persist in localStorage and
 * apply site-wide); for finals, box-score minutes and the model re-run with
 * the minutes actually played (projectWithMinutes). */
import { useEffect, useMemo, useRef, useState } from 'react';
import { load } from '../../data/loader.js';
import { project, projectWithMinutes, strength } from '../../model/project.js';
import { getAdj, setAdj, projModel } from '../../model/edits.js';
import { useEdits } from '../../lib/hooks.js';
import { teamName, recStr, f1, fr, pct, logo, dayLong } from '../../lib/format.js';
import { href } from '../../router.js';
import { Img, Headshot, Rv, WpBar, Loading, Empty } from '../../components/ui.jsx';
import { ModelPicker } from '../../components/controls.jsx';
import PlayerCard from '../../components/PlayerCard.jsx';
import { lineText } from './common.js';
import './predict.css';

export default function Game({ C, route }) {
  useEdits();
  const g = useMemo(() => C.G.find(x => String(x.id) === String(route.id)), [C, route.id]);
  const fin = g ? g.state === 'F' : false;

  /* box-score minutes for finals: per-team files mapping game id → [[pid, min, pts], …] */
  const [bx, setBx] = useState(null);
  useEffect(() => {
    setBx(null);
    if (!g || !fin) return;
    let live = true;
    Promise.all([g.away, g.home].map(t => C.tById.get(t) ? load(`${C.key}/box/${t}`) : null))
      .then(([ba, bh]) => { if (live) setBx({ away: ba && ba[g.id], home: bh && bh[g.id] }); });
    return () => { live = false; };
  }, [C, g, fin]);

  if (!g) return <Empty>That game isn't on this season's schedule. Pick a game from the Schedule page.</Empty>;

  const pr = project(C, g);
  const pa = fin && bx && bx.away && bx.home ? projectWithMinutes(C, g, bx.home, bx.away) : null;
  const venue = [g.neutral ? 'Neutral site' : `at ${teamName(C, g.home)}`, g.conf ? 'Conference game' : '', g.post ? 'Postseason' : '', g.note, g.tv].filter(Boolean).join(' · ');
  const projected = !fin && pr && g.state === 'S';
  const status = fin ? 'FINAL' : projected ? 'PROJECTED'
    : g.state === 'P' ? 'POSTPONED' : g.state === 'C' ? 'CANCELED' : 'NO PROJECTION';

  return (
    <>
      <p className="gm-small muted gm-back"><a href={href(route, 'games', null, { d: g.ld })}>‹ {dayLong(g.ld)}</a></p>
      <section className="gm-board" aria-live="polite">
        <Side C={C} route={route} g={g} s="away" />
        <div className="mid">
          <div className="digits">
            {fin ? <span className="n">{g.as}</span> : projected ? <Digit v={String(Math.round(pr.as))} /> : <span className="n">–</span>}
            <span className="dash">–</span>
            {fin ? <span className="n">{g.hs}</span> : projected ? <Digit v={String(Math.round(pr.hs))} /> : <span className="n">–</span>}
          </div>
          <div className="status">{status}</div>
        </div>
        <Side C={C} route={route} g={g} s="home" />
        {projected ? <WpBar C={C} g={g} pr={pr} /> : null}
        <div className="foot">
          {fin ? (
            <>
              {pr ? <div><b>{teamName(C, pr.margin >= 0 ? g.home : g.away)} by {f1(Math.abs(pr.margin))}</b>Model today, season-average minutes</div> : null}
              {pa ? <div><b>{teamName(C, pa.margin >= 0 ? g.home : g.away)} by {f1(Math.abs(pa.margin))}</b>Model with the minutes actually played</div> : null}
              <div><b>{teamName(C, g.hs > g.as ? g.home : g.away)} by {Math.abs(g.hs - g.as)}</b>Actual result</div>
              {g.line != null ? <div><b>{lineText(C, g)}</b>Betting line (ESPN)</div> : null}
            </>
          ) : projected ? (
            <>
              <div><b>{teamName(C, g.away)} {pct(1 - pr.wpHome)}</b>Win probability</div>
              <div><b>{teamName(C, g.home)} {pct(pr.wpHome)}</b>Win probability</div>
              <div><b>{teamName(C, pr.margin >= 0 ? g.home : g.away)} by {f1(Math.abs(pr.margin))}</b>Projected margin</div>
              <div><b>{f1(pr.hs + pr.as)}</b>Projected total</div>
              <div><b>{f1(pr.poss)}</b>Possessions each</div>
              {g.line != null ? (
                <div><b>{lineText(C, g)}</b>Betting line{g.odds && g.odds.book ? ` (${g.odds.book})` : ''}; model differs by {f1(Math.abs(pr.margin - g.line))}</div>
              ) : null}
              {g.odds && g.odds.total != null ? (
                <div><b>{g.odds.total}</b>Over/under; model {pr.hs + pr.as > g.odds.total ? 'higher' : 'lower'} by {f1(Math.abs(pr.hs + pr.as - g.odds.total))}</div>
              ) : null}
            </>
          ) : null}
        </div>
      </section>
      <div className="bar">
        {!fin ? <ModelPicker C={C} /> : null}
        <span className="gm-small muted">
          {venue} · {fin ? 'Final' : new Date(g.date).toLocaleString('en-US', { weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })}
        </span>
      </div>
      {fin ? (
        <>
          <h2>Box score minutes</h2>
          {bx ? (
            <div className="gm-edit-grid">
              <BoxTable C={C} route={route} tid={g.away} rows={bx.away} />
              <BoxTable C={C} route={route} tid={g.home} rows={bx.home} />
            </div>
          ) : <Loading />}
          <p className="note">Ratings are fit on the whole season, so “model” numbers for past games are in-sample, not a pre-game forecast. The About page has an honest out-of-sample test.</p>
        </>
      ) : (
        <>
          <h2>Who's playing</h2>
          <p className="note">Each player starts at their season average minutes, scaled so the five spots add to 200. Switch a player to OUT for an injury, or type minutes to override; everyone else's minutes rebalance. Edits are saved in this browser and apply to all of that team's games.</p>
          <div className="gm-edit-grid">
            <RotationEditor C={C} route={route} tid={g.away} />
            <RotationEditor C={C} route={route} tid={g.home} />
          </div>
        </>
      )}
    </>
  );
}

/* one team on the scoreboard */
function Side({ C, route, g, s }) {
  const id = g[s], t = C.tById.get(id);
  return (
    <div className={`side ${s}`}>
      <Img src={logo(id)} alt={teamName(C, id)} />
      <div>
        <div className="nm">
          {t && t.ap ? <span className="gm-ap">{t.ap} </span> : null}
          {t ? <a href={href(route, 'team', id)}>{t.short}</a> : teamName(C, id)}
        </div>
        <div className="rec">{t ? `${recStr(t)}${t.conf ? ' · ' + t.conf : ''}` : 'Non-D1 opponent'}</div>
      </div>
    </div>
  );
}

/* scoreboard digit that flashes briefly when the projection moves */
function Digit({ v }) {
  const ref = useRef(null);
  const prev = useRef(v);
  useEffect(() => {
    if (prev.current === v) return;
    prev.current = v;
    const el = ref.current;
    if (!el) return;
    el.classList.add('flash');
    const t = setTimeout(() => el.classList.remove('flash'), 260);
    return () => { clearTimeout(t); el.classList.remove('flash'); };
  }, [v]);
  return <span className="n" ref={ref}>{v}</span>;
}

/* a completed game's minutes + points per player (legacy boxTable) */
function BoxTable({ C, route, tid, rows }) {
  const [pid, setPid] = useState(null); /* open player card */
  const t = C.tById.get(tid);
  const head = (
    <div className="ed-h">
      <Img src={logo(tid)} alt="" />
      <span className="nm">{t ? t.short : teamName(C, tid)}</span>
    </div>
  );
  if (!t || !rows) return <div className="gm-ed">{head}<Empty>No player data for this team.</Empty></div>;
  const m = projModel(C);
  return (
    <div className="gm-ed">
      {head}
      <table>
        <thead><tr><th className="l">Player</th><th>Min</th><th>Pts</th><th>Season RAPM</th></tr></thead>
        <tbody>
          {rows.map(([id, mn, pts]) => {
            const p = C.byId.get(id);
            return (
              <tr key={id}>
                <td className="l">
                  {p ? (
                    <span className="who">
                      {p.hs ? <Headshot l={route.l} id={id} className="hs" /> : <img className="hs" alt="" />}
                      <a href="#" onClick={e => { e.preventDefault(); setPid(id); }}>{p.name}</a>
                    </span>
                  ) : id}
                </td>
                <td>{mn}</td>
                <td>{pts}</td>
                <td>{p ? <Rv x={p[`r_${m}`]} /> : '—'}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <PlayerCard C={C} route={route} id={pid} onClose={() => setPid(null)} />
    </div>
  );
}

/* roster editor: IN/OUT switch + minutes lock per player (legacy mountEditor, compact) */
function RotationEditor({ C, route, tid }) {
  const [pid, setPid] = useState(null); /* open player card */
  const t = C.tById.get(tid);
  if (!t) {
    return (
      <div className="gm-ed">
        <div className="ed-h"><Img src={logo(tid)} alt="" /><span className="nm">{teamName(C, tid)}</span></div>
        <Empty>Non-D1 team: no player ratings, so it's projected as a generic non-D1 lineup.</Empty>
      </div>
    );
  }
  const m = projModel(C);
  const S = strength(C, tid);
  const rot = S.rot;
  const a = getAdj(C, tid);
  const edited = Object.keys(a.st).length + Object.keys(a.min).length;

  const toggle = id => {
    const a2 = getAdj(C, tid);
    const r = rot.find(x => x.id === id);
    const next = r.status === 'in' ? 'out' : 'in';
    if (next === 'in') delete a2.st[id]; else a2.st[id] = next;
    if (next === 'out') delete a2.min[id];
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
    <div className="gm-ed">
      <div className="ed-h">
        <Img src={logo(tid)} alt="" />
        <span className="nm"><a href={href(route, 'team', tid)}>{t.short}</a></span>
        <span className="gm-small muted">Net {fr(S.net)} · O {fr(S.O)} · D {fr(S.D)}</span>
      </div>
      <table>
        <thead><tr><th className="l">Status</th><th className="l">Player</th><th>Avg min</th><th>Proj min</th><th>RAPM</th></tr></thead>
        <tbody>
          {rot.map(r => {
            const p = r.p || { name: String(r.id) };
            const shown = r.status === 'in' ? Math.round(r.min) : 0;
            return (
              <tr key={r.id} className={r.status === 'out' ? 'out' : ''}>
                <td className="st">
                  <button className="sw" role="switch" aria-checked={r.status === 'in'}
                          aria-label={`${p.name} playing`} onClick={() => toggle(r.id)} />
                </td>
                <td className="l">
                  <span className="who">
                    {p.hs ? <Headshot l={route.l} id={r.id} className="hs" /> : <img className="hs" alt="" />}
                    <span>
                      {r.p ? <a href="#" onClick={e => { e.preventDefault(); setPid(r.id); }}>{p.name}</a> : p.name}{' '}
                      <span className="muted gm-small">{p.pos || ''}</span>
                      {r.missed ? <span className="tag" title="Team games since this player last played">missed last {r.missed}</span> : null}
                    </span>
                  </span>
                </td>
                <td>{f1(r.mpg)}</td>
                <td>
                  <span className="mins">
                    <input type="number" min="0" max="40" step="1" inputMode="numeric"
                           key={`${r.id}:${shown}:${r.locked ?? ''}`}
                           defaultValue={shown}
                           className={r.locked != null ? 'locked' : ''}
                           disabled={r.status === 'out'}
                           aria-label={`${p.name} minutes`}
                           onKeyDown={e => { if (e.key === 'Enter') e.currentTarget.blur(); }}
                           onBlur={e => { if (e.target.value !== String(shown)) lock(r.id, e.target.value); }} />
                    <button title="Back to automatic minutes" aria-label="Unlock minutes" onClick={() => unlock(r.id)}>↺</button>
                  </span>
                </td>
                <td><Rv x={p[`r_${m}`]} /></td>
              </tr>
            );
          })}
        </tbody>
        <tfoot>
          <tr>
            <td />
            <td className="l">Rotation total</td>
            <td />
            <td>{Math.round(S.total)}{Math.round(S.total) !== 200 ? <> <span className="tag out">≠ 200</span></> : null}</td>
            <td />
          </tr>
        </tfoot>
      </table>
      <div className="ed-f">
        <span>{edited ? `${edited} edit${edited > 1 ? 's' : ''} saved for ${t.short}` : 'Using season averages for everyone'}</span>
        {edited ? <button className="btn" onClick={() => setAdj(C, tid, { st: {}, min: {} })}>Reset team</button> : null}
      </div>
      <PlayerCard C={C} route={route} id={pid} onClose={() => setPid(null)} />
    </div>
  );
}
