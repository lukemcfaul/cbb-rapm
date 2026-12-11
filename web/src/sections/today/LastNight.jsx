/* Last night — recap columns fed by the nightly "<l>/<s>/brief" file
 * (docs/SCHEMAS.md Wave-3 contract). brief === undefined while loading,
 * null when the file doesn't exist (past seasons, or before the first
 * build of the season) — that's a quiet note, never an error. */
import { useState } from 'react';
import { teamName, f1, dayLong } from '../../lib/format.js';
import { href } from '../../router.js';
import { Logo, Headshot, Loading } from '../../components/ui.jsx';
import PlayerCard from '../../components/PlayerCard.jsx';

function statLine(r) {
  const bits = [`${r.pts} pts`, `${r.reb} reb`, `${r.ast} ast`];
  if (r.stl >= 2) bits.push(`${r.stl} stl`);
  if (r.blk >= 2) bits.push(`${r.blk} blk`);
  return bits.join(' · ');
}

function Perf({ C, route, r, onOpen }) {
  return (
    <li className="td-perf">
      <Headshot l={route.l} id={r.id} />
      <div className="mid">
        <div className="nm-row">
          {r.p ? (
            <button type="button" className="td-pname" onClick={() => onOpen(r.id)}>{r.p.name}</button>
          ) : (
            <span className="td-pname plain">{r.name}</span>
          )}
          <Logo id={r.team_id} />
        </div>
        <div className="line">
          {statLine(r)}
          {r.gid != null ? <> · <a href={href(route, 'game', r.gid)}>vs {teamName(C, r.opp_id)}</a></> : null}
        </div>
      </div>
      <div className="gs" title="Hollinger game score"><b>{f1(r.gmsc)}</b><span>GmSc</span></div>
    </li>
  );
}

function ShockTeam({ C, id, sc, won }) {
  return (
    <div className={`t ${won ? 'won' : ''}`}>
      <Logo id={id} />
      <span className="nm">{teamName(C, id)}</span>
      <span className="sc">{sc}</span>
    </div>
  );
}

function Shock({ C, route, s }) {
  const expected = s.proj >= 0
    ? `${teamName(C, s.home)} by ${f1(s.proj)}`
    : `${teamName(C, s.away)} by ${f1(-s.proj)}`;
  const line = s.line == null ? ''
    : s.line === 0 ? 'pick’em'
    : `${teamName(C, s.line > 0 ? s.home : s.away)} −${Math.abs(s.line).toFixed(1)}`;
  return (
    <a className="td-shock" href={href(route, 'game', s.gid)}>
      <div className="ms">
        <ShockTeam C={C} id={s.away} sc={s.as} won={s.as > s.hs} />
        <ShockTeam C={C} id={s.home} sc={s.hs} won={s.hs > s.as} />
      </div>
      <div className="exp">Model said {expected}{line ? ` · Line: ${line}` : ''}</div>
      <div className="mag">
        {s.upset ? <span className="tag td-upset">Upset</span> : null}
        <b>{f1(s.shock)}</b>
        <span>pts off</span>
      </div>
    </a>
  );
}

export default function LastNight({ C, route, brief }) {
  const [pid, setPid] = useState(null);

  if (brief === undefined) {
    return <section className="td-night"><h2>Last night</h2><Loading /></section>;
  }
  if (!brief) {
    return (
      <section className="td-night">
        <h2>Last night</h2>
        <div className="td-quiet">
          The nightly brief is generated for the current season once its first games go
          final — top performances and the model's biggest surprises will appear here
          the morning after.
        </div>
      </section>
    );
  }

  const perfs = (brief.performances || [])
    .map(r => ({ ...r, p: C.byId.get(r.id) }))
    .filter(r => r.p || r.name)
    .slice(0, 8);
  const shocks = (brief.surprises || []).slice(0, 8);
  const none = !perfs.length && !shocks.length;

  return (
    <section className="td-night">
      <h2>Last night <span className="td-sub">{dayLong(brief.meta.day)}{brief.meta.n_final ? ` · ${brief.meta.n_final} finals` : ''}</span></h2>
      {none ? (
        <div className="td-quiet">No games went final on {dayLong(brief.meta.day)}.</div>
      ) : (
        <div className="td-cols">
          <div className="td-col">
            <h3>Performances of the night</h3>
            {perfs.length ? (
              <ul className="td-perfs">
                {perfs.map(r => <Perf key={`${r.id}-${r.gid}`} C={C} route={route} r={r} onOpen={setPid} />)}
              </ul>
            ) : <div className="td-quiet slim">No qualifying lines.</div>}
            <p className="td-foot">GmSc is Hollinger's game score — a single box-score number (points, shooting, rebounds, assists, stocks, turnovers). Click a name for the full player card.</p>
          </div>
          <div className="td-col">
            <h3>Biggest surprises</h3>
            {shocks.length ? shocks.map(s => <Shock key={s.gid} C={C} route={route} s={s} />)
              : <div className="td-quiet slim">Every final landed close to the model's call.</div>}
            <p className="td-foot">Ranked by shock — how far the final margin landed from the model's pre-game projection (season-average minutes).</p>
          </div>
        </div>
      )}
      <PlayerCard C={C} route={route} id={pid} onClose={() => setPid(null)} />
    </section>
  );
}
