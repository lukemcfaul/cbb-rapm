/* Matchup lab — the what-if machine. Pick any two D1 teams and a venue; the
 * model projects the game exactly as it would a scheduled one (same project()
 * call), and both rotations are editable: sit players or set minutes and watch
 * the projection move. State lives in the URL (?a=&b=&v=) so matchups share.
 * The rotation editor is the shared one from the Teams section (coordinated
 * cross-section reuse this wave). */
import { useEffect, useMemo, useRef, useState } from 'react';
import { project, strength } from '../../model/project.js';
import { useEdits } from '../../lib/hooks.js';
import { cls, fr, f1, pct, recStr, label, logo, LEAGUE_NAME } from '../../lib/format.js';
import { href, go } from '../../router.js';
import { Img, WpBar, Empty } from '../../components/ui.jsx';
import { ModelPicker, EditsNote } from '../../components/controls.jsx';
import { RotationEditor } from '../teams/Team.jsx';
import './bracket-matchup.css';

export default function Matchup({ C, route }) {
  useEdits();

  /* default matchup: the two best-ranked teams, so the page lands alive */
  const defaults = useMemo(() => {
    const byRank = [...C.T].sort((x, y) => (x.ap || 99) - (y.ap || 99) || (y.margin || 0) - (x.margin || 0));
    return byRank.slice(0, 2).map(t => t.id);
  }, [C]);

  /* URL state: ?a=<id>&b=<id>&v=<h|n|a> (h = team A home, a = team B home) */
  const a = route.q.a && C.tById.has(+route.q.a) ? +route.q.a : defaults[0];
  let b = route.q.b && C.tById.has(+route.q.b) ? +route.q.b : defaults[1];
  if (b === a) b = defaults.find(id => id !== a) ?? b;
  const v = ['h', 'n', 'a'].includes(route.q.v) ? route.q.v : 'n';
  const put = p => go(route, 'matchup', null, { a, b, v, ...p });

  const ta = C.tById.get(a), tb = C.tById.get(b);
  if (!ta || !tb) return <Empty>Not enough rated teams this season to build a matchup.</Empty>;

  /* a game-shaped object; project() doesn't care that it isn't on the schedule */
  const g = v === 'a'
    ? { home: b, away: a, neutral: 0 }
    : { home: a, away: b, neutral: v === 'n' ? 1 : 0 };
  const pr = project(C, g);

  const SA = strength(C, a), SB = strength(C, b);
  const nets = useMemo(
    () => C.T.map(t => strength(C, t.id).net).sort((x, y) => y - x),
    /* strength() reads the edits store via C.cache; useEdits() above re-renders us */
    [C, pr] // eslint-disable-line react-hooks/exhaustive-deps
  );
  const rank = net => nets.findIndex(x => x <= net) + 1;

  return (
    <>
      <h1>Matchup lab</h1>
      <p className="lede">
        Any two {LEAGUE_NAME[route.l]} D1 teams, any floor, {label(route.s)} ratings. The projection is the same model
        the schedule uses — and it reacts to your injury and minutes edits below, so you can ask “what if” about a
        game that will never be played. The address bar carries the matchup; copy it to share.
      </p>

      <div className="mu-pickers">
        <TeamPick C={C} title="Team A" value={a} exclude={b} onPick={id => put({ a: id })} />
        <button className="btn ghost mu-swap" onClick={() => put({ a: b, b: a, v: v === 'h' ? 'a' : v === 'a' ? 'h' : 'n' })}
                title="Swap the two teams">⇄ Swap</button>
        <TeamPick C={C} title="Team B" value={b} exclude={a} onPick={id => put({ b: id })} />
        <div className="seg" role="group" aria-label="Venue">
          <button aria-pressed={v === 'h'} onClick={() => put({ v: 'h' })}>{ta.short} home</button>
          <button aria-pressed={v === 'n'} onClick={() => put({ v: 'n' })}>Neutral</button>
          <button aria-pressed={v === 'a'} onClick={() => put({ v: 'a' })}>{tb.short} home</button>
        </div>
      </div>

      {pr ? (
        <section className="mu-board" aria-live="polite">
          <Side C={C} route={route} id={g.away} vt={g.neutral ? 'Neutral' : 'Away'} s="away" />
          <div className="mid">
            <div className="digits">
              <Digit v={String(Math.round(pr.as))} />
              <span className="dash">–</span>
              <Digit v={String(Math.round(pr.hs))} />
            </div>
            <div className="status">PROJECTED</div>
          </div>
          <Side C={C} route={route} id={g.home} vt={g.neutral ? 'Neutral' : 'Home'} s="home" />
          <WpBar C={C} g={g} pr={pr} />
          <div className="foot">
            <div><b>{C.tById.get(g.away).short} {pct(1 - pr.wpHome)}</b>Win probability</div>
            <div><b>{C.tById.get(g.home).short} {pct(pr.wpHome)}</b>Win probability</div>
            <div><b>{C.tById.get(pr.margin >= 0 ? g.home : g.away).short} by {f1(Math.abs(pr.margin))}</b>Projected margin</div>
            <div><b>{f1(pr.hs + pr.as)}</b>Projected total</div>
            <div><b>{f1(pr.poss)}</b>Possessions each</div>
          </div>
        </section>
      ) : <Empty>No projection available for these two teams.</Empty>}

      <div className="bar">
        <ModelPicker C={C} />
        <span className="grow" />
        <EditsNote C={C} />
      </div>

      <div className="tbl-wrap mu-cmp">
        <table>
          <thead>
            <tr>
              <th>
                <a className="who" href={href(route, 'team', a)}>
                  <Img src={logo(a)} className="logo" /><span className="nm">{ta.short}</span>
                </a>
              </th>
              <th className="mid" aria-hidden="true" />
              <th className="l">
                <a className="who" href={href(route, 'team', b)}>
                  <Img src={logo(b)} className="logo" /><span className="nm">{tb.short}</span>
                </a>
              </th>
            </tr>
          </thead>
          <tbody>
            <CmpRow lb={`Rating (rank of ${C.T.length})`}
                    av={<span className={cls(SA.net)}>{fr(SA.net)} <span className="muted">#{rank(SA.net)}</span></span>}
                    bv={<span className={cls(SB.net)}>{fr(SB.net)} <span className="muted">#{rank(SB.net)}</span></span>} />
            <CmpRow lb="Offense per 100" av={<span className={cls(SA.O)}>{fr(SA.O)}</span>} bv={<span className={cls(SB.O)}>{fr(SB.O)}</span>} />
            <CmpRow lb="Defense per 100" av={<span className={cls(SA.D)}>{fr(SA.D)}</span>} bv={<span className={cls(SB.D)}>{fr(SB.D)}</span>} />
            <CmpRow lb="Possessions per game" av={f1(SA.pace)} bv={f1(SB.pace)} />
            <CmpRow lb="Record" av={recStr(ta)} bv={recStr(tb)} />
            <CmpRow lb="Conference" av={ta.conf || '—'} bv={tb.conf || '—'} />
            <CmpRow lb="AP rank" av={ta.ap || '—'} bv={tb.ap || '—'} />
          </tbody>
        </table>
      </div>
      <p className="note">
        Rating, offense, and defense come from each team's current projected rotation (your edits included);
        offense and defense are points added per 100 possessions versus average.
      </p>

      <h2>Rotations</h2>
      <p className="note">
        Flip a player OUT or type minutes and the scoreboard above moves. These are the same injury/minutes edits
        used everywhere on the site (saved in this browser) — a change here also moves the team's page and every
        schedule projection. “Reset team” inside an editor undoes that team's edits.
      </p>
      <div className="mu-edit-grid">
        <RotationEditor C={C} route={route} tid={a} compact />
        <RotationEditor C={C} route={route} tid={b} compact />
      </div>
    </>
  );
}

function CmpRow({ lb, av, bv }) {
  return (
    <tr>
      <td className="a">{av}</td>
      <td className="mid">{lb}</td>
      <td className="b">{bv}</td>
    </tr>
  );
}

/* one team on the scoreboard */
function Side({ C, route, id, vt, s }) {
  const t = C.tById.get(id);
  return (
    <div className={`side ${s}`}>
      <Img src={logo(id)} alt={t.name} />
      <div>
        <div className="nm">
          {t.ap ? <span className="mu-ap">{t.ap} </span> : null}
          <a href={href(route, 'team', id)}>{t.short}</a>
        </div>
        <div className="rec">{recStr(t)}{t.conf ? ` · ${t.conf}` : ''}</div>
        <div className="vt">{vt}</div>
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

/* searchable team picker: a text input filtering a dropdown of every D1 team */
function TeamPick({ C, title, value, exclude, onPick }) {
  const [q, setQ] = useState(null);      /* null = closed, showing the pick */
  const boxRef = useRef(null);
  const t = C.tById.get(value);
  const open = q != null;

  const list = useMemo(() => {
    const ql = (q || '').trim().toLowerCase();
    return [...C.T]
      .filter(x => x.id !== exclude &&
        (!ql || x.name.toLowerCase().includes(ql) || (x.short || '').toLowerCase().includes(ql) ||
         (x.abbr || '').toLowerCase().includes(ql)))
      .sort((x, y) => x.name.localeCompare(y.name));
  }, [C, q, exclude]);

  useEffect(() => {
    if (!open) return;
    const on = e => { if (boxRef.current && !boxRef.current.contains(e.target)) setQ(null); };
    document.addEventListener('mousedown', on);
    return () => document.removeEventListener('mousedown', on);
  }, [open]);

  const pick = id => { setQ(null); if (id !== value) onPick(id); };

  return (
    <div className="mu-pick" ref={boxRef}>
      <span className="lb">{title}</span>
      <input type="text" role="combobox" aria-expanded={open} aria-label={`${title}: find a team`}
             placeholder="Find a team" value={open ? q : (t ? t.name : '')}
             onFocus={e => { setQ(''); e.target.select(); }}
             onChange={e => setQ(e.target.value)}
             onKeyDown={e => {
               if (e.key === 'Enter' && list.length) pick(list[0].id);
               if (e.key === 'Escape') { setQ(null); e.currentTarget.blur(); }
             }} />
      {open && (
        <div className="dd" role="listbox">
          {list.length ? list.map(x => (
            <button key={x.id} role="option" aria-selected={x.id === value}
                    className={x.id === value ? 'hi' : ''} onMouseDown={e => e.preventDefault()}
                    onClick={() => pick(x.id)}>
              <Img src={logo(x.id)} />
              <span className="nm">{x.ap ? <span className="tag ap">{x.ap}</span> : null}{x.name}</span>
              <span className="rec">{recStr(x)}{x.conf ? ` · ${x.conf}` : ''}</span>
            </button>
          )) : <div className="none">No D1 team matches “{q}”.</div>}
        </div>
      )}
    </div>
  );
}
