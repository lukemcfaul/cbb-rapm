/* Schedule — faithful React port of legacy PAGES.games (app.js:317).
 * Day navigation via ?d=YYYY-MM-DD; conference / team / ranked filters;
 * finals show scores, upcoming games projected score + win prob + line. */
import { useEffect, useMemo, useRef, useState } from 'react';
import { project } from '../../model/project.js';
import { useEdits } from '../../lib/hooks.js';
import { confOf, teamName, recStr, f1, dayLong, dayShort, timeOf, todayStr, label, LEAGUE_NAME } from '../../lib/format.js';
import { href } from '../../router.js';
import { Logo, WpBar, Empty } from '../../components/ui.jsx';
import { ModelPicker, EditsNote } from '../../components/controls.jsx';
import { favText, lineText } from './common.js';
import './predict.css';

export default function Schedule({ C, route }) {
  const editsV = useEdits();
  const [q, setQ] = useState('');
  const [confFilter, setConfFilter] = useState('');
  const [top, setTop] = useState(false);
  const stripRef = useRef(null);

  const days = useMemo(() => [...new Set(C.G.map(g => g.ld))].filter(Boolean).sort(), [C]);
  const today = todayStr();
  let d = route.q.d && days.includes(route.q.d) ? route.q.d : null;
  if (!d) d = days.find(x => x >= today) || days[days.length - 1];
  const i = days.indexOf(d);
  const near = days.slice(Math.max(0, i - 6), i + 8);

  const confs = useMemo(() => [...new Set(C.T.map(confOf).filter(Boolean))].sort(), [C]);
  const dayCounts = useMemo(() => {
    const m = new Map();
    C.G.forEach(g => m.set(g.ld, (m.get(g.ld) || 0) + 1));
    return m;
  }, [C]);

  const games = useMemo(() => {
    const ql = q.toLowerCase();
    return C.G.filter(g => g.ld === d).filter(g => {
      const h = C.tById.get(g.home), a = C.tById.get(g.away);
      if (confFilter && confOf(h) !== confFilter && confOf(a) !== confFilter) return false;
      if (top && !((h && h.ap) || (a && a.ap))) return false;
      if (ql && !(teamName(C, g.home, false) + ' ' + teamName(C, g.away, false)).toLowerCase().includes(ql)) return false;
      return true;
    }).sort((a, b) => a.date.localeCompare(b.date) || a.id - b.id);
  }, [C, d, q, confFilter, top, editsV]);
  const nF = games.filter(g => g.state === 'F').length;

  useEffect(() => {
    const on = stripRef.current && stripRef.current.querySelector('a.on');
    if (on) on.scrollIntoView({ block: 'nearest', inline: 'center' });
  }, [d]);

  const onPick = v => {
    if (!v) return;
    const near2 = days.find(x => x >= v) || days[days.length - 1];
    location.hash = href(route, 'games', null, { d: near2 });
  };

  return (
    <>
      <div className="sch-datebar">
        <a className="btn" href={href(route, 'games', null, { d: days[Math.max(0, i - 1)] })} aria-label="Previous day">‹</a>
        <h1 className="day">{dayLong(d)}</h1>
        <a className="btn" href={href(route, 'games', null, { d: days[Math.min(days.length - 1, i + 1)] })} aria-label="Next day">›</a>
        <input type="date" value={d} min={days[0]} max={days[days.length - 1]} aria-label="Pick a date"
               onChange={e => onPick(e.target.value)} />
        {days.includes(today) && d !== today ? (
          <a className="btn ghost" href={href(route, 'games', null, { d: today })}>Today</a>
        ) : null}
      </div>
      <p className="lede">{LEAGUE_NAME[route.l]} D1, {label(route.s)}. Upcoming games show the projected score; open a game to mark injuries or change minutes.</p>
      <div className="sch-strip" ref={stripRef}>
        {near.map(x => (
          <a key={x} href={href(route, 'games', null, { d: x })} className={x === d ? 'on' : ''}>
            {new Date(x + 'T12:00:00').toLocaleDateString('en-US', { weekday: 'short' })}
            <b>{dayShort(x)}</b>
            <span className="n">{dayCounts.get(x) || 0}</span>
          </a>
        ))}
      </div>
      <div className="bar">
        <input type="search" placeholder="Find a team" value={q} aria-label="Find a team" onChange={e => setQ(e.target.value)} />
        <label>Conference{' '}
          <select value={confFilter} onChange={e => setConfFilter(e.target.value)}>
            <option value="">All</option>
            {confs.map(c => <option key={c}>{c}</option>)}
          </select>
        </label>
        <label><input type="checkbox" checked={top} onChange={e => setTop(e.target.checked)} /> Ranked teams only</label>
        <ModelPicker C={C} />
        <span className="grow" />
        <EditsNote C={C} />
        <span className="count">
          {games.length} game{games.length === 1 ? '' : 's'}{nF > 0 && nF < games.length ? `, ${nF} final` : ''}
        </span>
      </div>
      <div className="sch-games">
        {games.length ? games.map(g => <GameRow key={g.id} C={C} route={route} g={g} />) : (
          <Empty>No games match these filters on {dayLong(d)}. Clear the filters or pick another day.</Empty>
        )}
      </div>
    </>
  );
}

function TeamLine({ C, g, side, lost }) {
  const id = g[side], t = C.tById.get(id);
  return (
    <div className={`t ${lost ? 'lost' : ''}`}>
      <Logo id={id} />
      <span className="nm">{t && t.ap ? <span className="tag ap">{t.ap}</span> : null}{teamName(C, id)}</span>
      <span className="rec">{t ? recStr(t) : 'non-D1'}</span>
    </div>
  );
}

function GameRow({ C, route, g }) {
  const fin = g.state === 'F';
  const pr = project(C, g);
  const hw = fin && g.hs > g.as, aw = fin && g.as > g.hs;
  const kind = [g.neutral ? 'Neutral site' : '', g.conf ? 'Conference' : '', g.post ? 'Postseason' : '', g.note].filter(Boolean).join(' · ');

  let sc = null, wp = null;
  if (fin) {
    sc = (
      <>
        <span className={hw ? 'lostsc' : 'won'}>{g.as}</span>
        <span className={hw ? 'won' : 'lostsc'}>{g.hs}</span>
      </>
    );
    if (pr) wp = <div className="wp">Model now: {teamName(C, pr.margin >= 0 ? g.home : g.away)} by {f1(Math.abs(pr.margin))}</div>;
  } else if (pr && g.state === 'S') {
    sc = (
      <>
        <span className="proj">{Math.round(pr.as)}</span>
        <span className="proj">{Math.round(pr.hs)}</span>
      </>
    );
    wp = (
      <>
        <WpBar C={C} g={g} pr={pr} />
        <div className="wp">{favText(C, g, pr)} · by {f1(Math.abs(pr.margin))}</div>
        {g.line != null ? <div className="wp">Line: {lineText(C, g)}</div> : null}
      </>
    );
  }

  return (
    <a className="sch-g" href={href(route, 'game', g.id)}>
      <div className="when">
        <b>{fin ? 'Final' : g.state === 'P' ? 'Postponed' : g.state === 'C' ? 'Canceled' : timeOf(g.date)}</b>
        {g.tv || ''}
      </div>
      <div className="teams">
        <TeamLine C={C} g={g} side="away" lost={hw} />
        <TeamLine C={C} g={g} side="home" lost={aw} />
        {kind ? <div className="kind">{kind}</div> : null}
      </div>
      <div className="sc">{sc}</div>
      <div className="wpcol">{wp}</div>
    </a>
  );
}
