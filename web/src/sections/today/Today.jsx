/* Daily brief — the landing page. A morning-sports-brief read on the day:
 * hero lede, tonight's slate ranked by watchability, last night's recap
 * (from the nightly "<l>/<s>/brief" file), and a pulse strip of stat tiles.
 * brief/sim files exist for the current season only — null is a normal state. */
import { useEffect, useMemo, useState } from 'react';
import { load } from '../../data/loader.js';
import { strength } from '../../model/project.js';
import { useEdits } from '../../lib/hooks.js';
import { teamName, recStr, f1, fr, label, dayLong, timeOf, todayStr, LEAGUE_NAME } from '../../lib/format.js';
import { href } from '../../router.js';
import { Logo, WpBar, Empty } from '../../components/ui.jsx';
import { scoreSlate, buildLede, favLine, lineText, pctW } from './watch.js';
import LastNight from './LastNight.jsx';
import EdgeTeaser from '../edge/Teaser.jsx';
import './today.css';

export default function Today({ C, route }) {
  const editsV = useEdits();
  const [brief, setBrief] = useState(undefined);
  const [sim, setSim] = useState(undefined);
  const [all, setAll] = useState(false);

  useEffect(() => {
    let live = true;
    setBrief(undefined); setSim(undefined); setAll(false);
    load(`${C.l}/${C.s}/brief`).then(d => { if (live) setBrief(d); });
    load(`${C.l}/${C.s}/sim`).then(d => { if (live) setSim(d); });
    return () => { live = false; };
  }, [C]);

  const today = todayStr();

  /* today's scheduled games, else the next day that has any */
  const slateDay = useMemo(() => {
    const days = [...new Set(C.G.filter(g => g.state === 'S').map(g => g.ld))].filter(Boolean).sort();
    return days.find(d => d >= today) || days[days.length - 1] || null;
  }, [C, today]);
  const slate = useMemo(
    () => (slateDay ? C.G.filter(g => g.ld === slateDay && g.state === 'S') : []),
    [C, slateDay]);

  const simRows = useMemo(
    () => (sim ? sim.teams.map(a => Object.fromEntries(sim.cols.map((c, i) => [c, a[i]]))) : null),
    [sim]);

  const ranked = useMemo(
    () => scoreSlate(C, slate, simRows),
    [C, slate, simRows, editsV]); // eslint-disable-line react-hooks/exhaustive-deps

  const lede = useMemo(
    () => (brief === undefined ? null : buildLede(C, { today, slateDay, slate, best: ranked[0], brief })),
    [C, today, slateDay, slate, ranked, brief]);

  const tiles = useMemo(
    () => pulseTiles(C, route, { today, slateDay, slate, ranked, simRows, brief }),
    [C, route, today, slateDay, slate, ranked, simRows, brief, editsV]); // eslint-disable-line react-hooks/exhaustive-deps

  const shown = all ? ranked : ranked.slice(0, 10);
  const slateTitle = !slateDay ? 'The slate'
    : slateDay === today ? 'Tonight’s slate'
    : `Next slate — ${dayLong(slateDay)}`;

  return (
    <div className="td">
      <header className="td-hero">
        <div className="td-kicker">Daily brief · {LEAGUE_NAME[route.l]} D1 · {label(route.s)}</div>
        <h1>{dayLong(today)}</h1>
        {lede ? <p className="td-lede">{lede}</p> : <p className="td-lede muted">Setting the scene…</p>}
      </header>

      <EdgeTeaser />

      <section>
        <div className="td-shead">
          <h2>{slateTitle}</h2>
          {slateDay ? <a className="td-more" href={href(route, 'games', null, { d: slateDay })}>Full schedule</a> : null}
        </div>
        <p className="td-sub">Ranked by watchability — closeness, quality, rankings, and stakes, not tip time. Formula below.</p>
        {ranked.length ? (
          <>
            <div className="td-slate">
              {shown.map((e, i) => <SlateCard key={e.g.id} C={C} route={route} e={e} i={i} />)}
            </div>
            {ranked.length > 10 ? (
              <button type="button" className="btn ghost td-all" onClick={() => setAll(!all)}>
                {all ? 'Show the top 10' : `Show all ${ranked.length} games`}
              </button>
            ) : null}
            <p className="note">
              Watch score = 35·closeness + 30·quality + 25·rankings + 10·stakes, each scaled 0–1.
              Closeness: 1 − |projected margin|/18. Quality: both teams' net ratings summed, scaled
              from −10 to +90 pts/100. Rankings: AP ranks, weighted toward the better-ranked side so
              one marquee team still counts. Stakes: conference games where both sides hold live
              simulated title or top-4 odds
              (zero when no simulation file exists). Projections react to injuries you mark on game pages.
            </p>
          </>
        ) : (
          <Empty>No upcoming games on the {LEAGUE_NAME[route.l]} {label(route.s)} schedule.</Empty>
        )}
      </section>

      <LastNight C={C} route={route} brief={brief} />

      {tiles.length >= 3 ? (
        <section>
          <h2>The pulse</h2>
          <div className="td-tiles">
            {tiles.map(t => (
              <a className="td-tile" key={t.label} href={t.href}>
                <span className="lb">{t.label}</span>
                <span className="v">{t.logo != null ? <Logo id={t.logo} /> : null}{t.value}</span>
                <span className="sub">{t.sub}</span>
              </a>
            ))}
          </div>
        </section>
      ) : null}
    </div>
  );
}

function TeamRow({ C, id }) {
  const t = C.tById.get(id);
  return (
    <div className="t">
      <Logo id={id} />
      <span className="nm">{t && t.ap ? <span className="tag ap">{t.ap}</span> : null}{teamName(C, id)}</span>
      <span className="rec">{t ? recStr(t) : 'non-D1'}</span>
    </div>
  );
}

function SlateCard({ C, route, e, i }) {
  const { g, pr } = e;
  const kind = [g.neutral ? 'Neutral site' : '', g.conf ? 'Conference' : '', g.post ? 'Postseason' : '', g.note]
    .filter(Boolean).join(' · ');
  return (
    <a className="td-g" href={href(route, 'game', g.id)}>
      <div className="td-rk">{i + 1}</div>
      <div className="td-teams">
        <TeamRow C={C} id={g.away} />
        <TeamRow C={C} id={g.home} />
        {kind ? <div className="kind">{kind}</div> : null}
      </div>
      <div className="td-when"><b>{timeOf(g.date)}</b>{g.tv || ''}</div>
      <div className="td-sc">
        <span>{Math.round(pr.as)}</span>
        <span>{Math.round(pr.hs)}</span>
      </div>
      <div className="td-wp">
        <WpBar C={C} g={g} pr={pr} />
        <div className="t2">{favLine(C, g, pr)}</div>
        {g.line != null ? <div className="t2">Line: {lineText(C, g)}</div> : null}
      </div>
      <div className="td-why">
        <span className="tag">{e.why}</span>
        <span className="ws">watch {Math.round(e.score)}</span>
      </div>
    </a>
  );
}

/* 4–6 small real numbers for the bottom strip; each entry degrades away
 * when its ingredient (games, sim, brief) is missing */
function pulseTiles(C, route, { today, slateDay, slate, ranked, simRows, brief }) {
  const tiles = [];

  let top = null;
  C.T.forEach(t => {
    const S = strength(C, t.id);
    const net = S.net != null ? S.net : null;
    if (net != null && (!top || net > top.net)) top = { t, net };
  });
  if (top) {
    tiles.push({ label: 'No. 1 by rating', value: fr(top.net),
                 sub: top.t.short, logo: top.t.id, href: href(route, 'team', top.t.id) });
  }

  if (slate.length && slateDay) {
    tiles.push({ label: slateDay === today ? 'Games tonight' : `Games ${dayLong(slateDay)}`,
                 value: String(slate.length),
                 sub: `${slate.filter(g => { const h = C.tById.get(g.home), a = C.tById.get(g.away); return (h && h.ap) || (a && a.ap); }).length} with a ranked team`,
                 href: href(route, 'games', null, { d: slateDay }) });
  }

  if (simRows && simRows.length) {
    const best = simRows.reduce((a, b) => (b.mw > a.mw ? b : a));
    const t = C.tById.get(best.id);
    tiles.push({ label: 'Most projected wins', value: f1(best.mw),
                 sub: t ? t.short : teamName(C, best.id), logo: best.id, href: href(route, 'sims') });
  }

  if (ranked.length) {
    const fav = ranked.reduce((a, b) => (Math.max(b.pr.wpHome, 1 - b.pr.wpHome) > Math.max(a.pr.wpHome, 1 - a.pr.wpHome) ? b : a));
    const fwp = Math.max(fav.pr.wpHome, 1 - fav.pr.wpHome);
    const ft = fav.pr.wpHome >= 0.5 ? fav.g.home : fav.g.away;
    const fo = fav.pr.wpHome >= 0.5 ? fav.g.away : fav.g.home;
    tiles.push({ label: 'Biggest favorite', value: pctW(fwp),
                 sub: `${teamName(C, ft)} over ${teamName(C, fo)}`, logo: ft,
                 href: href(route, 'game', fav.g.id) });

    const cl = ranked.reduce((a, b) => (Math.abs(b.pr.margin) < Math.abs(a.pr.margin) ? b : a));
    tiles.push({ label: 'Closest projection', value: `${f1(Math.abs(cl.pr.margin))} pts`,
                 sub: `${teamName(C, cl.g.away)} at ${teamName(C, cl.g.home)}`,
                 href: href(route, 'game', cl.g.id) });
  }

  if (brief && brief.meta && brief.meta.n_final) {
    tiles.push({ label: 'Finals last night', value: String(brief.meta.n_final),
                 sub: dayLong(brief.meta.day), href: href(route, 'games', null, { d: brief.meta.day }) });
  }

  return tiles.slice(0, 6);
}
