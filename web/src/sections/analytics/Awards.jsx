/* Awards — player of the year race, All-America teams, conference MVPs and a
 * freshman race (wave 3). Everything scores off one documented composite:
 *   award = wins added + 2.0 × team quality × (MPG ÷ 40)
 *   team quality = ½ · win% + ½ · percentile rank of the team's average margin
 * Wins added already blends impact (ridge RAPM) with playing time; the team
 * term rewards winning, scaled by minutes so a bench player on a great team
 * can't ride the bonus. Eligibility: 100+ rated minutes and 15+ MPG. */
import { useMemo, useState } from 'react';
import { confOf, f1, fr, headshot, recStr } from '../../lib/format.js';
import { Img, Logo } from '../../components/ui.jsx';
import PlayerCard, { htStr, archName } from '../../components/PlayerCard.jsx';
import './compare-awards.css';

const TEAM_W = 2.0, MIN_FLOOR = 100, MPG_FLOOR = 15;

export default function Awards({ C, route }) {
  const prof = C.meta.profile || {};
  const [pid, setPid] = useState(null);

  const rows = useMemo(() => {
    const T = C.T.filter(t => t.margin != null).sort((a, b) => b.margin - a.margin);
    const margPct = new Map(T.map((t, i) => [t.id, T.length > 1 ? 1 - i / (T.length - 1) : 1]));
    return C.P
      .filter(p => p.wa != null && (p.min || 0) >= MIN_FLOOR && (p.mpg || 0) >= MPG_FLOOR)
      .map(p => {
        const t = p.team;
        const winPct = t && t.w + t.l > 0 ? t.w / (t.w + t.l) : 0;
        const q = t ? 0.5 * winPct + 0.5 * (margPct.get(p.team_id) ?? 0) : 0;
        return { p, t, q, score: p.wa + TEAM_W * q * (Math.min(p.mpg, 40) / 40) };
      })
      .sort((a, b) => b.score - a.score);
  }, [C]);

  const top15 = rows.slice(0, 15);
  const max = top15.length ? top15[0].score : 1;

  /* top ~12 conferences by average team margin, best eligible player in each */
  const confMvps = useMemo(() => {
    const agg = {};
    C.T.forEach(t => {
      const c = confOf(t);
      if (!c || t.margin == null) return;
      (agg[c] = agg[c] || []).push(t.margin);
    });
    return Object.entries(agg)
      .map(([c, ms]) => [c, ms.reduce((a, v) => a + v, 0) / ms.length])
      .sort((a, b) => b[1] - a[1]).slice(0, 12)
      .map(([c]) => [c, rows.find(r => r.t && r.t.conf === c)])
      .filter(([, r]) => r);
  }, [C, rows]);

  const frosh = prof.bio ? rows.filter(r => r.p.cls === 'Fr').slice(0, 5) : [];

  const bar = r => (
    <td className="aw-barcell">
      <span className="aw-score">{r.score.toFixed(1)}</span>
      <span className="aw-bar" aria-hidden="true">
        <i style={{ width: `${Math.max(0, (r.score / max) * 100)}%`, background: r.t && r.t.color ? '#' + r.t.color : 'var(--chart-h)' }} />
      </span>
    </td>
  );

  const nameCell = r => (
    <td className="l">
      <span className="who">
        {r.p.hs ? <Img src={headshot(route.l, r.p.id)} className="aw-hs" /> : <span className="aw-hs" />}
        <span>
          <span className="nm">{r.p.name}</span>
          <div className="aw-li-sub">{[r.p.pos, r.p.cls, htStr(r.p.ht), archName(C, r.p)].filter(Boolean).join(' · ')}</div>
        </span>
      </span>
    </td>
  );

  return (
    <>
      <h1>Awards</h1>
      <p className="lede">The model's player of the year race, All-America teams, and the best player in every major conference — pure numbers, no narrative. Click any name for the full card.</p>

      <div className="aw-formula">
        <b>Award score</b> = wins added + {TEAM_W.toFixed(1)} × team quality × (MPG ÷ 40), where <b>team quality</b> = ½ · win% + ½ · the team's percentile rank by average scoring margin. Wins added already folds impact (this-season ridge RAPM) and playing time into wins above replacement; the team term rewards playing for a winner, scaled by minutes so role players on great teams don't ride it. Eligibility: {MIN_FLOOR}+ rated minutes and {MPG_FLOOR}+ MPG.
      </div>

      <h2>Player of the year race</h2>
      <div className="tbl-wrap">
        <table>
          <thead><tr>
            <th>#</th><th className="l">Player</th><th className="l">Team</th><th>W–L</th>
            <th>MPG</th><th>PPG</th><th>RAPM</th><th>Wins added</th><th>Award score</th>
          </tr></thead>
          <tbody>
            {top15.map((r, i) => (
              <tr key={r.p.id} className={`click${i === 0 ? ' aw-lead' : ''}`} onClick={() => setPid(r.p.id)}>
                <td className="rank">{i + 1}{i === 0 ? <> <span className="tag">leader</span></> : null}</td>
                {nameCell(r)}
                <td className="l"><span className="who">{r.p.team_id ? <Logo id={r.p.team_id} /> : null}<span>{r.t ? r.t.short : '—'}</span></span></td>
                <td className="muted">{recStr(r.t)}</td>
                <td>{f1(r.p.mpg)}</td>
                <td>{f1(r.p.ppg)}</td>
                <td>{fr(r.p.r_ridge)}</td>
                <td><b>{r.p.wa.toFixed(1)}</b></td>
                {bar(r)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">Bar length is the award score (printed beside it), colored by team. RAPM and wins added use the this-season ridge model, so totals grow as the season goes on.</p>

      <h2>All-America teams</h2>
      <div className="aw-teams">
        {['First team', 'Second team', 'Third team'].map((name, ti) => (
          <div key={name} className="aw-card">
            <h3>{name}</h3>
            <ol>
              {top15.slice(ti * 5, ti * 5 + 5).map(r => (
                <li key={r.p.id}>
                  {r.p.hs ? <Img src={headshot(route.l, r.p.id)} className="aw-hs" /> : <span className="aw-hs" />}
                  <span>
                    <button className="aw-nm" onClick={() => setPid(r.p.id)}>{r.p.name}</button>
                    <div className="aw-li-sub">{r.t ? r.t.short : ''}{r.p.pos ? ` · ${r.p.pos}` : ''}</div>
                  </span>
                  <span className="aw-li-num">{r.score.toFixed(1)}</span>
                </li>
              ))}
            </ol>
          </div>
        ))}
      </div>
      <p className="note">The top 15 by award score, straight down the list — positions are ignored (the model doesn't owe anyone a center).</p>

      <h2>Most valuable by conference</h2>
      <div className="aw-conf">
        {confMvps.map(([conf, r]) => (
          <div key={conf} className="aw-card">
            <div className="aw-conf-name">{conf}</div>
            <span className="who">
              {r.p.hs ? <Img src={headshot(route.l, r.p.id)} className="aw-hs" /> : <span className="aw-hs" />}
              <span>
                <button className="aw-nm" onClick={() => setPid(r.p.id)}>{r.p.name}</button>
                <div className="aw-li-sub">{r.t.short} · score {r.score.toFixed(1)} · {r.p.wa.toFixed(1)} WA</div>
              </span>
            </span>
          </div>
        ))}
      </div>
      <p className="note">The top 12 conferences by average team scoring margin, each with its best eligible player by award score.</p>

      {frosh.length ? (
        <>
          <h2>Freshman of the year race</h2>
          <div className="tbl-wrap">
            <table>
              <thead><tr>
                <th>#</th><th className="l">Player</th><th className="l">Team</th>
                <th>MPG</th><th>PPG</th><th>RAPM</th><th>Wins added</th><th>Award score</th>
              </tr></thead>
              <tbody>
                {frosh.map((r, i) => (
                  <tr key={r.p.id} className="click" onClick={() => setPid(r.p.id)}>
                    <td className="rank">{i + 1}</td>
                    {nameCell(r)}
                    <td className="l"><span className="who">{r.p.team_id ? <Logo id={r.p.team_id} /> : null}<span>{r.t ? r.t.short : '—'}</span></span></td>
                    <td>{f1(r.p.mpg)}</td>
                    <td>{f1(r.p.ppg)}</td>
                    <td>{fr(r.p.r_ridge)}</td>
                    <td><b>{r.p.wa.toFixed(1)}</b></td>
                    {bar(r)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">Same score, freshmen only.</p>
        </>
      ) : null}

      <PlayerCard C={C} route={route} id={pid} onClose={() => setPid(null)} />
    </>
  );
}
