/* Model Edge — a running tally of the sister site's nightly picks.
 *
 * League-independent: nothing on this page depends on the league/season in the
 * URL (it is reachable at #/edge as well as #/<l>/<s>/edge). All data arrives at
 * runtime from lukemcfaul.github.io/model-edge — see data.js for the fetch
 * contract and the dev placeholder / ?mock=1 behaviour. */
import { useModelEdge, SITE, MOCK, record, graded, bets, seasons, recStr, units, pct1, roiStr, edgeStr, tipET, lineStr, matchup, INJURY_MODE } from './data.js';
import { dayLong, dayShort, label } from '../../lib/format.js';
import { Loading } from '../../components/ui.jsx';
import './edge.css';

const RESULT = { win: ['Win', 'ed-win'], loss: ['Loss', 'ed-loss'], push: ['Push', 'ed-push'] };
const NOTE = 'Paper-traded record, graded against closing spreads at −110.';
const homeLine = x => (typeof x !== 'number' || !isFinite(x) ? '—'
  : x === 0 ? 'pk' : `${x > 0 ? '+' : '−'}${Math.abs(x).toFixed(1)}`);

export default function Edge() {
  const { ledger, index, day } = useModelEdge();
  const led = ledger.data;
  const rec = record(led && led.record);
  const pending = bets(led).filter(b => b && b.result === 'pending');
  const recent = graded(led);
  const bySeason = seasons(led);
  const offline = ledger.state === 'err' && day.state === 'err';

  return (
    <div className="ed">
      <header className="hero ed-hero">
        <div className="kicker">Sister site · nightly picks</div>
        <h1>Model Edge</h1>
        <p className="lede">
          One college basketball model, three hard conditions, every bet published before tip.
          Model Edge prices the slate each night and posts only the games where its number
          disagrees with the market enough to bet. This is its running tally, read live from
          that site.
        </p>
        <a className="btn ed-ext" href={SITE} target="_blank" rel="noopener noreferrer">
          Full picks site → Model Edge
        </a>
      </header>

      {MOCK && (
        <p className="cover ed-mock" role="note">
          <b>Sample data.</b> <code>?mock=1</code> is on, so every number below is invented —
          drop the flag to read the real ledger.
        </p>
      )}

      {/* Both files gone usually means a dev server with no /model-edge to
        * read — say it once rather than in every section. */}
      {offline ? <Unreachable err={ledger.error} /> : (
        <>
          <Section title="The record" sub={NOTE}>
            {ledger.state === 'loading' ? <Loading />
              : ledger.state === 'err' ? <Unreachable what="The ledger" err={ledger.error} />
              : <Record rec={rec} pending={pending.length} />}
          </Section>

          <Section
            title={day.data && day.data.date ? `Picks — ${dayLong(day.data.date)}` : 'Latest picks'}
            sub="Every bet the model posted on its most recent slate, with the line it was taken at.">
            {day.state === 'loading' ? <Loading />
              : day.state === 'err' ? <Unreachable what="The nightly board" err={day.error} />
              : <Board day={day.data} />}
          </Section>
        </>
      )}

      {/* The two ledger tables only exist once something has settled — before
        * that they would just repeat the record card's "nothing yet" line. */}
      {recent.length > 0 && (
        <Section title="Recent graded picks" sub="The last 15 settled bets, newest first.">
          <Recent rows={recent.slice(0, 15)} />
        </Section>
      )}

      {bySeason.length > 0 && (
        <Section title="By season" sub="Each season graded on its own.">
          <Seasons rows={bySeason} />
        </Section>
      )}

      <p className="note ed-foot">
        {NOTE} Floor Time does not place the bets and takes no cut of them; this page is a
        read-only mirror of the ledger Model Edge publishes, fetched fresh on every visit
        {index.state === 'ok' && index.data && index.data.days ? ` (${index.data.days.length} published ${index.data.days.length === 1 ? 'slate' : 'slates'} so far)` : ''}.
        {' '}<a href={SITE} target="_blank" rel="noopener noreferrer">Methods and the full history live on Model Edge</a>.
      </p>
    </div>
  );
}

const Section = ({ title, sub, children }) => (
  <section className="ed-sec">
    <h2>{title}</h2>
    {sub ? <p className="ed-sub">{sub}</p> : null}
    {children}
  </section>
);

/* Every fetch can fail on its own — most often on a dev server, where there is
 * no /model-edge to read. Say so plainly instead of rendering a broken card. */
const Unreachable = ({ what = 'Model Edge', err }) => (
  <div className="placeholder ed-ph">
    <b>{what} isn’t reachable from here.</b>
    <p>
      Model Edge is published alongside Floor Time on <code>lukemcfaul.github.io</code> and is
      read straight from that origin, which a local dev server can’t serve
      {err && err.message ? ` (${err.message})` : ''}. On the live site this fills in on its own;
      locally, append <code>?mock=1</code> to see the populated layout.
    </p>
    <a className="btn" href={SITE} target="_blank" rel="noopener noreferrer">Open Model Edge →</a>
  </div>
);

function Record({ rec, pending }) {
  if (!rec || !rec.graded) {
    return (
      <div className="card ed-zero">
        <p className="ed-zero-h">No graded picks yet — tracking begins with the first bet.</p>
        <p className="ed-zero-s">
          {pending
            ? `${pending} ${pending === 1 ? 'pick is' : 'picks are'} posted and waiting on a final score.`
            : 'The record card fills in the morning after Model Edge’s first qualifying bet settles.'}
        </p>
      </div>
    );
  }
  return (
    <>
      <div className="tiles ed-tiles">
        <div className="tile hi">
          <div className="val">{recStr(rec)}</div>
          <div className="lbl">Record{rec.p ? ' (W–L–P)' : ' (W–L)'}</div>
        </div>
        <div className="tile">
          <div className={`val ${rec.units > 0 ? 'num-good' : rec.units < 0 ? 'num-bad' : ''}`}>{units(rec.units)}</div>
          <div className="lbl">Units</div>
        </div>
        <div className="tile">
          <div className={`val ${rec.roi > 0 ? 'num-good' : rec.roi < 0 ? 'num-bad' : ''}`}>{roiStr(rec.roi)}</div>
          <div className="lbl">ROI</div>
        </div>
        <div className="tile">
          <div className="val">{pct1(rec.winPct)}</div>
          <div className="lbl">Win rate</div>
        </div>
        <div className="tile">
          <div className="val">{rec.graded}</div>
          <div className="lbl">Graded picks</div>
        </div>
      </div>
      <p className="note">
        ROI is units won per unit risked across all {rec.graded} graded {rec.graded === 1 ? 'bet' : 'bets'} (1 unit a
        bet, pushes refunded). At −110 a bet pays 0.91 units, so the break-even win rate is 52.4% — this model is
        {rec.winPct == null ? ' unrated' : rec.winPct >= 0.524 ? ' above' : ' below'} that line so far.
        {pending ? ` ${pending} ${pending === 1 ? 'pick is' : 'picks are'} still pending and counted nowhere.` : ''}
      </p>
    </>
  );
}

function Board({ day }) {
  if (!day) {
    return <div className="card ed-zero"><p className="ed-zero-h">No slate published yet.</p>
      <p className="ed-zero-s">Model Edge posts a board every night the model finds a priceable game.</p></div>;
  }
  const list = Array.isArray(day.bets) ? day.bets : [];
  const near = Array.isArray(day.near_misses) ? day.near_misses.length : 0;
  const mode = INJURY_MODE[day.injury_mode] || day.injury_mode;

  if (!list.length) {
    return (
      <div className="card ed-zero">
        <p className="ed-zero-h">No qualifying edge on this slate.</p>
        <p className="ed-zero-s">
          {day.slate_size ? `${day.slate_size} games screened, ` : ''}
          {day.candidates != null ? `${day.candidates} priced, ` : ''}
          {near ? `${near} near ${near === 1 ? 'miss' : 'misses'}, ` : ''}
          none cleared all three conditions — a no-bet night is the model working as designed.
        </p>
      </div>
    );
  }

  return (
    <>
      <div className="ed-picks">
        {list.map((b, i) => {
          const inj = Array.isArray(b.injuries) ? b.injuries.length : 0;
          return (
            <article className="ed-pick" key={b.game_id ?? i}>
              <div className="ed-pick-h">
                <span className="ed-side">{b.side_label || '—'}</span>
                <span className="ed-edge">{edgeStr(b.edge)}<small>edge</small></span>
              </div>
              <div className="ed-mu">{matchup(b)}</div>
              <div className="ed-chips">
                <span className="tag">{lineStr(b)}</span>
                {b.tip_et ? <span className="tag">{tipET(b.tip_et)}</span> : null}
                {inj ? <span className="tag ed-inj">{inj} injury {inj === 1 ? 'note' : 'notes'}</span> : null}
              </div>
            </article>
          );
        })}
      </div>
      <p className="note">
        Edge is the gap between the model’s margin and the posted line, in points, on the side listed.
        {day.slate_size ? ` ${list.length} of ${day.slate_size} games on the slate cleared every condition.` : ''}
        {mode ? ` Availability: ${mode}.` : ''}
      </p>
    </>
  );
}

/* both tables are rendered only when they have rows (see Edge above) */
function Recent({ rows }) {
  return (
    <>
    <div className="tbl-wrap ed-wide">
      <table>
        <thead><tr>
          <th className="l">Date</th><th className="l">Pick</th><th>Home line</th>
          <th>Edge</th><th>Final</th><th className="l">Result</th><th>Units</th>
        </tr></thead>
        <tbody>
          {rows.map((b, i) => {
            const [word, cn] = RESULT[b.result] || [b.result || '—', ''];
            const fin = b.final_away != null && b.final_home != null ? `${b.final_away}–${b.final_home}` : '—';
            return (
              <tr key={`${b.game_id ?? i}-${b.date ?? i}`}>
                <td className="l muted">{b.date ? dayShort(b.date) : '—'}</td>
                <td className="l"><b>{b.side_label || '—'}</b></td>
                <td className="muted">{homeLine(b.line_home)}</td>
                <td>{edgeStr(b.edge)}</td>
                <td className="muted">{fin}</td>
                <td className="l"><span className={`tag ${cn}`}>{word}</span></td>
                <td className={typeof b.units === 'number' ? (b.units > 0 ? 'num-good' : b.units < 0 ? 'num-bad' : '') : ''}>
                  {typeof b.units === 'number' ? units(b.units) : '—'}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
    <p className="note">Home line is the spread the home team was laying (negative) or getting (positive) when the bet was posted; finals are away–home.</p>
    </>
  );
}

function Seasons({ rows }) {
  return (
    <div className="tbl-wrap ed-narrow">
      <table>
        <thead><tr>
          <th className="l">Season</th><th>W</th><th>L</th><th>P</th><th>Units</th><th>ROI</th>
        </tr></thead>
        <tbody>
          {rows.map(({ season, rec }) => (
            <tr key={season}>
              <td className="l"><b>{/^\d{4}$/.test(season) ? label(+season) : season}</b></td>
              <td>{rec.w}</td><td>{rec.l}</td><td>{rec.p}</td>
              <td className={rec.units > 0 ? 'num-good' : rec.units < 0 ? 'num-bad' : ''}>{units(rec.units)}</td>
              <td className={rec.roi > 0 ? 'num-good' : rec.roi < 0 ? 'num-bad' : ''}>{roiStr(rec.roi)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
