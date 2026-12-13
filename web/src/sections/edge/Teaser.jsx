/* Model Edge teaser — a one-line strip on the daily brief so the running tally
 * is visible without hunting for it. Shares data.js's per-load fetch cache with
 * the Edge page, and renders the same shape in every state (loading, launched-
 * but-ungraded, populated, unreachable) so nothing jumps or looks broken. */
import { useModelEdge, record, bets, recStr, units } from './data.js';
import './edge.css';

export default function EdgeTeaser() {
  const { ledger, day } = useModelEdge();
  const rec = record(ledger.data && ledger.data.record);
  const live = Array.isArray(day.data && day.data.bets) ? day.data.bets.length : null;
  const pending = bets(ledger.data).filter(b => b && b.result === 'pending').length;

  const headline = rec && rec.graded
    ? `${recStr(rec)} · ${units(rec.units)}`
    : ledger.state === 'ok' ? 'First picks pending'
    : 'Nightly picks';

  const sub = live
    ? `${live} ${live === 1 ? 'pick' : 'picks'} on tonight's board`
    : live === 0 ? 'No qualifying edge tonight'
    : pending ? `${pending} ${pending === 1 ? 'pick' : 'picks'} awaiting a final`
    : 'Paper-traded at −110';

  return (
    <a className="ed-teaser" href="#/edge">
      <span className="ed-t-kick">Model Edge</span>
      <span className="ed-t-main">{headline}</span>
      <span className="ed-t-sub">{sub}</span>
      <span className="ed-t-go">The ledger</span>
    </a>
  );
}
