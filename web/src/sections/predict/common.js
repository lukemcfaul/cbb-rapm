/* Shared text helpers for the Predictions section (legacy app.js favText/lineText). */
import { teamName, pct } from '../../lib/format.js';

/* "Stanford 72%" — the favorite and its win probability */
export function favText(C, g, pr) {
  const homeFav = pr.margin >= 0;
  const name = teamName(C, homeFav ? g.home : g.away);
  const p = homeFav ? pr.wpHome : 1 - pr.wpHome;
  return `${name} ${pct(p)}`;
}

/* betting line as "Team −3.5" from the home-margin spread */
export function lineText(C, g) {
  if (g.line == null) return '';
  return g.line === 0 ? 'pick’em' : `${teamName(C, g.line > 0 ? g.home : g.away)} −${Math.abs(g.line).toFixed(1)}`;
}
