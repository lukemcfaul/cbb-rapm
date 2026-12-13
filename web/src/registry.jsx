import { lazy } from 'react';

/* The sections of the site and the pages inside each. Page slugs are stable
 * (legacy URLs keep working). Pages not in a section's nav (game, team, about)
 * still belong to a section for the active-tab highlight. */
export const SECTIONS = [
  { key: 'today', name: 'Today', pages: [['today', 'Daily brief']] },
  { key: 'predict', name: 'Predictions', pages: [['games', 'Schedule'], ['sims', 'Season sims'], ['bracket', 'Bracketology'], ['matchup', 'Matchup lab'], ['market', 'Model vs. market'], ['tracker', 'Pick tracker']] },
  { key: 'teams', name: 'Teams & Scouting', pages: [['teams', 'Ratings'], ['conferences', 'Conferences'], ['styles', 'Style map'], ['stanford', 'Stanford'], ['homecourt', 'Home court']] },
  { key: 'analytics', name: 'Players', pages: [['players', 'Ratings'], ['compare', 'Compare'], ['awards', 'Awards'], ['lineups', 'Lineups'], ['prospects', 'Prospects'], ['transfers', 'Transfers']] },
  { key: 'edge', name: 'Model Edge', pages: [['edge', 'Picks & record']] },
  { key: 'about', name: 'About', pages: [['about', 'Methods']] },
];

/* Pages that depend on neither league nor season. They also answer at the short
 * URL #/<page> (the canonical form); #/<l>/<s>/<page> keeps working so the
 * header's league/season controls never strand the reader. */
export const GLOBAL_PAGES = ['edge'];
export const isGlobal = p => GLOBAL_PAGES.includes(p);
const HIDDEN_SECTION = { game: 'predict', team: 'teams' };
export function sectionOf(page) {
  for (const s of SECTIONS) if (s.pages.some(p => p[0] === page)) return s.key;
  return HIDDEN_SECTION[page] || 'today';
}

export const PAGES = {
  today: lazy(() => import('./sections/today/Today.jsx')),
  games: lazy(() => import('./sections/predict/Schedule.jsx')),
  game: lazy(() => import('./sections/predict/Game.jsx')),
  sims: lazy(() => import('./sections/predict/Sims.jsx')),
  bracket: lazy(() => import('./sections/predict/Bracket.jsx')),
  matchup: lazy(() => import('./sections/predict/Matchup.jsx')),
  market: lazy(() => import('./sections/predict/Market.jsx')),
  tracker: lazy(() => import('./sections/predict/Tracker.jsx')),
  teams: lazy(() => import('./sections/teams/Teams.jsx')),
  team: lazy(() => import('./sections/teams/Team.jsx')),
  conferences: lazy(() => import('./sections/teams/Conferences.jsx')),
  styles: lazy(() => import('./sections/teams/Styles.jsx')),
  stanford: lazy(() => import('./sections/teams/Stanford.jsx')),
  homecourt: lazy(() => import('./sections/teams/HomeCourt.jsx')),
  players: lazy(() => import('./sections/analytics/Players.jsx')),
  compare: lazy(() => import('./sections/analytics/Compare.jsx')),
  awards: lazy(() => import('./sections/analytics/Awards.jsx')),
  lineups: lazy(() => import('./sections/analytics/Lineups.jsx')),
  prospects: lazy(() => import('./sections/analytics/Prospects.jsx')),
  transfers: lazy(() => import('./sections/analytics/Transfers.jsx')),
  edge: lazy(() => import('./sections/edge/Edge.jsx')),
  about: lazy(() => import('./sections/About.jsx')),
};
