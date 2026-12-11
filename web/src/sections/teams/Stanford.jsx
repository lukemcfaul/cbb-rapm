/* Stanford gets its own tab — port of legacy PAGES.stanford (app.js:708):
 * the team page, found by name in whichever league is showing. */
import Team from './Team.jsx';
import { Empty } from '../../components/ui.jsx';
import { label } from '../../lib/format.js';

export default function Stanford({ C, route }) {
  const t = C.T.find(x => /^Stanford\b/.test(x.name));
  if (!t) return <Empty>Stanford has no ratings for {label(route.s)}.</Empty>;
  return <Team C={C} route={route} teamId={t.id} />;
}
