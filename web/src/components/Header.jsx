import { useEffect, useState } from 'react';
import { LEAGUE_NAME, label } from '../lib/format.js';
import { store } from '../lib/store.js';
import { SECTIONS, sectionOf, isGlobal } from '../registry.jsx';
import { href } from '../router.js';

const KEEPABLE = ['today', 'games', 'teams', 'players', 'lineups', 'stanford', 'prospects', 'homecourt', 'sims', 'market', 'about',
  'bracket', 'matchup', 'conferences', 'styles', 'compare', 'awards', 'edge'];

/* Light is the default; 'dark' is opt-in. index.html sets data-theme from
 * localStorage before first paint; this keeps attribute + metas in sync. */
function applyTheme(t) {
  document.documentElement.setAttribute('data-theme', t);
  document.querySelector('meta[name="color-scheme"]')?.setAttribute('content', t);
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', t === 'dark' ? '#1c1b19' : '#ffffff');
}

function ThemeToggle() {
  const [theme, setTheme] = useState(() => (store.get('ft:theme', 'light') === 'dark' ? 'dark' : 'light'));
  useEffect(() => { applyTheme(theme); }, [theme]);
  const next = theme === 'dark' ? 'light' : 'dark';
  return (
    <button className="theme-btn" type="button" title={`Switch to ${next} theme`}
            aria-label={`Switch to ${next} theme`}
            onClick={() => { store.set('ft:theme', next); setTheme(next); }}>
      {theme === 'dark' ? (
        /* sun — shown in dark mode (click returns to light) */
        <svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="4" fill="none" stroke="currentColor" strokeWidth="1.6" /><path d="M10 1.5v2.2M10 16.3v2.2M18.5 10h-2.2M3.7 10H1.5M16 4l-1.56 1.56M5.56 14.44 4 16M16 16l-1.56-1.56M5.56 5.56 4 4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>
      ) : (
        /* moon — shown in light mode (click switches to dark) */
        <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M16.8 12.2A7.2 7.2 0 0 1 7.8 3.2a7.2 7.2 0 1 0 9 9z" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" /></svg>
      )}
    </button>
  );
}

export default function Header({ INDEX, route }) {
  const seasons = INDEX.seasons[route.l] || [];
  const hasTransfers = s => ((INDEX.transfers || {})[route.l] || []).includes(s);
  const section = sectionOf(route.page);

  const switchLeague = l => {
    store.set('ft:league', l);
    const ss = INDEX.seasons[l];
    const s = ss.includes(route.s) ? route.s : ss[ss.length - 1];
    const keep = KEEPABLE.includes(route.page) ? route.page : (route.page === 'game' ? 'games' : 'teams');
    location.hash = `#/${l}/${s}/${keep}`;
  };
  const switchSeason = s => {
    const keep = route.page === 'game' ? 'games'
      : (route.page === 'transfers' && !hasTransfers(s)) ? 'players' : route.page;
    location.hash = `#/${route.l}/${s}/${keep}${route.page === 'team' ? '/' + route.id : ''}`;
  };

  const active = SECTIONS.find(s => s.key === section);
  const subPages = (active?.pages || []).filter(([p]) => p !== 'transfers' || hasTransfers(route.s));

  return (
    <header className="top">
      <div className="top-in">
        <a className="brand" href={`#/${route.l}/${route.s}/games`} aria-label="Floor Time home">
          <svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="14" fill="var(--accent)" /><path d="M2 16h28M16 2v28M6.2 6.2c5.5 5.5 5.5 14.1 0 19.6M25.8 6.2c-5.5 5.5-5.5 14.1 0 19.6" stroke="var(--surface)" strokeWidth="1.9" fill="none" strokeLinecap="round" /></svg>
          Floor Time
        </a>
        <nav className="nav sections" aria-label="Sections">
          {SECTIONS.map(s => (
            <a key={s.key} className={s.key === section ? 'on' : ''}
               href={href(route, s.pages[0][0])}>{s.name}</a>
          ))}
        </nav>
        <div className="top-controls">
          <div className="seg" role="group" aria-label="League">
            {['w', 'm'].map(l => (
              <button key={l} aria-pressed={route.l === l} onClick={() => switchLeague(l)}>{LEAGUE_NAME[l]}</button>
            ))}
          </div>
          <label className="season">
            <select aria-label="Season" value={route.s} onChange={e => switchSeason(+e.target.value)}>
              {seasons.slice().reverse().map(s => (
                <option key={s} value={s}>
                  {label(s)}{((INDEX.partial || {})[route.l] || []).includes(s) ? ' (late season)' : ''}
                </option>
              ))}
            </select>
          </label>
          <ThemeToggle />
        </div>
      </div>
      {subPages.length > 1 && (
        <div className="subnav-wrap">
          <nav className="subnav" aria-label={active?.name}>
            {subPages.map(([p, n]) => (
              <a key={p} className={route.page === p || (p === 'games' && route.page === 'game') || (p === 'teams' && route.page === 'team') ? 'on' : ''}
                 href={href(route, p)}>{n}</a>
            ))}
          </nav>
        </div>
      )}
    </header>
  );
}
