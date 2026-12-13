import { Suspense, useEffect, useState } from 'react';
import { load } from './data/loader.js';
import { context } from './data/context.js';
import { useRoute } from './router.js';
import { PAGES, isGlobal } from './registry.jsx';
import Header from './components/Header.jsx';
import { Loading, Empty } from './components/ui.jsx';
import { label, dayShort } from './lib/format.js';

export default function App() {
  const [INDEX, setIndex] = useState(null);
  useEffect(() => { load('index').then(setIndex); }, []);
  if (!INDEX) return <Loading />;
  return <Shell INDEX={INDEX} />;
}

function Shell({ INDEX }) {
  const route = useRoute(INDEX);
  const [ctx, setCtx] = useState(null);   // { key, C } so a stale C never renders under a new route
  const [err, setErr] = useState(null);
  const key = `${route.l}/${route.s}`;

  useEffect(() => {
    let live = true;
    setErr(null);
    context(INDEX, route.l, route.s).then(
      C => { if (live) setCtx({ key, C }); },
      e => { if (live) { console.error(e); setErr(e); } });
    return () => { live = false; };
  }, [INDEX, key]);

  useEffect(() => { window.scrollTo(0, 0); }, [key, route.page, route.id]);

  const C = ctx && ctx.key === key ? ctx.C : null;
  const Page = PAGES[route.page] || PAGES.today;

  return (
    <>
      <Header INDEX={INDEX} route={route} />
      <main id="main">
        {err ? <Empty>This page didn't load: {err.message}. Try another season or league from the header.</Empty>
          : !C ? <Loading />
          : (
            <>
              {isGlobal(route.page) ? null : <CoverageNote C={C} route={route} />}
              <Suspense fallback={<Loading />}>
                <Page C={C} route={route} />
              </Suspense>
            </>
          )}
      </main>
      <footer id="foot">
        {C && (
          <>
            Data: ESPN play-by-play via the sportsdataverse (wehoop / hoopR) releases, through {C.meta.last_game || '—'}.
            Ratings and projections rebuilt {C.meta.updated}. <a href={`#/${route.l}/${route.s}/about`}>About the model</a> ·{' '}
            <a href="https://github.com/lukemcfaul/cbb-rapm">Code on GitHub</a>.
          </>
        )}
      </footer>
    </>
  );
}

function CoverageNote({ C, route }) {
  const cv = C.meta.coverage;
  if (!cv) return null;
  const start = new Date(cv.start + 'T12:00:00').toLocaleDateString('en-US', { month: 'long', day: 'numeric', year: 'numeric' });
  return (
    <p className="cover">
      Late-season ratings only. ESPN's play-by-play has substitutions starting {start}, so {label(route.s)} ratings
      use {cv.games.toLocaleString()} of {cv.of.toLocaleString()} games ({dayShort(cv.start)} to {dayShort(cv.end)}).
      Schedules and results cover the full season.
    </p>
  );
}
