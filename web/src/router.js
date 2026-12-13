/* Hash routing, same URL scheme as the legacy site so old links keep working:
 *   #/<w|m>/<season>/<page>[/<id>][?query]
 * League-independent pages (registry GLOBAL_PAGES) also answer at #/<page>;
 * league and season then fall back to the remembered/latest values so the
 * header's controls still have something to show. */
import { useEffect, useState } from 'react';
import { store } from './lib/store.js';
import { isGlobal } from './registry.jsx';

export function parseHash(INDEX) {
  const [path, qs] = location.hash.replace(/^#\/?/, '').split('?');
  const all = path.split('/').filter(Boolean);
  const global = isGlobal(all[0]) ? all[0] : null;
  const parts = global ? all.slice(1) : all;
  const l = parts[0] === 'm' ? 'm' : parts[0] === 'w' ? 'w' : store.get('ft:league', 'w');
  const seasons = INDEX.seasons[l] || [];
  let s = +parts[1];
  if (!seasons.includes(s)) s = seasons[seasons.length - 1];
  return {
    l, s,
    page: global || parts[2] || 'today',
    id: global ? null : (parts[3] ?? null),
    q: Object.fromEntries(new URLSearchParams(qs || '')),
  };
}

export function useRoute(INDEX) {
  const [r, setR] = useState(() => parseHash(INDEX));
  useEffect(() => {
    const on = () => setR(parseHash(INDEX));
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, [INDEX]);
  useEffect(() => { store.set('ft:league', r.l); }, [r.l]);
  return r;
}

export const href = (route, page, id, q) => (isGlobal(page)
  ? `#/${page}${q ? '?' + new URLSearchParams(q) : ''}`
  : `#/${route.l}/${route.s}/${page}${id != null ? '/' + id : ''}${q ? '?' + new URLSearchParams(q) : ''}`);

export const go = (route, page, id, q) => { location.hash = href(route, page, id, q); };
