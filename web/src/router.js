/* Hash routing, same URL scheme as the legacy site so old links keep working:
 *   #/<w|m>/<season>/<page>[/<id>][?query]  */
import { useEffect, useState } from 'react';
import { store } from './lib/store.js';

export function parseHash(INDEX) {
  const [path, qs] = location.hash.replace(/^#\/?/, '').split('?');
  const parts = path.split('/').filter(Boolean);
  const l = parts[0] === 'm' ? 'm' : parts[0] === 'w' ? 'w' : store.get('ft:league', 'w');
  const seasons = INDEX.seasons[l] || [];
  let s = +parts[1];
  if (!seasons.includes(s)) s = seasons[seasons.length - 1];
  return { l, s, page: parts[2] || 'today', id: parts[3] ?? null, q: Object.fromEntries(new URLSearchParams(qs || '')) };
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

export const href = (route, page, id, q) =>
  `#/${route.l}/${route.s}/${page}${id != null ? '/' + id : ''}${q ? '?' + new URLSearchParams(q) : ''}`;

export const go = (route, page, id, q) => { location.hash = href(route, page, id, q); };
