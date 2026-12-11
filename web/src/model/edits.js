/* Injury/minutes edits and the chosen ratings model, stored in localStorage
 * per league+season. React components re-render via useEdits() (lib/hooks.js),
 * which subscribes to the version counter bumped on every change. */
import { store } from '../lib/store.js';

let version = 0;
const listeners = new Set();
const bump = () => { version += 1; listeners.forEach(f => f()); };
export const subscribeEdits = f => { listeners.add(f); return () => listeners.delete(f); };
export const editsVersion = () => version;

export const adjKey = C => `ft:adj:${C.key}`;
export const modelKey = C => `ft:model:${C.key}`;

export function projModel(C) {
  const m = store.get(modelKey(C), C.meta.proj_model);
  return C.meta.models.some(x => x.key === m) ? m : C.meta.proj_model;
}
export function setProjModel(C, m) { store.set(modelKey(C), m); C.cache.clear(); bump(); }

export function getAdj(C, tid) { return (store.get(adjKey(C), {})[tid]) || { st: {}, min: {} }; }
export function setAdj(C, tid, a) {
  const all = store.get(adjKey(C), {});
  if (!Object.keys(a.st).length && !Object.keys(a.min).length) delete all[tid]; else all[tid] = a;
  store.set(adjKey(C), all);
  C.cache.clear();
  bump();
}
export function editedTeams(C) { return Object.keys(store.get(adjKey(C), {})).map(Number); }
export function clearEdits(C) { store.set(adjKey(C), {}); C.cache.clear(); bump(); }
