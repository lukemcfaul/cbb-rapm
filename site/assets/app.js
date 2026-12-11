/* Floor Time — single-page app over the static data files in data/.
 *
 * Routes:  #/<w|m>/<season>/<page>[/<id>][?query]
 *   games (default; ?d=YYYY-MM-DD) · game/<id> · teams · team/<id> · players · lineups · transfers · about
 *
 * Projection model (mirrors src/hoops/project.py):
 *   each player's minutes = season MPG, scaled so the active rotation fills 200 (cap 40);
 *   team O = Σ ORAPM·min/40, D = Σ DRAPM·min/40;
 *   pts/100 = level ± HCA/2 + O_own − D_opp;  possessions = pace_h·pace_a / league pace.
 * Injuries and minute edits are stored per team in localStorage and apply to every game.
 */
(() => {
'use strict';

const FT = window.FT;
const INDEX = FT.store.index;
const LEAGUE_NAME = { w: "Women's", m: "Men's" };
const SPORT = { w: 'womens-college-basketball', m: 'mens-college-basketball' };
const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

/* ------------------------------------------------------------------ storage */
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode */ } },
};

/* ------------------------------------------------------------------ loading */
function load(key) {
  if (key in FT.store) return Promise.resolve(FT.store[key]);
  return new Promise((resolve, reject) => {
    (FT.waits[key] = FT.waits[key] || []).push(resolve);
    if (FT.waits[key].length > 1) return;
    const s = document.createElement('script');
    s.src = `data/${key}.js`;
    s.onerror = () => { delete FT.waits[key]; FT.store[key] = null; resolve(null); };
    document.head.appendChild(s);
  });
}

const CTX = {};
async function context(l, s) {
  const key = `${l}/${s}`;
  if (CTX[key]) return CTX[key];
  const [meta, players, teams, sched, odds] = await Promise.all(
    ['meta', 'players', 'teams', 'schedule'].map(f => load(`${key}/${f}`))
      .concat([s === Math.max(...INDEX.seasons[l]) ? load(`${key}/odds`) : null]));
  if (!meta) throw new Error(`No data for ${key}`);
  meta.profile = meta.profile || {};
  const P = players.rows.map(r => Object.fromEntries(players.cols.map((c, i) => [c, r[i]])));
  const byId = new Map(P.map(p => [p.id, p]));
  const T = teams.teams;
  const tById = new Map(T.map(t => [t.id, t]));
  const G = sched.games.map(r => Object.fromEntries(sched.cols.map((c, i) => [c, r[i]])));
  // betting line as the home margin it implies: finals carry ESPN's listed line, upcoming games the current one
  G.forEach(g => { g.ld = localDay(g.date); const o = odds && odds[g.id]; if (o) { g.odds = o; if (g.state !== 'F') g.line = o.spread; } });
  const C = { l, s, key, meta, P, byId, T, tById, G, others: sched.others, lgPace: teams.lg_pace,
              cache: new Map() };
  P.forEach(p => { p.team = tById.get(p.team_id); });
  CTX[key] = C;
  return C;
}

/* ------------------------------------------------------------------ formatting */
const sign = x => { const r = Math.round(x * 10) / 10; return (r > 0 ? '+' : r < 0 ? '−' : '') + Math.abs(r).toFixed(1); };
const fr = x => x == null || !isFinite(x) ? '—' : sign(x);
const f1 = x => x == null || !isFinite(x) ? '—' : x.toFixed(1);
const f0 = x => x == null || !isFinite(x) ? '—' : Math.round(x).toString();
const pct = x => Math.round(x * 100) + '%';
const cls = x => x == null ? '' : x >= 0 ? 'num-good' : 'num-bad';
const rv = (x, scale = 10) => x == null ? '<span class="muted">—</span>' :
  `<span class="rv ${cls(x)}">${fr(x)}<i style="width:${Math.min(Math.abs(x) / scale, 1) * 42}px;background:${x >= 0 ? 'var(--good)' : 'var(--bad)'}"></i></span>`;
const logo = id => `https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/${id}.png&h=80&w=80`;
const headshot = (l, id) => `https://a.espncdn.com/combiner/i?img=/i/headshots/${SPORT[l]}/players/full/${id}.png&w=140&h=102`;
const img = (src, alt = '', cl = '') => `<img src="${src}" alt="${esc(alt)}" class="${cl}" loading="lazy" onerror="this.style.visibility='hidden'">`;
function localDay(iso) { const d = new Date(iso); return isNaN(d) ? '' : d.toLocaleDateString('en-CA'); }
const todayStr = () => new Date().toLocaleDateString('en-CA');
const dayLong = d => new Date(d + 'T12:00:00').toLocaleDateString('en-US', { weekday: 'long', month: 'long', day: 'numeric' });
const dayShort = d => new Date(d + 'T12:00:00').toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
const timeOf = iso => new Date(iso).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
const label = s => `${s - 1}–${String(s).slice(2)}`;
const href = (page, id, q) => `#/${R.l}/${R.s}/${page}${id != null ? '/' + id : ''}${q ? '?' + new URLSearchParams(q) : ''}`;
const teamName = (C, id, short = true) => { const t = C.tById.get(id); return t ? (short ? t.short : t.name) : (C.others[id] || 'TBD'); };
const recStr = t => t ? `${t.w}–${t.l}` : '';
const conf = t => t && t.conf ? t.conf : '';

/* ------------------------------------------------------------------ projections */
const adjKey = C => `ft:adj:${C.key}`;
const modelKey = C => `ft:model:${C.key}`;
function projModel(C) {
  const m = store.get(modelKey(C), C.meta.proj_model);
  return C.meta.models.some(x => x.key === m) ? m : C.meta.proj_model;
}
function setProjModel(C, m) { store.set(modelKey(C), m); C.cache.clear(); }
function getAdj(C, tid) { return (store.get(adjKey(C), {})[tid]) || { st: {}, min: {} }; }
function setAdj(C, tid, a) {
  const all = store.get(adjKey(C), {});
  if (!Object.keys(a.st).length && !Object.keys(a.min).length) delete all[tid]; else all[tid] = a;
  store.set(adjKey(C), all);
  C.cache.clear();
}
function editedTeams(C) { return Object.keys(store.get(adjKey(C), {})).map(Number); }

/* scale season minutes so active players fill 200; locked minutes stay put (cap 40 each) */
function allocate(rows) {
  const TEAM = 200, CAP = 40;
  rows.forEach(r => { r.min = 0; });
  const act = rows.filter(r => r.status === 'in');
  let left = TEAM;
  act.filter(r => r.locked != null).forEach(r => { r.min = Math.min(Math.max(r.locked, 0), CAP); left -= r.min; });
  let free = act.filter(r => r.locked == null && r.mpg > 0);
  while (free.length && left > 1e-6) {
    const tot = free.reduce((a, r) => a + r.mpg, 0);
    const capped = free.filter(r => r.mpg / tot * left >= CAP - 1e-9);
    if (!capped.length) { free.forEach(r => { r.min = r.mpg / tot * left; }); break; }
    capped.forEach(r => { r.min = CAP; left -= CAP; });
    free = free.filter(r => !capped.includes(r));
  }
  return rows;
}

function rotation(C, tid) {
  const t = C.tById.get(tid);
  if (!t) return [];
  const a = getAdj(C, tid);
  return allocate(t.roster.map(([id, mpg, gp, missed]) => {
    // everyone starts IN at their season average; OUT only when the user says so
    const st = a.st[id] || 'in';
    return { id, p: C.byId.get(id), mpg, gp, missed, status: st,
             edited: id in a.st || id in a.min, locked: id in a.min ? a.min[id] : null };
  }));
}

function strength(C, tid) {
  const m = projModel(C);
  const ck = `s:${tid}:${m}`;
  if (C.cache.has(ck)) return C.cache.get(ck);
  const t = C.tById.get(tid);
  let out;
  if (!t) {
    const k = C.meta.consts[m] || C.meta.consts.ridge;
    out = { O: 5 * k.nd1_o, D: 5 * k.nd1_d, pace: C.lgPace, nonD1: true, total: 200 };
  } else {
    const rot = rotation(C, tid);
    let O = 0, D = 0, total = 0;
    rot.forEach(r => {
      if (!r.min || !r.p) return;
      O += (r.p[`o_${m}`] || 0) * r.min / 40;
      D += (r.p[`d_${m}`] || 0) * r.min / 40;
      total += r.min;
    });
    out = { O, D, net: O + D, pace: t.pace || C.lgPace, total, rot };
  }
  C.cache.set(ck, out);
  return out;
}

function normCdf(z) { // Abramowitz–Stegun 7.1.26
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z / 2);
  return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

/* the home team's home-court term in per-100 units (meta.hca_team from the
   multi-season game-score fit; falls back to the league value, then the stint fit) */
function hcaFor(C, k, homeId) {
  const t = C.meta.hca_team && C.meta.hca_team[homeId];
  return t != null ? t : (C.meta.hca100 != null ? C.meta.hca100 : k.hca);
}

function project(C, g) {
  const m = projModel(C);
  const k = C.meta.consts[m] || C.meta.consts.ridge;
  const H = strength(C, g.home), A = strength(C, g.away);
  if (H.nonD1 && A.nonD1) return null;
  const bump = g.neutral ? 0 : hcaFor(C, k, g.home) / 2;
  const h100 = k.level + bump + H.O - A.D;
  const a100 = k.level - bump + A.O - H.D;
  const poss = H.pace * A.pace / C.lgPace;
  const hs = h100 * poss / 100, as = a100 * poss / 100;
  return { hs, as, margin: hs - as, poss, wpHome: normCdf((hs - as) / C.meta.sd), H, A };
}

/* projected margin with explicit minutes (used for completed games' box scores) */
function projectWithMinutes(C, g, minsHome, minsAway) {
  const m = projModel(C), k = C.meta.consts[m] || C.meta.consts.ridge;
  const side = (tid, mins) => {
    if (!C.tById.get(tid) || !mins) return { O: 5 * k.nd1_o, D: 5 * k.nd1_d, pace: C.lgPace };
    const tot = mins.reduce((a, r) => a + r[1], 0) || 200;
    let O = 0, D = 0;
    mins.forEach(([id, mn]) => { const p = C.byId.get(id); if (p) { O += (p[`o_${m}`] || 0) * mn / tot * 5; D += (p[`d_${m}`] || 0) * mn / tot * 5; } });
    return { O, D, pace: C.tById.get(tid).pace || C.lgPace };
  };
  const H = side(g.home, minsHome), A = side(g.away, minsAway);
  const bump = g.neutral ? 0 : hcaFor(C, k, g.home) / 2;
  const poss = H.pace * A.pace / C.lgPace;
  const hs = (k.level + bump + H.O - A.D) * poss / 100, as = (k.level - bump + A.O - H.D) * poss / 100;
  return { hs, as, margin: hs - as, wpHome: normCdf((hs - as) / C.meta.sd) };
}

/* ------------------------------------------------------------------ routing */
const R = { l: 'w', s: null, page: 'games', id: null, q: {} };
function parseHash() {
  const [path, qs] = location.hash.replace(/^#\/?/, '').split('?');
  const parts = path.split('/').filter(Boolean);
  const l = parts[0] === 'm' ? 'm' : parts[0] === 'w' ? 'w' : store.get('ft:league', 'w');
  const seasons = INDEX.seasons[l] || [];
  let s = +parts[1];
  if (!seasons.includes(s)) s = seasons[seasons.length - 1];
  return { l, s, page: parts[2] || 'games', id: parts[3] ?? null, q: Object.fromEntries(new URLSearchParams(qs || '')) };
}

function header() {
  const seasons = INDEX.seasons[R.l] || [];
  const hasTransfers = (INDEX.transfers[R.l] || []).includes(R.s);
  const nav = [['games', 'Schedule'], ['teams', 'Teams'], ['players', 'Players'], ['lineups', 'Lineups'], ['stanford', 'Stanford'], ['prospects', 'Prospects'], ['homecourt', 'Home court'],
    ...(hasTransfers ? [['transfers', 'Transfers']] : []), ['about', 'About']];
  const on = p => (R.page === p || (p === 'games' && R.page === 'game') || (p === 'teams' && R.page === 'team')) ? 'on' : '';
  $('#top').innerHTML = `
    <a class="brand" href="#/${R.l}/${R.s}/games" aria-label="Floor Time home">
      <svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="14" fill="#e5671b"/><path d="M2 16h28M16 2v28M6 6c5 5 5 15 0 20M26 6c-5 5-5 15 0 20" stroke="#15202b" stroke-width="1.6" fill="none"/></svg>
      Floor Time</a>
    <div class="seg" role="group" aria-label="League">
      ${['w', 'm'].map(l => `<button data-league="${l}" aria-pressed="${R.l === l}">${LEAGUE_NAME[l]}</button>`).join('')}
    </div>
    <nav class="nav">${nav.map(([p, n]) => `<a class="${on(p)}" href="#/${R.l}/${R.s}/${p}">${n}</a>`).join('')}</nav>
    <label class="season"><span class="sr" hidden>Season</span>
      <select id="season-pick" aria-label="Season">${seasons.slice().reverse().map(s => `<option value="${s}" ${s === R.s ? 'selected' : ''}>${label(s)}${((INDEX.partial || {})[R.l] || []).includes(s) ? ' (late season)' : ''}</option>`).join('')}</select>
    </label>`;
  $$('[data-league]').forEach(b => b.onclick = () => {
    const l = b.dataset.league;
    store.set('ft:league', l);
    const ss = INDEX.seasons[l];
    const s = ss.includes(R.s) ? R.s : ss[ss.length - 1];
    const keep = ['games', 'teams', 'players', 'lineups', 'stanford', 'prospects', 'homecourt', 'about'].includes(R.page) ? R.page : (R.page === 'game' ? 'games' : 'teams');
    location.hash = `#/${l}/${s}/${keep}`;
  });
  $('#season-pick').onchange = e => {
    const s = +e.target.value;
    const keep = R.page === 'game' ? 'games' : (R.page === 'transfers' && !(INDEX.transfers[R.l] || []).includes(s)) ? 'players' : R.page;
    location.hash = `#/${R.l}/${s}/${keep}${R.page === 'team' ? '/' + R.id : ''}`;
  };
}

async function route() {
  const prevKey = `${R.l}/${R.s}`;
  Object.assign(R, parseHash());
  if (`${R.l}/${R.s}` !== prevKey) R.state = null;
  store.set('ft:league', R.l);
  header();
  const main = $('#main');
  main.innerHTML = '<div class="loading">Loading…</div>';
  try {
    const C = await context(R.l, R.s);
    const page = PAGES[R.page] || PAGES.games;
    await page(C, main);
    const cv = C.meta.coverage;
    if (cv) main.insertAdjacentHTML('afterbegin', `<p class="cover">Late-season ratings only. ESPN's play-by-play has substitutions starting ${new Date(cv.start + 'T12:00:00').toLocaleDateString('en-US', { month: 'long', day: 'numeric', year: 'numeric' })}, so ${label(R.s)} ratings use ${cv.games.toLocaleString()} of ${cv.of.toLocaleString()} games (${dayShort(cv.start)} to ${dayShort(cv.end)}). Schedules and results cover the full season.</p>`);
    $('#foot').innerHTML = `Data: ESPN play-by-play via the sportsdataverse (wehoop / hoopR) releases, through ${C.meta.last_game || '—'}. Ratings and projections rebuilt ${C.meta.updated}.
      <a href="https://github.com/lukemcfaul/cbb-rapm">Code on GitHub</a>.`;
  } catch (e) {
    console.error(e);
    main.innerHTML = `<div class="empty">This page didn't load: ${esc(e.message)}. Try another season or league from the header.</div>`;
  }
  if (!R.keepScroll) window.scrollTo(0, 0);
  R.keepScroll = false;
}

/* ------------------------------------------------------------------ shared bits */
function sortable(table, state, onSort) {
  $$('th[data-k]', table).forEach(th => {
    th.classList.toggle(state.dir, th.dataset.k === state.k);
    th.onclick = () => {
      const k = th.dataset.k;
      if (state.k === k) state.dir = state.dir === 'desc' ? 'asc' : 'desc';
      else { state.k = k; state.dir = th.dataset.dir || 'desc'; }
      $$('th[data-k]', table).forEach(h => h.classList.remove('asc', 'desc'));
      th.classList.add(state.dir);
      onSort();
    };
  });
}
function cmp(k, dir) {
  return (a, b) => {
    let va = typeof k === 'function' ? k(a) : a[k], vb = typeof k === 'function' ? k(b) : b[k];
    if (va == null) return 1; if (vb == null) return -1;
    if (typeof va === 'string') return dir === 'asc' ? va.localeCompare(vb) : vb.localeCompare(va);
    return dir === 'asc' ? va - vb : vb - va;
  };
}
function wpBar(C, g, pr) {
  const ha = C.tById.get(g.home), aa = C.tById.get(g.away);
  const hc = ha && ha.color ? '#' + ha.color : '#667385', ac = aa && aa.color ? '#' + aa.color : '#9aa6b5';
  return `<div class="wpbar" aria-hidden="true"><i style="width:${(1 - pr.wpHome) * 100}%;background:${ac}"></i><i style="width:${pr.wpHome * 100}%;background:${hc}"></i></div>`;
}
function favText(C, g, pr) {
  const homeFav = pr.margin >= 0;
  const name = teamName(C, homeFav ? g.home : g.away);
  const p = homeFav ? pr.wpHome : 1 - pr.wpHome;
  return `${esc(name)} ${pct(p)}`;
}
function lineText(C, g) {
  if (g.line == null) return '';
  return g.line === 0 ? 'pick’em' : `${esc(teamName(C, g.line > 0 ? g.home : g.away))} −${Math.abs(g.line).toFixed(1)}`;
}
function modelPicker(C, id = 'model-pick') {
  return `<label>Ratings <select id="${id}">${C.meta.models.filter(m => m.key === 'ridge' || m.key === 'prior').map(m =>
    `<option value="${m.key}" ${m.key === projModel(C) ? 'selected' : ''}>${esc(m.label)}</option>`).join('')}</select></label>`;
}
function editsNote(C) {
  const ed = editedTeams(C);
  if (!ed.length) return '';
  return `<span class="tag edit" title="${esc(ed.map(t => teamName(C, t)).join(', '))}">${ed.length} team${ed.length > 1 ? 's' : ''} with injury or minutes edits</span>
    <button class="btn ghost" id="clear-edits">Clear all edits</button>`;
}
function bindEditsNote(C, rerender) {
  const b = $('#clear-edits');
  if (b) b.onclick = () => { store.set(adjKey(C), {}); C.cache.clear(); rerender(); };
}

/* ------------------------------------------------------------------ page: schedule */
const PAGES = {};
PAGES.games = async (C, main) => {
  const days = [...new Set(C.G.map(g => g.ld))].filter(Boolean).sort();
  const today = todayStr();
  let d = R.q.d && days.includes(R.q.d) ? R.q.d : null;
  if (!d) d = days.find(x => x >= today) || days[days.length - 1];
  const i = days.indexOf(d);
  const near = days.slice(Math.max(0, i - 6), i + 8);
  const confs = [...new Set(C.T.map(conf).filter(Boolean))].sort();
  const st = R.state = R.state && R.state.page === 'games' ? R.state : { page: 'games', conf: '', q: '', top: false };

  const draw = () => {
    const q = st.q.toLowerCase();
    const games = C.G.filter(g => g.ld === d).filter(g => {
      const h = C.tById.get(g.home), a = C.tById.get(g.away);
      if (st.conf && conf(h) !== st.conf && conf(a) !== st.conf) return false;
      if (st.top && !((h && h.ap) || (a && a.ap))) return false;
      if (q && !(teamName(C, g.home, false) + ' ' + teamName(C, g.away, false)).toLowerCase().includes(q)) return false;
      return true;
    }).sort((a, b) => a.date.localeCompare(b.date) || a.id - b.id);
    const nF = games.filter(g => g.state === 'F').length;
    $('#glist').innerHTML = games.length ? games.map(g => gameRow(C, g)).join('') :
      `<div class="empty">No games match these filters on ${dayLong(d)}. Clear the filters or pick another day.</div>`;
    $('#gcount').textContent = `${games.length} game${games.length === 1 ? '' : 's'}${nF && nF < games.length ? `, ${nF} final` : ''}`;
  };

  main.innerHTML = `
    <div class="datebar">
      <a class="btn" href="${href('games', null, { d: days[Math.max(0, i - 1)] })}" aria-label="Previous day">‹</a>
      <h1 class="day">${dayLong(d)}</h1>
      <a class="btn" href="${href('games', null, { d: days[Math.min(days.length - 1, i + 1)] })}" aria-label="Next day">›</a>
      <input type="date" id="dpick" value="${d}" min="${days[0]}" max="${days[days.length - 1]}" aria-label="Pick a date">
      ${days.includes(today) && d !== today ? `<a class="btn ghost" href="${href('games', null, { d: today })}">Today</a>` : ''}
    </div>
    <p class="lede">${LEAGUE_NAME[R.l]} D1, ${label(R.s)}. Upcoming games show the projected score; open a game to mark injuries or change minutes.</p>
    <div class="strip">${near.map(x => {
      const n = C.G.filter(g => g.ld === x).length;
      return `<a href="${href('games', null, { d: x })}" class="${x === d ? 'on' : ''}">${new Date(x + 'T12:00:00').toLocaleDateString('en-US', { weekday: 'short' })}<b>${dayShort(x)}</b><span class="n">${n}</span></a>`;
    }).join('')}</div>
    <div class="bar">
      <input type="search" id="gq" placeholder="Find a team" value="${esc(st.q)}" aria-label="Find a team">
      <label>Conference <select id="gconf"><option value="">All</option>${confs.map(c => `<option ${c === st.conf ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select></label>
      <label><input type="checkbox" id="gtop" ${st.top ? 'checked' : ''}> Ranked teams only</label>
      ${modelPicker(C)}
      <span class="grow"></span>${editsNote(C)}
      <span class="count" id="gcount"></span>
    </div>
    <div class="games" id="glist"></div>`;
  $('#dpick').onchange = e => {
    const v = e.target.value;
    const near2 = days.find(x => x >= v) || days[days.length - 1];
    location.hash = href('games', null, { d: near2 });
  };
  $('#gq').oninput = e => { st.q = e.target.value; draw(); };
  $('#gconf').onchange = e => { st.conf = e.target.value; draw(); };
  $('#gtop').onchange = e => { st.top = e.target.checked; draw(); };
  $('#model-pick').onchange = e => { setProjModel(C, e.target.value); draw(); };
  bindEditsNote(C, () => { R.keepScroll = true; route(); });
  draw();
  const on = $('.strip a.on'); if (on) on.scrollIntoView({ block: 'nearest', inline: 'center' });
};

function teamLine(C, g, side, won, lost) {
  const id = g[side], t = C.tById.get(id);
  return `<div class="t ${lost ? 'lost' : ''}">${img(logo(id))}
    <span class="nm">${t && t.ap ? `<span class="tag ap">${t.ap}</span>` : ''}${esc(teamName(C, id))}</span>
    <span class="rec">${t ? recStr(t) : 'non-D1'}</span></div>`;
}
function gameRow(C, g) {
  const fin = g.state === 'F';
  const pr = project(C, g);
  let when = `<b>${fin ? 'Final' : g.state === 'P' ? 'Postponed' : g.state === 'C' ? 'Canceled' : timeOf(g.date)}</b>${g.tv ? esc(g.tv) : ''}`;
  let sc = '', wp = '';
  if (fin) {
    const hw = g.hs > g.as;
    sc = `<span class="${hw ? 'lostsc' : 'won'}">${g.as}</span><span class="${hw ? 'won' : 'lostsc'}">${g.hs}</span>`;
    if (pr) wp = `<div class="wp">Model now: ${esc(teamName(C, pr.margin >= 0 ? g.home : g.away))} by ${f1(Math.abs(pr.margin))}</div>`;
  } else if (pr && g.state === 'S') {
    sc = `<span class="proj">${Math.round(pr.as)}</span><span class="proj">${Math.round(pr.hs)}</span>`;
    wp = `${wpBar(C, g, pr)}<div class="wp">${favText(C, g, pr)} · by ${f1(Math.abs(pr.margin))}</div>${g.line != null ? `<div class="wp">Line: ${lineText(C, g)}</div>` : ''}`;
  }
  const kind = [g.neutral ? 'Neutral site' : '', g.conf ? 'Conference' : '', g.post ? 'Postseason' : '', g.note].filter(Boolean).join(' · ');
  const hw = fin && g.hs > g.as, aw = fin && g.as > g.hs;
  return `<a class="g" href="${href('game', g.id)}">
    <div class="when">${when}</div>
    <div class="teams">${teamLine(C, g, 'away', aw, hw)}${teamLine(C, g, 'home', hw, aw)}${kind ? `<div class="kind">${esc(kind)}</div>` : ''}</div>
    <div class="sc">${sc}</div>
    <div class="wpcol">${fin ? '' : ''}${wp}</div></a>`;
}

/* ------------------------------------------------------------------ page: game */
PAGES.game = async (C, main) => {
  const g = C.G.find(x => String(x.id) === String(R.id));
  if (!g) { main.innerHTML = '<div class="empty">That game isn\'t on this season\'s schedule. Pick a game from the Schedule page.</div>'; return; }
  const fin = g.state === 'F';
  const boxes = fin ? await Promise.all([g.away, g.home].map(t => C.tById.get(t) ? load(`${C.key}/box/${t}`) : null)) : [null, null];
  const bx = { away: boxes[0] && boxes[0][g.id], home: boxes[1] && boxes[1][g.id] };

  const side = s => {
    const id = g[s], t = C.tById.get(id);
    const nm = t ? `<a href="${href('team', id)}">${esc(t.short)}</a>` : esc(teamName(C, id));
    return `<div class="side ${s}">${img(logo(id), teamName(C, id))}<div>
      <div class="nm">${t && t.ap ? `<span style="color:#9fb0c2;font-size:.7em">${t.ap} </span>` : ''}${nm}</div>
      <div class="rec">${t ? `${recStr(t)}${t.conf ? ' · ' + esc(t.conf) : ''}` : 'Non-D1 opponent'}</div></div></div>`;
  };
  const venue = [g.neutral ? 'Neutral site' : `at ${esc(teamName(C, g.home))}`, g.conf ? 'Conference game' : '', g.post ? 'Postseason' : '', esc(g.note), esc(g.tv)].filter(Boolean).join(' · ');

  main.innerHTML = `
    <p class="small muted" style="margin:0 0 10px"><a href="${href('games', null, { d: g.ld })}">‹ ${dayLong(g.ld)}</a></p>
    <section class="board" aria-live="polite">
      ${side('away')}
      <div class="mid"><div class="digits"><span class="n" id="sa">–</span><span class="dash">–</span><span class="n" id="sh">–</span></div>
        <div class="status" id="bstatus"></div></div>
      ${side('home')}
      <div class="wpbar" id="bwp"></div>
      <div class="foot" id="bfoot"></div>
    </section>
    <div class="bar">${!fin ? modelPicker(C) : ''}<span class="small muted">${venue} · ${fin ? 'Final' : `${new Date(g.date).toLocaleString('en-US', { weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })}`}</span></div>
    <div id="gbody"></div>`;

  const flash = (el, v) => { if (el.textContent !== v) { el.textContent = v; el.classList.add('flash'); setTimeout(() => el.classList.remove('flash'), 260); } };
  const updateBoard = () => {
    const pr = project(C, g);
    const foot = $('#bfoot');
    if (fin) {
      $('#sa').textContent = g.as; $('#sh').textContent = g.hs;
      $('#bstatus').textContent = 'FINAL';
      const pa = bx.away && bx.home ? projectWithMinutes(C, g, bx.home, bx.away) : null;
      foot.innerHTML = [
        pr ? `<div><b>${esc(teamName(C, pr.margin >= 0 ? g.home : g.away))} by ${f1(Math.abs(pr.margin))}</b>Model today, season-average minutes</div>` : '',
        pa ? `<div><b>${esc(teamName(C, pa.margin >= 0 ? g.home : g.away))} by ${f1(Math.abs(pa.margin))}</b>Model with the minutes actually played</div>` : '',
        `<div><b>${esc(teamName(C, g.hs > g.as ? g.home : g.away))} by ${Math.abs(g.hs - g.as)}</b>Actual result</div>`,
        g.line != null ? `<div><b>${lineText(C, g)}</b>Betting line (ESPN)</div>` : '',
      ].join('');
      $('#bwp').style.display = 'none';
      return;
    }
    if (!pr || g.state !== 'S') {
      $('#bstatus').textContent = g.state === 'P' ? 'POSTPONED' : g.state === 'C' ? 'CANCELED' : 'NO PROJECTION';
      foot.innerHTML = ''; $('#bwp').style.display = 'none'; return;
    }
    flash($('#sa'), String(Math.round(pr.as))); flash($('#sh'), String(Math.round(pr.hs)));
    $('#bstatus').textContent = 'PROJECTED';
    $('#bwp').outerHTML = wpBar(C, g, pr).replace('class="wpbar"', 'class="wpbar" id="bwp"');
    foot.innerHTML = `
      <div><b>${esc(teamName(C, g.away))} ${pct(1 - pr.wpHome)}</b>Win probability</div>
      <div><b>${esc(teamName(C, g.home))} ${pct(pr.wpHome)}</b>Win probability</div>
      <div><b>${esc(teamName(C, pr.margin >= 0 ? g.home : g.away))} by ${f1(Math.abs(pr.margin))}</b>Projected margin</div>
      <div><b>${f1(pr.hs + pr.as)}</b>Projected total</div>
      <div><b>${f1(pr.poss)}</b>Possessions each</div>
      ${g.line != null ? `<div><b>${lineText(C, g)}</b>Betting line${g.odds && g.odds.book ? ` (${esc(g.odds.book)})` : ''}; model differs by ${f1(Math.abs(pr.margin - g.line))}</div>` : ''}
      ${g.odds && g.odds.total != null ? `<div><b>${g.odds.total}</b>Over/under; model ${pr.hs + pr.as > g.odds.total ? 'higher' : 'lower'} by ${f1(Math.abs(pr.hs + pr.as - g.odds.total))}</div>` : ''}`;
  };

  const body = $('#gbody');
  if (fin) {
    body.innerHTML = `<h2>Box score minutes</h2><div class="edit-grid">${['away', 'home'].map(s => boxTable(C, g[s], bx[s])).join('')}</div>
      <p class="note">Ratings are fit on the whole season, so “model” numbers for past games are in-sample, not a pre-game forecast. The About page has an honest out-of-sample test.</p>`;
    bindPlayerLinks(C, body);
  } else {
    body.innerHTML = `<h2>Who's playing</h2>
      <p class="note">Each player starts at their season average minutes, scaled so the five spots add to 200. Switch a player to OUT for an injury, or type minutes to override; everyone else's minutes rebalance. Edits are saved in this browser and apply to all of that team's games.</p>
      <div class="edit-grid"><div id="ed-away"></div><div id="ed-home"></div></div>`;
    ['away', 'home'].forEach(s => mountEditor(C, $(`#ed-${s}`), g[s], updateBoard, { compact: true }));
  }
  const mp = $('#model-pick');
  if (mp) mp.onchange = e => { setProjModel(C, e.target.value); ['away', 'home'].forEach(s => mountEditor(C, $(`#ed-${s}`), g[s], updateBoard, { compact: true })); updateBoard(); };
  updateBoard();
};

function boxTable(C, tid, rows) {
  const t = C.tById.get(tid);
  if (!t || !rows) return `<div class="ed"><div class="ed-h">${img(logo(tid))}<span class="nm">${esc(teamName(C, tid))}</span></div><div class="empty">No player data for this team.</div></div>`;
  const m = projModel(C);
  return `<div class="ed"><div class="ed-h">${img(logo(tid))}<span class="nm">${esc(t.short)}</span></div>
    <table><thead><tr><th class="l">Player</th><th>Min</th><th>Pts</th><th>Season RAPM</th></tr></thead><tbody>
    ${rows.map(([id, mn, pts]) => { const p = C.byId.get(id); return `<tr><td class="l">${p ? `<a href="#" data-pid="${id}">${esc(p.name)}</a>` : id}</td><td>${mn}</td><td>${pts}</td><td>${p ? rv(p[`r_${m}`]) : '—'}</td></tr>`; }).join('')}
    </tbody></table></div>`;
}

/* roster editor: status switch + minutes per player; calls onChange after edits */
function mountEditor(C, el, tid, onChange, opts = {}) {
  const t = C.tById.get(tid);
  if (!t) {
    el.innerHTML = `<div class="ed"><div class="ed-h">${img(logo(tid))}<span class="nm">${esc(teamName(C, tid))}</span></div>
      <div class="empty">Non-D1 team: no player ratings, so it's projected as a generic non-D1 lineup.</div></div>`;
    return;
  }
  const m = projModel(C);
  let drawing = false;
  const draw = () => {
    drawing = true;
    // blur first: replacing a focused input mid-edit fires change/blur during the swap
    if (el.contains(document.activeElement)) document.activeElement.blur();
    drawing = false;
    const S = strength(C, tid);
    const rot = S.rot;
    const a = getAdj(C, tid);
    const edited = Object.keys(a.st).length + Object.keys(a.min).length;
    el.innerHTML = `<div class="ed">
      <div class="ed-h">${img(logo(tid))}<span class="nm"><a href="${href('team', tid)}">${esc(t.short)}</a></span>
        <span class="small muted">Net ${fr(S.net)} · O ${fr(S.O)} · D ${fr(S.D)}</span></div>
      <table><thead><tr><th class="l">Status</th><th class="l">Player</th>${opts.compact ? '' : '<th>GP</th><th>PPG</th>'}<th>Avg min</th><th>Proj min</th>
        ${opts.compact ? '<th>RAPM</th>' : '<th>ORAPM</th><th>DRAPM</th><th>RAPM</th>'}</tr></thead>
      <tbody>${rot.map(r => {
        const p = r.p || { name: String(r.id) };
        const note = r.missed ? `<span class="tag" title="Team games since this player last played">missed last ${r.missed}</span>` : '';
        return `<tr class="${r.status === 'out' ? 'out' : ''}">
          <td class="st"><button class="sw" role="switch" aria-checked="${r.status === 'in'}" data-sw="${r.id}" aria-label="${esc(p.name)} playing"></button></td>
          <td class="l"><a href="#" data-pid="${r.id}">${esc(p.name)}</a> <span class="muted small">${esc(p.pos || '')}</span>${note}</td>
          ${opts.compact ? '' : `<td>${r.gp}</td><td>${f1(p.ppg)}</td>`}
          <td>${f1(r.mpg)}</td>
          <td><span class="mins"><input type="number" min="0" max="40" step="1" inputmode="numeric" value="${r.status === 'in' ? Math.round(r.min) : 0}"
               class="${r.locked != null ? 'locked' : ''}" data-min="${r.id}" ${r.status === 'out' ? 'disabled' : ''} aria-label="${esc(p.name)} minutes">
               <button data-unlock="${r.id}" title="Back to automatic minutes" aria-label="Unlock minutes">↺</button></span></td>
          ${opts.compact ? `<td>${rv(p[`r_${m}`])}</td>` : `<td>${rv(p[`o_${m}`], 6)}</td><td>${rv(p[`d_${m}`], 6)}</td><td>${rv(p[`r_${m}`])}</td>`}
        </tr>`;
      }).join('')}</tbody>
      <tfoot><tr><td></td><td class="l">Rotation total</td>${opts.compact ? '' : '<td></td><td></td>'}<td></td><td>${Math.round(S.total)}${Math.round(S.total) !== 200 ? ' <span class="tag out">≠ 200</span>' : ''}</td><td colspan="3"></td></tr></tfoot></table>
      <div class="ed-f"><span>${edited ? `${edited} edit${edited > 1 ? 's' : ''} saved for ${esc(t.short)}` : 'Using season averages for everyone'}</span>
        ${edited ? '<button class="btn" data-reset>Reset team</button>' : ''}</div></div>`;
    $$('[data-sw]', el).forEach(b => b.onclick = () => {
      const id = +b.dataset.sw, a2 = getAdj(C, tid);
      const r = rot.find(x => x.id === id);
      const next = r.status === 'in' ? 'out' : 'in';
      if (next === 'in') delete a2.st[id]; else a2.st[id] = next;
      if (next === 'out') delete a2.min[id];
      setAdj(C, tid, a2); draw(); onChange();
    });
    $$('[data-min]', el).forEach(inp => inp.onchange = () => {
      if (drawing) return;
      const id = +inp.dataset.min, a2 = getAdj(C, tid);
      const v = Math.max(0, Math.min(40, +inp.value || 0));
      a2.min[id] = v;
      setAdj(C, tid, a2); draw(); onChange();
    });
    $$('[data-unlock]', el).forEach(b => b.onclick = () => {
      const a2 = getAdj(C, tid); delete a2.min[+b.dataset.unlock];
      setAdj(C, tid, a2); draw(); onChange();
    });
    const rs = $('[data-reset]', el);
    if (rs) rs.onclick = () => { setAdj(C, tid, { st: {}, min: {} }); draw(); onChange(); };
    bindPlayerLinks(C, el);
  };
  draw();
}

/* ------------------------------------------------------------------ page: teams */
function expectedWins(C) {
  const ck = `xw:${projModel(C)}`;
  if (C.cache.has(ck)) return C.cache.get(ck);
  const xw = new Map(), left = new Map();
  C.G.forEach(g => {
    if (g.state !== 'S') return;
    const pr = project(C, g);
    if (!pr) return;
    [[g.home, pr.wpHome], [g.away, 1 - pr.wpHome]].forEach(([t, p]) => {
      if (!C.tById.get(t)) return;
      xw.set(t, (xw.get(t) || 0) + p); left.set(t, (left.get(t) || 0) + 1);
    });
  });
  const out = { xw, left };
  C.cache.set(ck, out);
  return out;
}

PAGES.teams = async (C, main) => {
  const confs = [...new Set(C.T.map(conf).filter(Boolean))].sort();
  const st = R.state && R.state.page === 'teams' ? R.state : (R.state = { page: 'teams', k: 'net', dir: 'desc', conf: '', q: '' });
  main.innerHTML = `<h1>Team ratings</h1>
    <p class="lede">Each team's rating is its players' RAPM weighted by the minutes they're expected to play, in points per 100 possessions against an average D1 team. Injuries you mark change it.</p>
    <div class="bar"><input type="search" id="tq" placeholder="Find a team" value="${esc(st.q)}" aria-label="Find a team">
      <label>Conference <select id="tconf"><option value="">All</option>${confs.map(c => `<option ${c === st.conf ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select></label>
      ${modelPicker(C)}<span class="grow"></span>${editsNote(C)}<span class="count" id="tcount"></span></div>
    <div class="tbl-wrap"><table id="tt"><thead><tr>
      <th data-k="rk" data-dir="asc">#</th><th class="l" data-k="name" data-dir="asc">Team</th><th class="l" data-k="conf" data-dir="asc">Conf</th>
      <th data-k="wpct">Record</th><th data-k="net">Rating</th><th data-k="O">Offense</th><th data-k="D">Defense</th>
      <th data-k="pace">Pace</th><th data-k="margin">Avg margin</th><th data-k="xw">Proj. record</th></tr></thead><tbody></tbody></table></div>
    <p class="note">Offense and defense are points per 100 added and prevented. Avg margin is the actual scoring margin per game. Projected record adds the win probability of every remaining game to the current record.</p>`;
  const draw = () => {
    const { xw, left } = expectedWins(C);
    let rows = C.T.map(t => {
      const S = strength(C, t.id);
      const x = xw.get(t.id) || 0, n = left.get(t.id) || 0;
      return { t, name: t.short, conf: t.conf, net: S.net, O: S.O, D: S.D, pace: t.pace, margin: t.margin,
               wpct: t.w + t.l ? t.w / (t.w + t.l) : 0, xw: t.w + x, xl: t.l + n - x };
    });
    rows.sort(cmp('net', 'desc')).forEach((r, i) => { r.rk = i + 1; });
    const q = st.q.toLowerCase();
    rows = rows.filter(r => (!st.conf || r.conf === st.conf) && (!q || r.t.name.toLowerCase().includes(q)));
    rows.sort(cmp(st.k, st.dir));
    $('#tcount').textContent = `${rows.length} teams`;
    $('#tt tbody').innerHTML = rows.map(r => `<tr class="click" data-href="${href('team', r.t.id)}">
      <td class="rank">${r.rk}</td>
      <td class="l"><span class="who">${img(logo(r.t.id))}<span class="nm">${r.t.ap ? `<span class="tag ap">${r.t.ap}</span>` : ''}${esc(r.t.short)}</span>${editedTeams(C).includes(r.t.id) ? '<span class="tag edit">edited</span>' : ''}</span></td>
      <td class="l muted">${esc(r.conf)}</td><td>${recStr(r.t)}</td>
      <td><b>${rv(r.net, 25)}</b></td><td>${rv(r.O, 15)}</td><td>${rv(r.D, 15)}</td>
      <td>${f1(r.pace)}</td><td class="${cls(r.margin)}">${fr(r.margin)}</td>
      <td>${Math.round(r.xw)}–${Math.round(r.xl)}</td></tr>`).join('');
    $$('#tt tr[data-href]').forEach(tr => tr.onclick = () => { location.hash = tr.dataset.href; });
  };
  sortable($('#tt'), st, draw);
  $('#tq').oninput = e => { st.q = e.target.value; draw(); };
  $('#tconf').onchange = e => { st.conf = e.target.value; draw(); };
  $('#model-pick').onchange = e => { setProjModel(C, e.target.value); draw(); };
  bindEditsNote(C, () => { R.keepScroll = true; route(); });
  draw();
};

/* scouting report: four factors with D1 ranks, then the generated notes */
function scoutingReport(C, t) {
  const r = t.report;
  if (!r) return '';
  const n = C.T.length;
  const F = [['efg', 'Shooting (eFG%)'], ['tov', 'Turnover rate'], ['orb', 'Off. rebound rate'], ['ftr', 'FT attempts per 100 shots']];
  const cell = v => v ? `<td>${v[0].toFixed(1)}</td><td class="${v[1] <= n * .15 ? 'num-good' : v[1] > n * .85 ? 'num-bad' : 'muted'}">${v[1]}</td>` : '<td>—</td><td></td>';
  const list = (title, items) => items && items.length ? `<h3>${title}</h3><ul>${items.map(x => `<li>${esc(x)}</li>`).join('')}</ul>` : '';
  return `<h2>Scouting report</h2>
    <div class="two"><div class="prose">
      ${list('Strengths', r.good)}${list('Weaknesses', r.bad)}${!r.good.length && !r.bad.length ? '<p class="note">Nothing in the four factors ranks in the top or bottom 15% of D1.</p>' : ''}
      ${list('Players to know', r.people)}${list('Specialists', r.notes)}${list('Style', r.style)}
      ${r.depth ? `<p class="note">Rotation: ${esc(r.depth)}.</p>` : ''}</div>
    <div><div class="tbl-wrap"><table><thead><tr><th class="l">Four factors</th><th>Offense</th><th>Rank</th><th>Defense</th><th>Rank</th></tr></thead><tbody>
      ${F.map(([k, nm]) => `<tr><td class="l">${nm}</td>${cell(r.ff['o_' + k])}${cell(r.ff['d_' + k])}</tr>`).join('')}
      </tbody></table></div><p class="note">Defense columns are what opponents do against this team. Ranks are out of ${n} D1 teams, 1 is best. Player lines use this-season ratings.</p></div></div>`;
}

/* ------------------------------------------------------------------ page: team */
PAGES.team = async (C, main) => {
  const tid = +R.id, t = C.tById.get(tid);
  if (!t) { main.innerHTML = `<div class="empty">This team has no ratings for ${label(R.s)}. Pick one from <a href="${href('teams')}">Teams</a>.</div>`; return; }
  const games = C.G.filter(g => g.home === tid || g.away === tid).sort((a, b) => a.date.localeCompare(b.date));

  main.innerHTML = `<div class="thead">${img(logo(tid), t.name)}<div>
      <h1>${t.ap ? `<span class="muted" style="font-size:.6em">${t.ap} </span>` : ''}${esc(t.name)}</h1>
      <div class="muted">${esc(t.conf)} · ${recStr(t)}${t.cw + t.cl ? ` (${t.cw}–${t.cl} conference)` : ''} · ${LEAGUE_NAME[R.l]} ${label(R.s)}</div></div></div>
    <div class="stats" id="tstats"></div>
    ${scoutingReport(C, t)}
    <div class="bar">${modelPicker(C)}</div>
    <h2>Rotation and injuries</h2>
    <p class="note">Mark injured players OUT or set minutes; the team rating, schedule projections, and every page on the site update.</p>
    <div id="ted"></div>
    <div class="two">
      <div><h2>Schedule</h2><div class="tbl-wrap"><table id="tsched"></table></div></div>
      <div><h2>Best five-player lineups</h2>${t.lineups.length ? `<div class="tbl-wrap"><table>
        <thead><tr><th class="l">Lineup</th><th>Poss</th><th>Net</th></tr></thead><tbody>
        ${t.lineups.map(([names, poss, mins, o, d, net]) => `<tr><td class="l" style="white-space:normal">${names.map(esc).join(', ')}<div class="small muted">${o.toFixed(1)} scored, ${d.toFixed(1)} allowed per 100</div></td><td>${poss}</td><td class="${cls(net)}"><b>${fr(net)}</b></td></tr>`).join('')}
        </tbody></table></div><p class="note">Raw on-court numbers, at least 50 possessions each way. <a href="${href('lineups', null, { team: tid })}">All combinations</a></p>` : '<p class="note">No five-player group has 50 possessions together yet.</p>'}</div>
    </div>`;

  const drawSummary = () => {
    const S = strength(C, tid);
    const all = C.T.map(x => strength(C, x.id).net).sort((a, b) => b - a);
    const rk = all.findIndex(v => v <= S.net) + 1;
    const { xw, left } = expectedWins(C);
    const x = xw.get(tid) || 0, n = left.get(tid) || 0;
    $('#tstats').innerHTML = `
      <div><b class="${cls(S.net)}">${fr(S.net)}</b><span>Rating, #${rk} of ${C.T.length}</span></div>
      <div><b class="${cls(S.O)}">${fr(S.O)}</b><span>Offense per 100</span></div>
      <div><b class="${cls(S.D)}">${fr(S.D)}</b><span>Defense per 100</span></div>
      <div><b>${f1(t.pace)}</b><span>Possessions per game</span></div>
      <div><b class="${cls(t.margin)}">${fr(t.margin)}</b><span>Actual margin per game</span></div>
      <div><b>${n ? `${Math.round(t.w + x)}–${Math.round(t.l + n - x)}` : recStr(t)}</b><span>${n ? 'Projected final record' : 'Final record'}</span></div>`;
    $('#tsched').innerHTML = `<thead><tr><th class="l">Date</th><th class="l">Opponent</th><th>Result</th><th>Win %</th></tr></thead><tbody>
      ${games.map(g => {
        const home = g.home === tid, opp = home ? g.away : g.home;
        const ot = C.tById.get(opp);
        const where = g.neutral ? 'vs' : home ? '' : '@';
        let res = '', wp = '';
        if (g.state === 'F') {
          const us = home ? g.hs : g.as, them = home ? g.as : g.hs;
          res = `<b class="${us > them ? 'num-good' : 'num-bad'}">${us > them ? 'W' : 'L'}</b> ${us}–${them}`;
        } else if (g.state === 'S') {
          const pr = project(C, g);
          if (pr) {
            const us = home ? pr.hs : pr.as, them = home ? pr.as : pr.hs, p = home ? pr.wpHome : 1 - pr.wpHome;
            res = `<span class="muted">proj</span> ${Math.round(us)}–${Math.round(them)}`;
            wp = `<span class="${p >= .5 ? 'num-good' : 'num-bad'}">${pct(p)}</span>`;
          }
        } else res = `<span class="muted">${g.state === 'P' ? 'Postponed' : 'Canceled'}</span>`;
        return `<tr class="click" data-href="${href('game', g.id)}"><td class="l muted">${dayShort(g.ld)}</td>
          <td class="l"><span class="who">${img(logo(opp))}<span class="nm">${where} ${ot && ot.ap ? `<span class="tag ap">${ot.ap}</span>` : ''}${esc(teamName(C, opp))}</span>${g.conf ? '<span class="tag">conf</span>' : ''}</span></td>
          <td>${res}</td><td>${wp}</td></tr>`;
      }).join('')}</tbody>`;
    $$('#tsched tr[data-href]').forEach(tr => tr.onclick = () => { location.hash = tr.dataset.href; });
  };
  const mount = () => mountEditor(C, $('#ted'), tid, drawSummary, { compact: false });
  $('#model-pick').onchange = e => { setProjModel(C, e.target.value); mount(); drawSummary(); };
  mount(); drawSummary();
};

/* Stanford gets its own tab: the team page, found by name in whichever league is showing */
PAGES.stanford = async (C, main) => {
  const t = C.T.find(x => /^Stanford\b/.test(x.name));
  if (!t) { main.innerHTML = `<div class="empty">Stanford has no ratings for ${label(R.s)}.</div>`; return; }
  R.id = t.id;
  return PAGES.team(C, main);
};

/* ------------------------------------------------------------------ page: players */
const SKILLS = [['o_efg', 'Shooting'], ['o_tov', 'Ball security'], ['o_orb', 'Off. rebounding'], ['o_ftr', 'Drawing fouls'],
  ['d_efg', 'Shot defense'], ['d_tov', 'Forcing turnovers'], ['d_reb', 'Def. rebounding'], ['d_ftr', 'Not fouling']];
const htStr = h => h ? `${Math.floor(h / 12)}'${Math.round(h % 12)}"` : '';
const archName = (C, p) => { const a = (C.meta.profile.archetypes || [])[p.arch]; return a ? a.name : ''; };
const VIEWS = {
  ratings: { label: 'Ratings', sort: 'r', cols: [['gp', 'GP'], ['min', 'Min'], ['mpg', 'MPG'], ['ppg', 'PPG'], ['o', 'ORAPM'], ['d', 'DRAPM'], ['r', 'RAPM'], ['wa', 'Wins added']] },
  skills: { label: 'Skills (how they help)', sort: 'o_efg', cols: [['min', 'Min'], ...SKILLS] },
  shooting: { label: 'Shot profile', sort: 'sm', cols: [['sfga', 'Shots'], ['sq', 'Shot quality'], ['sm', 'Shot-making'], ['rim', 'Inside 10 ft %'], ['mid', 'Midrange %'], ['thr', 'Threes %']] },
};
PAGES.players = async (C, main) => {
  const prof = C.meta.profile || {};
  const confs = [...new Set(C.T.map(conf).filter(Boolean))].sort();
  const st = R.state && R.state.page === 'players' ? R.state :
    (R.state = { page: 'players', view: 'ratings', k: 'r', dir: 'desc', q: '', conf: '', team: R.q.team || '', pos: '', arch: '', cls: '', min: 100, model: 'ridge', limit: 200 });
  const pos = [...new Set(C.P.map(p => p.pos).filter(Boolean))].sort();
  const views = Object.entries(VIEWS).filter(([k]) => k === 'ratings' || (k === 'skills' && prof.skills) || (k === 'shooting' && prof.shots));
  const draw0 = () => {
    const V = VIEWS[st.view];
    main.innerHTML = `<h1>Player ratings</h1>
    <p class="lede">${st.view === 'skills' ? 'The same on-court regression as RAPM, run on shooting, turnovers, rebounding and free throws. Each number is how much the team\'s rate improves with the player on the floor, in percentage points; positive is always good.'
      : st.view === 'shooting' ? `From shot locations. Shot quality is the expected effective FG% of the shots a player takes (league average ${prof.lg_xefg ?? '—'}); shot-making is how far the actual eFG% runs above or below that.`
      : 'RAPM: points per 100 possessions a player adds to the team\'s margin, adjusted for every teammate and opponent on the floor. Wins added turns that and playing time into wins above a replacement-level player.'}</p>
    <div class="bar">
      <input type="search" id="pq" placeholder="Find a player or team" value="${esc(st.q)}" aria-label="Find a player or team">
      ${views.length > 1 ? `<label>Show <select id="pview">${views.map(([k, v]) => `<option value="${k}" ${k === st.view ? 'selected' : ''}>${v.label}</option>`).join('')}</select></label>` : ''}
      <label>Conference <select id="pconf"><option value="">All</option>${confs.map(c => `<option ${c === st.conf ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select></label>
      <label>Team <select id="pteam"><option value="">All</option>${C.T.slice().sort((a, b) => a.short.localeCompare(b.short)).map(t => `<option value="${t.id}" ${String(t.id) === String(st.team) ? 'selected' : ''}>${esc(t.short)}</option>`).join('')}</select></label>
      <label>Position <select id="ppos"><option value="">All</option>${pos.map(p => `<option ${p === st.pos ? 'selected' : ''}>${esc(p)}</option>`).join('')}</select></label>
      ${prof.archetypes ? `<label>Role <select id="parch"><option value="">All</option>${prof.archetypes.map((a, i) => `<option value="${i}" ${String(i) === st.arch ? 'selected' : ''}>${esc(a.name)}</option>`).join('')}</select></label>` : ''}
      ${prof.bio ? `<label>Class <select id="pcls"><option value="">All</option>${['Fr', 'So', 'Jr', 'Sr'].map(c => `<option ${c === st.cls ? 'selected' : ''}>${c}</option>`).join('')}</select></label>` : ''}
      <label>Min. minutes <input type="number" id="pmin" value="${st.min}" min="0" step="50" style="width:80px"></label>
      ${st.view === 'ratings' ? `<label>Model <select id="pmodel">${C.meta.models.map(m => `<option value="${m.key}" ${m.key === st.model ? 'selected' : ''}>${esc(m.label)}</option>`).join('')}</select></label>` : ''}
      <span class="grow"></span><button class="btn" id="pcsv">Download CSV</button><span class="count" id="pcount"></span></div>
    <div class="tbl-wrap"><table id="pt"><thead><tr>
      <th data-k="rk" data-dir="asc">#</th><th class="l" data-k="name" data-dir="asc">Player</th><th class="l" data-k="tname" data-dir="asc">Team</th><th data-k="pos" data-dir="asc">Pos</th>
      ${V.cols.map(([k, n]) => `<th data-k="${k}">${n}</th>`).join('')}</tr></thead><tbody></tbody></table></div>
    <div style="text-align:center;margin-top:12px"><button class="btn" id="pmore" hidden>Show more</button></div>
    ${st.view === 'ratings' && prof.ppw ? `<p class="note">Wins added = (RAPM − replacement level of ${fr(prof.repl)}) × possessions played ÷ 100 ÷ ${prof.ppw} points per win. It uses the this-season-only ridge rating, so early in a season the totals are small.</p>` : ''}`;
    sortable($('#pt'), st, draw);
    const bind = (id, k, f = v => v) => { const el = $(id); if (el) el.oninput = e => { st[k] = f(e.target.value); st.limit = 200; draw(); }; };
    bind('#pq', 'q'); bind('#pconf', 'conf'); bind('#pteam', 'team'); bind('#ppos', 'pos'); bind('#parch', 'arch'); bind('#pcls', 'cls');
    bind('#pmin', 'min', v => +v || 0); bind('#pmodel', 'model');
    const pv = $('#pview'); if (pv) pv.onchange = e => { st.view = e.target.value; st.k = VIEWS[st.view].sort; st.dir = 'desc'; draw0(); };
    $('#pmore').onclick = () => { st.limit += 300; draw(); };
    $('#pcsv').onclick = () => {
      const head = ['rank', 'athlete_id', 'name', 'team', 'conference', 'position', 'class', 'height_in', 'role', 'games', 'minutes', 'mpg', 'ppg', 'rpg', 'apg', 'orapm', 'drapm', 'rapm', 'wins_added',
        ...SKILLS.map(s => s[0]), 'shots', 'shot_quality', 'shot_making', 'prospect_pct'];
      const q = s => `"${String(s ?? '').replace(/"/g, '""')}"`;
      const lines = [head.join(',')].concat(current.map(r => [r.rk, r.p.id, q(r.name), q(r.tname), q(r.p.team ? r.p.team.conf : ''), r.pos, r.p.cls || '', r.p.ht ?? '', q(archName(C, r.p)), r.gp, r.min, r.mpg, r.ppg, r.p.rpg, r.p.apg, r.o, r.d, r.r, r.p.wa ?? '',
        ...SKILLS.map(s => r.p[s[0]] ?? ''), r.p.sfga ?? '', r.p.sq ?? '', r.p.sm ?? '', r.p.pro ?? ''].join(',')));
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/csv' }));
      a.download = `floor-time-${R.l === 'w' ? 'womens' : 'mens'}-${R.s}-${st.model}.csv`;
      a.click();
    };
    draw();
  };
  let current = [];
  const draw = () => {
    const V = VIEWS[st.view];
    const m = st.model, q = st.q.toLowerCase();
    let rows = C.P.filter(p => p[`r_${m}`] != null).map(p => ({ ...p, p, tname: p.team ? p.team.short : '', o: p[`o_${m}`], d: p[`d_${m}`], r: p[`r_${m}`] }));
    rows.sort(cmp('r', 'desc')).forEach((r, i) => { r.rk = i + 1; });
    const minShots = st.view === 'shooting' ? 30 : 0;
    rows = rows.filter(r => (r.min || 0) >= st.min && (r.sfga || 0) >= minShots && (!st.team || String(r.team_id) === String(st.team)) &&
      (!st.conf || (r.team && r.team.conf === st.conf)) && (!st.pos || r.pos === st.pos) &&
      (st.arch === '' || String(r.arch) === st.arch) && (!st.cls || r.cls === st.cls) &&
      (!q || r.name.toLowerCase().includes(q) || r.tname.toLowerCase().includes(q)));
    rows.sort(cmp(st.k, st.dir));
    current = rows;
    $('#pcount').textContent = `${rows.length} players${minShots ? ' with 30+ shots' : ''}`;
    const cell = (r, k) => k === 'o' || k === 'd' ? `<td>${rv(r[k], 6)}</td>` : k === 'r' ? `<td><b>${rv(r.r)}</b></td>`
      : k === 'wa' ? `<td><b>${r.wa == null ? '—' : r.wa.toFixed(1)}</b></td>` : k === 'sm' ? `<td>${rv(r.sm, 12)}</td>`
      : k.includes('_') ? `<td>${rv(r[k], 4)}</td>` : `<td>${k === 'min' || k === 'gp' || k === 'sfga' || k === 'rim' || k === 'mid' || k === 'thr' ? f0(r[k]) : f1(r[k])}</td>`;
    $('#pt tbody').innerHTML = rows.slice(0, st.limit).map(r => `<tr class="click" data-pid="${r.id}">
      <td class="rank">${r.rk}</td>
      <td class="l"><span class="who">${r.hs ? img(headshot(R.l, r.id), '', 'hs') : '<img class="hs" alt="">'}<span><span class="nm">${esc(r.name)}</span>${r.low ? '<span class="tag" title="Under 200 minutes: heavily shrunk toward average">low min</span>' : ''}
        <div class="sub">${[r.cls, htStr(r.ht), archName(C, r)].filter(Boolean).map(esc).join(' · ')}</div></span></span></td>
      <td class="l"><span class="who">${r.team_id ? img(logo(r.team_id)) : ''}<span>${esc(r.tname)}</span></span></td>
      <td class="muted">${esc(r.pos)}</td>${V.cols.map(([k]) => cell(r, k)).join('')}</tr>`).join('');
    $('#pmore').hidden = rows.length <= st.limit;
    $$('#pt tr[data-pid]').forEach(tr => tr.onclick = () => openPlayer(C, +tr.dataset.pid));
  };
  draw0();
};

/* ------------------------------------------------------------------ page: prospects */
PAGES.prospects = async (C, main) => {
  const st = R.state && R.state.page === 'prospects' ? R.state : (R.state = { page: 'prospects', k: 'pro', dir: 'desc', q: '', cls: '', pos: '', conf: '' });
  const m = C.meta.proj_model;
  const all = C.P.filter(p => p.pro != null);
  if (!all.length) { main.innerHTML = '<div class="empty">No prospect scores for this season.</div>'; return; }
  const confs = [...new Set(C.T.map(conf).filter(Boolean))].sort();
  const pos = [...new Set(all.map(p => p.pos).filter(Boolean))].sort();
  main.innerHTML = `<h1>Pro prospect board</h1>
    <p class="lede">A rough ranking of who looks most like a future pro: on-court impact, box-score production, size for position, and youth. It is a hand-weighted index, not a model trained on draft results, so treat it as a starting list.</p>
    <div class="bar"><input type="search" id="xq" placeholder="Find a player or team" aria-label="Find a player or team">
      <label>Class <select id="xcls"><option value="">All</option>${['Fr', 'So', 'Jr', 'Sr'].map(c => `<option>${c}</option>`).join('')}</select></label>
      <label>Position <select id="xpos"><option value="">All</option>${pos.map(p => `<option>${esc(p)}</option>`).join('')}</select></label>
      <label>Conference <select id="xconf"><option value="">All</option>${confs.map(c => `<option>${esc(c)}</option>`).join('')}</select></label>
      <span class="grow"></span><span class="count" id="xcount"></span></div>
    <div class="tbl-wrap"><table id="xt"><thead><tr><th data-k="prk" data-dir="asc">#</th><th class="l" data-k="name" data-dir="asc">Player</th><th class="l" data-k="tname" data-dir="asc">Team</th>
      <th data-k="cls" data-dir="asc">Class</th><th data-k="ht">Height</th><th data-k="pos" data-dir="asc">Pos</th><th data-k="mpg">MPG</th><th data-k="ppg">PPG</th>
      <th data-k="r">RAPM</th><th data-k="boxr">Box-score est.</th><th data-k="wa">Wins added</th><th data-k="pro">Score</th></tr></thead><tbody></tbody></table></div>
    <p class="note">Score is a percentile among players with 100+ rated minutes. Weights: 45% impact (the projection rating, discounted for few minutes), 35% box-score estimate of impact, 20% height relative to position, plus a bonus for freshmen and sophomores and a small penalty for seniors. Ages aren't in the data, so class year stands in for age.</p>`;
  const draw = () => {
    const q = st.q.toLowerCase();
    const rows = all.map(p => ({ ...p, tname: p.team ? p.team.short : '', r: p[`r_${m}`] }))
      .filter(r => (!st.cls || r.cls === st.cls) && (!st.pos || r.pos === st.pos) && (!st.conf || (r.team && r.team.conf === st.conf)) &&
        (!q || r.name.toLowerCase().includes(q) || r.tname.toLowerCase().includes(q))).sort(cmp(st.k, st.dir));
    $('#xcount').textContent = `${rows.length} players`;
    $('#xt tbody').innerHTML = rows.slice(0, 300).map(r => `<tr class="click" data-pid="${r.id}"><td class="rank">${r.prk}</td>
      <td class="l"><span class="who">${r.hs ? img(headshot(R.l, r.id), '', 'hs') : '<img class="hs" alt="">'}<span><span class="nm">${esc(r.name)}</span><div class="sub">${esc(archName(C, r))}</div></span></span></td>
      <td class="l"><span class="who">${r.team_id ? img(logo(r.team_id)) : ''}<span>${esc(r.tname)}</span></span></td>
      <td>${esc(r.cls || '—')}</td><td>${htStr(r.ht) || '—'}</td><td class="muted">${esc(r.pos)}</td><td>${f1(r.mpg)}</td><td>${f1(r.ppg)}</td>
      <td>${rv(r.r)}</td><td>${rv(r.boxr)}</td><td>${r.wa == null ? '—' : r.wa.toFixed(1)}</td><td><b>${r.pro.toFixed(1)}</b></td></tr>`).join('');
    $$('#xt tr[data-pid]').forEach(tr => tr.onclick = () => openPlayer(C, +tr.dataset.pid));
  };
  sortable($('#xt'), st, draw);
  $('#xq').oninput = e => { st.q = e.target.value; draw(); };
  [['#xcls', 'cls'], ['#xpos', 'pos'], ['#xconf', 'conf']].forEach(([id, k]) => { $(id).onchange = e => { st[k] = e.target.value; draw(); }; });
  draw();
};

/* shot chart: 2.5 ft bins on a half court, hoop at (25, 0); dot size = attempts, color = makes vs expected */
function shotChart(bins) {
  const S = 6, NX = 20, CELL = 2.5, W = 50 * S, H = 35 * S, Y = y => (y + 5) * S;
  const max = Math.max(...bins.map(b => b[1]));
  const dots = bins.map(([c, a, m, x10]) => {
    const cx = ((c % NX) + .5) * CELL * S, cy = (Math.floor(c / NX) + .5) * CELL * S;
    const d = (m - x10 / 10) / a;
    const col = a < 3 ? '#9aa6b5' : d > .08 ? 'var(--good)' : d < -.08 ? 'var(--bad)' : '#9aa6b5';
    return `<circle cx="${cx}" cy="${cy}" r="${Math.max(2, 7 * Math.sqrt(a / max))}" fill="${col}" fill-opacity=".8"><title>${m} of ${a} made; ${(x10 / 10).toFixed(1)} expected</title></circle>`;
  }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;display:block" role="img" aria-label="Shot chart">
    <rect x=".5" y=".5" width="${W - 1}" height="${H - 1}" fill="#fbfcfd" stroke="#c7d0db"/>
    <rect x="${19 * S}" y="0" width="${12 * S}" height="${Y(13.75)}" fill="none" stroke="#c7d0db"/>
    <path d="M ${(25 - 21.65) * S} 0 L ${(25 - 21.65) * S} ${Y(4.7)} A ${22.15 * S} ${22.15 * S} 0 0 0 ${(25 + 21.65) * S} ${Y(4.7)} L ${(25 + 21.65) * S} 0" fill="none" stroke="#c7d0db"/>
    <circle cx="${25 * S}" cy="${Y(0)}" r="${.75 * S}" fill="none" stroke="#e5671b" stroke-width="1.5"/>
    <line x1="${22 * S}" x2="${28 * S}" y1="${Y(-1.2)}" y2="${Y(-1.2)}" stroke="#667385" stroke-width="1.5"/>${dots}</svg>`;
}

/* ------------------------------------------------------------------ player modal */
function bindPlayerLinks(C, el) {
  $$('[data-pid]', el).forEach(a => {
    if (a.tagName === 'TR') return;
    a.onclick = e => { e.preventDefault(); openPlayer(C, +a.dataset.pid); };
  });
}
async function openPlayer(C, id) {
  const p = C.byId.get(id);
  if (!p) return;
  const prof = C.meta.profile || {};
  const [trends, hist, shots] = await Promise.all([load(`${C.key}/trends`), load(`${R.l}/history`),
    prof.shots && p.team_id && p.sfga ? load(`${C.key}/shots/${p.team_id}`) : null]);
  const dlg = $('#modal');
  const models = C.meta.models;
  const tr = trends && trends.players[String(id)];
  const h = hist && hist[String(id)];
  const arch = (prof.archetypes || [])[p.arch];
  const skills = p.o_efg == null ? '' : `<h3>How the impact happens</h3>
    <table><thead><tr><th class="l">On offense</th><th></th><th class="l">On defense</th><th></th></tr></thead><tbody>
    ${[0, 1, 2, 3].map(i => `<tr><td class="l muted">${SKILLS[i][1]}</td><td>${rv(p[SKILLS[i][0]], 4)}</td><td class="l muted">${SKILLS[i + 4][1]}</td><td>${rv(p[SKILLS[i + 4][0]], 4)}</td></tr>`).join('')}
    </tbody></table><p class="note">Change in the team's rate with this player on the floor, in percentage points, adjusted for teammates and opponents. Positive is good in every row.</p>`;
  const bins = shots && shots[String(id)];
  const shotSec = p.sfga ? `<h3>Shots</h3>
    <div class="kv"><div><b>${f0(p.sfga)}</b><span>Shots charted</span></div><div><b>${f1(p.sq)}</b><span>Shot quality (expected eFG%)</span></div>
      <div><b class="${cls(p.sm)}">${fr(p.sm)}</b><span>Shot-making vs expected</span></div><div><b>${f0(p.rim)} / ${f0(p.mid)} / ${f0(p.thr)}</b><span>% inside 10 ft / mid / three</span></div></div>
    ${bins ? `${shotChart(bins)}<p class="note">Bigger dots are more attempts. Green spots are makes above what the league converts from there; red is below. League-average shot quality is ${prof.lg_xefg}.</p>` : ''}` : '';
  const brk = p.raw_net == null ? '' : `<h3>Where the rating comes from</h3><table><thead><tr><th class="l"></th><th>Off</th><th>Def</th><th>Total</th></tr></thead><tbody>
    ${[['Raw on-court plus-minus', 'raw'], ['Teammate adjustment', 'tm'], ['Opponent adjustment', 'opp']].map(([n, k]) =>
      `<tr><td class="l muted">${n}</td><td>${rv(p[k + '_off'], 8)}</td><td>${rv(p[k + '_def'], 8)}</td><td>${rv(p[k + '_net'], 8)}</td></tr>`).join('')}
    <tr><td class="l"><b>RAPM (ridge)</b></td><td>${rv(p.o_ridge, 8)}</td><td>${rv(p.d_ridge, 8)}</td><td>${rv(p.r_ridge, 8)}</td></tr></tbody></table>
    <p class="note">Raw plus the adjustments roughly equals RAPM; the regression's shrinkage toward average makes up the rest.</p>`;
  const trend = tr && trends.labels.length > 1 ? `<h3>First half vs second half of the season</h3><table><thead><tr><th class="l">Games</th><th>Min</th><th>Off</th><th>Def</th><th>RAPM</th></tr></thead><tbody>
    ${tr.map((r, i) => `<tr class="${r[3] < 30 ? 'dim' : ''}"><td class="l">${dayShort(trends.labels[i][0])} – ${dayShort(trends.labels[i][1])}</td><td>${f0(r[3])}</td><td>${rv(r[0], 8)}</td><td>${rv(r[1], 8)}</td><td>${rv(r[2], 8)}</td></tr>`).join('')}
    </tbody></table><p class="note">Each half is refit on its own, so these shrink more and move more than the full-season number.</p>` : '';
  const history = h && h.length ? `<h3>By season</h3><table><thead><tr><th class="l">Season</th><th class="l">Team</th><th>GP</th><th>Min</th><th>Off</th><th>Def</th><th>RAPM</th><th>Rank</th></tr></thead><tbody>
    ${h.slice().reverse().map(r => `<tr><td class="l">${INDEX.seasons[R.l].includes(r[0]) ? `<a href="#/${R.l}/${r[0]}/players">${label(r[0])}</a>` : label(r[0])}</td><td class="l">${esc(r[1])}</td><td>${r[2]}</td><td>${f0(r[3])}</td><td>${rv(r[4], 8)}</td><td>${rv(r[5], 8)}</td><td><b>${rv(r[6], 8)}</b></td><td class="muted">${r[7]}</td></tr>`).join('')}
    </tbody></table>` : '';
  dlg.innerHTML = `<div class="md"><button class="x" aria-label="Close">×</button>
    <div class="md-h">${p.hs ? img(headshot(R.l, id), p.name) : ''}<div><div class="nm">${esc(p.name)}</div>
      <div class="muted">${[p.team ? `<a href="${href('team', p.team_id)}">${esc(p.team.short)}</a>` : '', p.jersey ? `#${esc(p.jersey)}` : '', esc(p.pos), esc(p.cls), htStr(p.ht)].filter(Boolean).join(' · ')}</div>
      ${arch ? `<div class="small"><b>${esc(arch.name)}</b> <span class="muted">${esc(arch.blurb)}</span></div>` : ''}</div></div>
    <div class="kv"><div><b>${f1(p.mpg)}</b><span>Minutes</span></div><div><b>${f1(p.ppg)}</b><span>Points</span></div><div><b>${f1(p.rpg)}</b><span>Rebounds</span></div><div><b>${f1(p.apg)}</b><span>Assists</span></div>
      ${p.wa != null ? `<div><b>${p.wa.toFixed(1)}</b><span>Wins added</span></div>` : ''}${p.pro != null ? `<div><b>${p.pro.toFixed(0)}</b><span>Prospect score</span></div>` : ''}</div>
    <h3>Ratings, points per 100 possessions</h3>
    <table><thead><tr><th class="l">Model</th><th>Offense</th><th>Defense</th><th>Total</th></tr></thead><tbody>
      ${models.map(m => `<tr><td class="l">${esc(m.label)}</td><td>${rv(p['o_' + m.key], 8)}</td><td>${rv(p['d_' + m.key], 8)}</td><td><b>${rv(p['r_' + m.key], 8)}</b></td></tr>`).join('')}
    </tbody></table>
    <p class="note">${p.gp} games, ${f0(p.min)} rated minutes. D1 rank ${p.rank} of ${C.P.length} (ridge).${p.low ? ' Under 200 minutes, so the regression keeps this rating close to average.' : ''}</p>
    ${skills}${shotSec}${trend}${brk}${history}</div>`;
  $('.x', dlg).onclick = () => dlg.close();
  dlg.onclick = e => { if (e.target === dlg) dlg.close(); };
  bindPlayerLinks(C, dlg);
  if (!dlg.open) dlg.showModal();
}

/* ------------------------------------------------------------------ page: lineups */
PAGES.lineups = async (C, main) => {
  main.innerHTML = '<div class="loading">Loading lineup combinations…</div>';
  const L = await load(`${C.key}/lineups`);
  const st = R.state && R.state.page === 'lineups' ? R.state :
    (R.state = { page: 'lineups', team: R.q.team || '', size: '5', q: '', poss: 100, k: '6', dir: 'desc' });
  const teams = C.T.filter(t => L.combos[t.id]).sort((a, b) => a.short.localeCompare(b.short));
  if (!st.team && teams.length) st.team = String((teams.find(t => /Stanford/.test(t.name)) || teams[0]).id);
  main.innerHTML = `<h1>Lineup explorer</h1>
    <p class="lede">Every group of two to five teammates that shared the floor, with points scored and allowed per 100 possessions while they were on together. These are raw on-court numbers, not adjusted for opponents.</p>
    <div class="bar"><label>Team <select id="lteam"><option value="">All teams</option>${teams.map(t => `<option value="${t.id}" ${String(t.id) === String(st.team) ? 'selected' : ''}>${esc(t.short)}</option>`).join('')}</select></label>
      <label>Size <select id="lsize">${['', '2', '3', '4', '5'].map(s => `<option value="${s}" ${s === st.size ? 'selected' : ''}>${s ? s + ' players' : 'Any'}</option>`).join('')}</select></label>
      <input type="search" id="lq" placeholder="Includes player" value="${esc(st.q)}" aria-label="Includes player">
      <label>Min. possessions <input type="number" id="lposs" value="${st.poss}" min="0" step="25" style="width:80px"></label>
      <span class="grow"></span><span class="count" id="lcount"></span></div>
    <div class="tbl-wrap"><table id="lt"><thead><tr><th class="l" data-k="1" data-dir="asc">Players</th><th data-k="0">Size</th><th data-k="2">Poss</th><th data-k="3">Min</th>
      <th data-k="4">Scored /100</th><th data-k="5">Allowed /100</th><th data-k="6">Net</th></tr></thead><tbody></tbody></table></div>`;
  const draw = () => {
    const q = st.q.toLowerCase();
    const ids = st.team ? [st.team] : Object.keys(L.combos);
    let rows = [];
    ids.forEach(t => (L.combos[t] || []).forEach(c => {
      if (st.size && c[0] !== +st.size) return;
      if (c[2] < st.poss) return;
      if (q && !c[1].toLowerCase().includes(q)) return;
      rows.push([...c, t]);
    }));
    rows.sort(cmp(r => r[+st.k], st.dir));
    $('#lcount').textContent = `${rows.length} groups${rows.length > 400 ? ', showing 400' : ''}`;
    $('#lt tbody').innerHTML = rows.slice(0, 400).map(c => `<tr><td class="l" style="white-space:normal">${esc(c[1])}${st.team ? '' : `<div class="small muted">${esc(teamName(C, +c[7]))}</div>`}</td>
      <td class="muted">${c[0]}</td><td>${c[2]}</td><td>${c[3]}</td><td>${c[4].toFixed(1)}</td><td>${c[5].toFixed(1)}</td><td><b>${rv(c[6], 25)}</b></td></tr>`).join('');
  };
  sortable($('#lt'), st, draw);
  $('#lteam').onchange = e => { st.team = e.target.value; draw(); };
  $('#lsize').onchange = e => { st.size = e.target.value; draw(); };
  $('#lq').oninput = e => { st.q = e.target.value; draw(); };
  $('#lposs').oninput = e => { st.poss = +e.target.value || 0; draw(); };
  draw();
};

/* ------------------------------------------------------------------ page: transfers */
PAGES.transfers = async (C, main) => {
  const d = await load(`${C.key}/transfers`);
  if (!d) { main.innerHTML = '<div class="empty">No transfer list for this season.</div>'; return; }
  const st = { k: 'rapm', dir: 'desc', q: '' };
  main.innerHTML = `<h1>Transfer portal, ${label(R.s)}</h1>
    <p class="lede">Players who left a D1 program after this season (source: the WBB Blog transfer tracker), with their ${label(R.s)} rating.</p>
    <div class="bar"><input type="search" id="xq" placeholder="Find a player or school" aria-label="Find a player or school"><span class="grow"></span><span class="count" id="xcount"></span></div>
    <div class="tbl-wrap"><table id="xt"><thead><tr><th class="l" data-k="player" data-dir="asc">Player</th><th class="l" data-k="old_team" data-dir="asc">From</th>
      <th class="l" data-k="new_team" data-dir="asc">To</th><th data-k="rapm">RAPM</th></tr></thead><tbody></tbody></table></div>`;
  const draw = () => {
    const q = st.q.toLowerCase();
    const rows = d.transfers.filter(x => !q || [x.player, x.old_team, x.new_team].join(' ').toLowerCase().includes(q)).sort(cmp(st.k, st.dir));
    $('#xcount').textContent = `${rows.length} players`;
    $('#xt tbody').innerHTML = rows.map(x => `<tr class="${x.athlete_id ? 'click' : ''}" ${x.athlete_id ? `data-pid="${x.athlete_id}"` : ''}>
      <td class="l"><b>${esc(x.player)}</b></td><td class="l">${esc(x.old_team)}</td><td class="l">${esc(x.new_team || '—')}</td><td>${rv(x.rapm)}</td></tr>`).join('');
    $$('#xt tr[data-pid]').forEach(tr => tr.onclick = () => openPlayer(C, +tr.dataset.pid));
  };
  sortable($('#xt'), st, draw);
  $('#xq').oninput = e => { st.q = e.target.value; draw(); };
  draw();
};

/* ------------------------------------------------------------------ page: home court */
PAGES.homecourt = async (C, main) => {
  const H = await load(`${R.l}/hca`);
  if (!H) { main.innerHTML = '<div class="empty">Home-court estimates haven\'t been built for this league yet.</div>'; return; }
  const confs = [...new Set(C.T.map(conf).filter(Boolean))].sort();
  const st = R.state && R.state.page === 'homecourt' ? R.state : (R.state = { page: 'homecourt', k: 'hca', dir: 'desc', conf: '', q: '' });
  const rows0 = H.teams.map(x => ({ ...x, t: C.tById.get(x.id) })).filter(x => x.t)
    .map(x => ({ ...x, name: x.t.short, conf: x.t.conf, diff: x.hm != null && x.am != null ? x.hm - x.am : null }));
  rows0.slice().sort(cmp('hca', 'desc')).forEach((r, i) => { r.rk = i + 1; });
  const lo = Math.min(...rows0.map(r => r.hca - r.se)) - 0.3, hi = Math.max(...rows0.map(r => r.hca + r.se)) + 0.3;
  const W = 170, X = v => 6 + (v - lo) / (hi - lo) * (W - 12);
  const spread = Math.sqrt(rows0.reduce((a, r) => a + (r.hca - H.common) ** 2, 0) / rows0.length);
  const seasons = `${label(H.seasons[0])} through ${label(H.seasons[H.seasons.length - 1])}`;
  const keep = Math.round(100 * 50 / (50 + H.alpha));
  main.innerHTML = `<h1>Home-court advantage</h1>
    <p class="lede">How many points playing at home is worth to each ${LEAGUE_NAME[R.l].toLowerCase()} team, estimated from every final score from ${seasons}.</p>
    <div class="stats">
      <div><b>${H.common.toFixed(1)}</b><span>League-average home edge, points</span></div>
      <div><b>±${spread.toFixed(1)}</b><span>Typical team difference from that</span></div>
      <div><b>${H.games.toLocaleString()}</b><span>Games used</span></div>
      <div><b>${keep}%</b><span>Of a team's raw signal kept, with 50 home games</span></div>
    </div>
    <div class="bar"><input type="search" id="hq" placeholder="Find a team" value="${esc(st.q)}" aria-label="Find a team">
      <label>Conference <select id="hconf"><option value="">All</option>${confs.map(c => `<option ${c === st.conf ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select></label>
      <span class="grow"></span><span class="count" id="hcount"></span></div>
    <div class="tbl-wrap"><table id="ht"><thead><tr>
      <th data-k="rk" data-dir="asc">#</th><th class="l" data-k="name" data-dir="asc">Team</th><th class="l" data-k="conf" data-dir="asc">Conf</th>
      <th data-k="hca">Home edge</th><th class="l">Estimate ± 1 standard error</th><th data-k="raw">Unshrunk</th><th data-k="n">Home games</th>
      <th data-k="hm">Home margin</th><th data-k="am">Road margin</th><th data-k="hw">This season</th></tr></thead><tbody></tbody></table></div>
    <div class="prose">
    <h2>How it's estimated</h2>
    <p>One regression over ${seasons}: each game's home margin equals the home team's strength minus the away team's strength, plus a home edge on non-neutral courts. Every team gets a separate strength in each season, so a team that's simply good everywhere doesn't look like it has a big home edge. Each team then gets one home-edge adjustment shared across those seasons.</p>
    <p>Those adjustments are pulled toward the league average, by an amount chosen by cross-validation (worth ${H.alpha} games of average home court). The reason: a game's margin varies by about ±${H.sigma.toFixed(0)} points around expectation, so even 50 home games pin a team's home edge down only to within about ±${(H.sigma / Math.sqrt(50)).toFixed(1)} points. That's more than the real differences between teams. The <b>Unshrunk</b> column shows what the raw numbers say on their own; the wide range there is mostly noise. Home and road margins are actual points per game over the same seasons, against all opponents.</p>
    <p class="note">Projections elsewhere on the site still use the league-average home edge from the player model. Margins are capped at ±40 points so a few lopsided non-conference games don't dominate.</p></div>`;
  const draw = () => {
    const q = st.q.toLowerCase();
    const rows = rows0.filter(r => (!st.conf || r.conf === st.conf) && (!q || r.t.name.toLowerCase().includes(q))).sort(cmp(st.k, st.dir));
    $('#hcount').textContent = `${rows.length} teams`;
    $('#ht tbody').innerHTML = rows.map(r => `<tr class="click" data-href="${href('team', r.id)}">
      <td class="rank">${r.rk}</td>
      <td class="l"><span class="who">${img(logo(r.id))}<span class="nm">${esc(r.name)}</span></span></td>
      <td class="l muted">${esc(r.conf)}</td>
      <td><b>${r.hca.toFixed(1)}</b></td>
      <td class="l"><svg width="${W}" height="16" role="img" aria-label="${r.hca.toFixed(1)} plus or minus ${r.se.toFixed(1)} points">
        <line x1="${X(H.common)}" x2="${X(H.common)}" y1="0" y2="16" stroke="#c7d0db" stroke-dasharray="2 2"/>
        <line x1="${X(r.hca - r.se)}" x2="${X(r.hca + r.se)}" y1="8" y2="8" stroke="#9aa6b5" stroke-width="2"/>
        <circle cx="${X(r.hca)}" cy="8" r="4" fill="${r.hca >= H.common ? 'var(--good)' : 'var(--bad)'}"/></svg></td>
      <td class="muted">${r.raw.toFixed(1)}</td><td>${r.n}</td>
      <td class="${cls(r.hm)}">${fr(r.hm)}</td><td class="${cls(r.am)}">${fr(r.am)}</td>
      <td class="small" style="white-space:normal">${r.hw}–${r.hl} home<br>${r.aw}–${r.al} road</td></tr>`).join('');
    $$('#ht tr[data-href]').forEach(tr => tr.onclick = () => { location.hash = tr.dataset.href; });
  };
  sortable($('#ht'), st, draw);
  $('#hq').oninput = e => { st.q = e.target.value; draw(); };
  $('#hconf').onchange = e => { st.conf = e.target.value; draw(); };
  draw();
};

/* ------------------------------------------------------------------ page: about */
PAGES.about = async (C, main) => {
  const v = C.meta.validation, bt = C.meta.backtest, prof = C.meta.profile || {};
  const mk = await load(`${R.l}/market`);
  const mLabel = m => new Date(m + '-15T12:00:00').toLocaleDateString('en-US', { month: 'short', year: 'numeric' });
  const market = mk && mk.rows.length ? `<h2>How it compares with the betting line, ${LEAGUE_NAME[R.l].toLowerCase()}</h2>
    <p>Each week's games were projected with ratings refit on earlier games only, using the players who actually played, and scored against the line and the final margin.</p>
    <div class="tbl-wrap" style="max-width:760px"><table><thead><tr><th class="l">Month</th><th>Games with a line</th><th>Model avg miss</th><th>Line avg miss</th><th>Model picked winner</th><th>Line picked winner</th></tr></thead><tbody>
    ${mk.rows.map(r => `<tr><td class="l">${mLabel(r.month)}</td><td>${r.games.toLocaleString()}</td><td>${r.model.toFixed(2)}</td><td><b>${r.line.toFixed(2)}</b></td><td>${pct(r.model_win)}</td><td>${pct(r.line_win)}</td></tr>`).join('')}
    </tbody></table></div>
    <p class="note">2025–26 uses DraftKings closing lines; this season uses the line ESPN lists, through ${mk.through}. The line is more accurate every month. The model starts a season about two points behind and closes most of the gap by February. In testing, betting the model's side against the spread won about half the time under every rule tried, so read the projections as forecasts, not picks.</p>` : '';
  const wantBox = C.meta.box_prior ? 'new' : undefined;
  const chosen = !bt ? null : C.meta.proj_model !== 'prior' ? 'ridge' :
    (Object.keys(bt.variants).find(k => bt.variants[k].decay === C.meta.prior_weight && (bt.variants[k].box || undefined) === wantBox)
     || Object.keys(bt.variants).find(k => bt.variants[k].decay === C.meta.prior_weight) || bt.best);
  const btRows = bt ? Object.entries(bt.variants).sort((a, b) => (a[1].decay ?? 0) - (b[1].decay ?? 0) || (a[1].box ? 1 : 0) - (b[1].box ? 1 : 0)).map(([k, x]) => `<tr${k === chosen ? ' style="background:var(--ball-soft)"' : ''}>
    <td class="l">${k === 'ridge' ? 'This season only (weight 0)' : `Last season × ${x.decay ?? k.split('_')[1]}${x.box ? ' + box-score prior for newcomers' : ''}`}${k === chosen ? ' <span class="tag edit">used</span>' : ''}</td>
    <td>${x.n_games}</td><td>${x.mae.toFixed(2)}</td><td>${x.rmse.toFixed(2)}</td><td>${pct(x.winner_acc)}</td><td>${x.slope.toFixed(2)}</td></tr>`).join('') : '';
  main.innerHTML = `<div class="prose">
    <h1>How it works</h1>
    <p class="lede">Floor Time rates every D1 player by how the scoreboard moves while they're on the court, then turns those ratings into game projections.</p>
    <h2>Player ratings (RAPM)</h2>
    <p>Every game is cut into stints: stretches where the same ten players are on the floor. Each stint is a row in a regression whose inputs are the ten players and whose output is the scoring margin per 100 possessions. Because all ten players are in every row, a player gets no credit for great teammates and no penalty for tough opponents. That's adjusted plus-minus.</p>
    <p>A ridge penalty (the “regularized” in RAPM) pulls everyone toward average, and pulls hardest on players with few minutes, so a hot 40-minute sample can't top the list. The penalty strength is picked by cross-validation, holding out whole games. A second fit splits each rating into offense (points added) and defense (points prevented).</p>
    <p>Each season is fit separately: a player's 2025–26 rating comes only from 2025–26 games. The one exception is the prior option below, which uses the previous season's rating as a starting point. The ratings menu offers four fits of the same data: <b>ridge</b> (this season only), <b>ridge with a prior</b> (shrinks toward the player's previous rating instead of toward zero, which matters early in a season; players with no rating last season start from a box-score estimate instead), <b>lasso</b> (keeps only the impacts the data clearly supports), and <b>elastic net</b> (a blend).</p>
    <h2>Wins added, skills, shots and roles</h2>
    <p><b>Wins added</b> turns a rating into season value: (RAPM − replacement level) × possessions played ÷ 100 gives points, and ${prof.ppw || 'about 32'} points of margin buy one win. Replacement level (${prof.repl != null ? fr(prof.repl) : 'about −1'} this season) is the minutes-weighted rating of players outside their team's top seven in minutes.</p>
    <p><b>Skill ratings</b> rerun the RAPM regression with four different outcomes in place of points: effective field-goal percentage, turnover rate, offensive-rebound rate and free-throw rate. Each player gets an offensive and a defensive number for each, in percentage points, signed so positive is good.</p>
    <p><b>Shot quality and shot-making</b> come from ESPN's shot locations. Every shot gets a make probability from the league's own results for that kind of shot (at the rim, two-point jumper, three) at that distance. Shot quality is the expected effective FG% of a player's shots; shot-making is the actual minus the expected.</p>
    <p><b>Roles</b> describe offensive style and size. Players are clustered on shot volume, three-point and free-throw rates, assists, turnovers, offensive rebounds, how much they shoot inside 10 feet and from midrange, height, and listed position at half weight, using 2025–26 players with 150+ minutes. Position only nudges: a guard can land in any role. Ten groups were kept and named by hand; each player gets the nearest one${prof.archetypes ? ': ' + prof.archetypes.map(a => esc(a.name).toLowerCase()).join(', ') : ''}. Styles blend into each other, so players near a boundary could reasonably carry either label.</p>
    <p><b>Scouting reports</b> on team pages are written from the team's four factors and their D1 ranks, its shot mix, and its players' ratings. <b>Prospect scores</b> are a hand-weighted index, explained on the Prospects page.</p>
    <h2>Game projections</h2>
    <ol>
      <li>Each player is expected to play their season average minutes. The active players' minutes are scaled so the five spots add up to 200, with nobody over 40.</li>
      <li>Team offense is the sum of each player's offensive rating times minutes ÷ 40; defense likewise.</li>
      <li>Points per 100 possessions = league average ± half the home-court edge + own offense − opponent's defense. Neutral-site games get no home edge.</li>
      <li>Possessions = home pace × away pace ÷ league pace. Score = points per 100 × possessions ÷ 100.</li>
      <li>Win probability treats the final margin as a bell curve around the projection, with a spread of ±${C.meta.sd.toFixed(1)} points taken from the backtest below.</li>
    </ol>
    <p>Marking a player OUT gives their minutes to teammates in proportion to their averages. Typing minutes fixes that player's number and rebalances the rest. Everyone starts IN; a “missed last N” tag flags players who haven't played in a while. Edits stay in your browser.</p>
    <h2>Does it work? ${LEAGUE_NAME[R.l]} ${label(R.s)}</h2>
    ${bt ? `<p>Out-of-sample test: ratings refit on the ${bt.train_games} games before ${dayLong(bt.cutoff)}, then used to project every later D1-vs-D1 game with the players who actually dressed. Each row is a different weight on last season's rating as the starting point; the penalty is re-chosen by cross-validation for each. The row marked “used” is the site's setting.</p>
    <div class="tbl-wrap" style="max-width:760px"><table><thead><tr><th class="l">Ratings</th><th>Games</th><th>Avg miss (pts)</th><th>RMSE</th><th>Picked winner</th><th>Calibration slope</th></tr></thead><tbody>${btRows}</tbody></table></div>
    <p class="note">Avg miss is the mean absolute error of the projected margin. A calibration slope near 1 means projected spreads are the right size: 1.2 would mean real margins run 20% wider than projected.</p>` : '<p>No backtest for this season.</p>'}
    ${market}
    <h2>Pipeline checks, ${label(R.s)}</h2>
    <div class="stats" style="max-width:900px">
      <div><b>${v.corr_margin}</b><span>Team rating vs actual margin (correlation)</span></div>
      <div><b>${v.mae_min}</b><span>Minutes error per player, reconstructed vs box score</span></div>
      <div><b>${v.excluded} / ${v.games}</b><span>Games dropped for bad substitution data</span></div>
      <div><b>${v.stints.toLocaleString()}</b><span>Stints in the model</span></div>
    </div>
    <p class="note">Lineups are rebuilt from ESPN substitution events and checked against official minutes; games that don't reconcile within 1.5 minutes per player are left out. Ridge penalty: ${v.lam_margin} (margin) and ${v.lam_od} (offense/defense).</p>
    <h2>Limits</h2>
    <ul><li>Players who almost always share the floor are hard to tell apart; read their split with care.</li>
      <li>Possessions are estimated from box-score counts, not tracked.</li>
      <li>Projections know nothing about injuries until you mark them, and nothing about travel, rest, or matchups.</li>
      <li>ESPN's play-by-play only records substitutions from February 12, 2025 on, in both leagues. Men's 2024–25 is rated from that date to the end of the season; earlier seasons can't be rated from this source. Women's ratings start with 2025–26.</li></ul>
    <h2>Data and code</h2>
    <p>ESPN play-by-play, box scores, and schedules from the sportsdataverse releases behind <a href="https://wehoop.sportsdataverse.org/">wehoop</a> and <a href="https://hoopr.sportsdataverse.org/">hoopR</a>. Modeling in Python with scikit-learn. Source: <a href="https://github.com/lukemcfaul/cbb-rapm">github.com/lukemcfaul/cbb-rapm</a>.</p>
  </div>`;
};

window.addEventListener('hashchange', route);
route();
})();
