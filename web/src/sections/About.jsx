/* About / methods page — the full methodology reference for everything the site
 * computes. Live numbers come from C.meta (validation, backtest, profile, sd,
 * prior weight, consts) plus the "<league>/market" and "<league>/hca" data
 * files; everything else is described from the pipeline code and METHODOLOGY.md.
 * Anchor links scroll in place (preventDefault keeps the hash router out of it). */
import { useEffect, useState } from 'react';
import { load } from '../data/loader.js';
import { fr, f1, pct, label, dayLong, LEAGUE_NAME } from '../lib/format.js';
import { Loading } from '../components/ui.jsx';
import './teams/teams.css';
import './about.css';

const mLabel = m => new Date(m + '-15T12:00:00').toLocaleDateString('en-US', { month: 'short', year: 'numeric' });

/* the selection formula, verbatim from hoops.bracket (bracket.js meta.method) */
const BRACKET_METHOD = "Auto-bid: each conference's most likely regular-season champ (max pTitle "
  + 'from the season sim; conference tournaments not modeled). S-curve score = mean of '
  + 'z(net rating: roster O+D per 100 poss) and z(WAB: actual wins minus expected wins '
  + 'of a top-25 baseline team, mean net of teams 21-30, against the identical schedule '
  + 'and venues); top 68 with auto-bids locked in. Seeds 1-16 snaked across 4 regions '
  + 'in true-seed order; First Four = 4 lowest-rank at-larges + 4 lowest-rank auto-bids, '
  + "paired adjacently on the better team's seed line; no geography/conference-separation "
  + 'rules. All tournament games neutral (no HCA): P(win) = normalCDF(margin/sd).';

const TOC = [
  ['data', '1. The data'],
  ['rapm', '2. Player impact: RAPM'],
  ['prior', '3. The early-season prior'],
  ['rates', '4. Skill rates, shot quality'],
  ['wins', '5. Wins added & prospects'],
  ['roles', '6. Roles'],
  ['projection', '7. Team ratings & projections'],
  ['homecourt', '8. Home-court advantage'],
  ['sims', '9. Season simulations'],
  ['bracket', '10. Bracketology'],
  ['market', '11. Versus the betting market'],
  ['brief', '12. The daily brief'],
  ['composites', '13. Site-defined composites'],
  ['validation', '14. Validation & backtests'],
  ['limits', '15. Limitations'],
];

const jump = id => e => {
  e.preventDefault();
  const el = document.getElementById(id);
  if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
};

const H = ({ id, children }) => <h2 id={id} className="ab-anchor">{children}</h2>;
const F = ({ children }) => <div className="ab-formula">{children}</div>;

export default function About({ C, route }) {
  const [ext, setExt] = useState({ loading: true });
  useEffect(() => {
    let live = true;
    setExt({ loading: true });
    Promise.all([load(`${route.l}/market`), load(`${route.l}/hca`)])
      .then(([mkt, hca]) => { if (live) setExt({ loading: false, mkt, hca }); });
    return () => { live = false; };
  }, [route.l]);
  if (ext.loading) return <Loading />;

  const v = C.meta.validation, bt = C.meta.backtest, prof = C.meta.profile || {};
  const mk = ext.mkt, hca = ext.hca;
  const consts = (C.meta.consts || {})[C.meta.proj_model] || (C.meta.consts || {}).ridge || {};
  const rates = prof.rates;

  /* backtest variant actually used by the site (same logic the legacy page had) */
  const wantBox = C.meta.box_prior ? 'new' : undefined;
  const chosen = !bt ? null : C.meta.proj_model !== 'prior' ? 'ridge' :
    (Object.keys(bt.variants).find(k => bt.variants[k].decay === C.meta.prior_weight && (bt.variants[k].box || undefined) === wantBox)
     || Object.keys(bt.variants).find(k => bt.variants[k].decay === C.meta.prior_weight) || bt.best);
  const btRows = bt ? Object.entries(bt.variants).sort((a, b) =>
    (a[1].decay ?? 0) - (b[1].decay ?? 0) || (a[1].box ? 1 : 0) - (b[1].box ? 1 : 0)) : [];

  return (
    <div className="prose">
      <h1>How it works</h1>
      <p className="lede">Floor Time rates every D1 player by how the scoreboard moves while they're on the court, then builds everything else — team ratings, game projections, season simulations, a projected bracket — from those ratings. This page is the full reference: what each number on the site is, exactly how it's computed, and where it falls short.</p>
      <p>Each section opens in plain language and then gives the precise formula. Numbers shown in this text are live — they come from the current {LEAGUE_NAME[route.l].toLowerCase()} {label(route.s)} build, not from a stale write-up. The deeper derivations live in <a href="https://github.com/lukemcfaul/cbb-rapm/blob/main/METHODOLOGY.md">METHODOLOGY.md</a> in the repo.</p>

      <nav className="card ab-toc" aria-label="Sections">
        <div className="ab-toc-t">On this page</div>
        <ol>
          {TOC.map(([id, t]) => (
            <li key={id}><a href={'#' + id} onClick={jump(id)}>{t.replace(/^\d+\. /, '')}</a></li>
          ))}
        </ol>
      </nav>

      <H id="data">1. The data</H>
      <p>Everything starts from ESPN's college basketball feeds, as published in the nightly parquet releases of the sportsdataverse (the data behind the R packages <a href="https://wehoop.sportsdataverse.org/">wehoop</a> and <a href="https://hoopr.sportsdataverse.org/">hoopR</a>; fetched directly in Python, no R involved): play-by-play with substitution events, player and team box scores, and the full schedule with neutral-site and conference flags. Modeling is Python with scikit-learn; the site is static files.</p>
      <p>The play-by-play has no "current lineup" field, so lineups are rebuilt per game: the box-score starters seed the floor, "subbing in / subbing out" text moves players on and off, any player who records a stat is forced onto the floor (you can't rebound from the bench), and overfull lineups drop the player whose last event is oldest. Reconstructed minutes are then checked against official box-score minutes — games that don't reconcile within 1.5 minutes per player are excluded (see <a href="#validation" onClick={jump('validation')}>section 14</a>).</p>
      <p><b>The big coverage caveat:</b> ESPN only records substitutions from <b>February 12, 2025</b> onward, in both leagues. Men's 2024–25 is rated from that date to the end of that season; earlier seasons cannot be rated from this source at all; women's ratings start with 2025–26. Season numbers follow the wehoop/hoopR convention: "{label(route.s)}" is season {route.s}.</p>
      {C.meta.coverage ? (
        <p className="note">This season's model covers {C.meta.coverage.games} of {C.meta.coverage.of} games, from {dayLong(C.meta.coverage.start)} to {dayLong(C.meta.coverage.end)}.</p>
      ) : null}

      <H id="rapm">2. Player impact: RAPM</H>
      <p>Every game is cut into <b>stints</b>: stretches where the same ten players are on the floor. Each stint is one row of a regression whose inputs are the ten players and whose output is the scoring margin per 100 possessions. Because all ten players are in every row, a player gets no credit for great teammates and no penalty for tough opponents — that's adjusted plus-minus. Possessions aren't tracked in the feed, so they're estimated with the standard box-score proxy.</p>
      <F>{'row:   +1 for each home player, −1 for each away player\ny    = 100 × (home pts − away pts) / possessions      (row weighted by possessions)\nposs = FGA − OREB + TO + 0.44 × FTA'}</F>
      <p>A ridge penalty (the "regularized" in RAPM) adds λ·Σβ² to the least-squares objective, pulling everyone toward zero — hardest on players with little evidence, so a hot 40-minute sample can't top the list, and collinear teammates get the shared effect split sensibly instead of exploding in opposite directions. λ is chosen by 5-fold cross-validation with whole games held out together (grid 250–8,000); the chosen values are printed in section 14. Units: a player's coefficient is points per 100 possessions relative to an average D1 player. All non-D1 players share a single column so games against lower divisions are still adjusted, coarsely.</p>
      <p>A second fit splits impact into offense and defense: two rows per stint (one per side's offensive trips, target = points scored per 100), with each player carrying an offense and a defense coefficient and an extra home-offense indicator absorbing home court. <b>ORAPM</b> is the offensive coefficient; <b>DRAPM</b> is the defensive coefficient negated so higher is always better; the headline <b>RAPM = ORAPM + DRAPM</b>. The player card also decomposes each rating into <b>raw</b> (plain on/off plus-minus vs. league average), <b>teammate</b> (minus the quality of the players they shared the floor with) and <b>opponent</b> (plus the quality of who they faced) — an approximate but faithful guide to where a rating comes from.</p>
      <p>Each season is fit separately. The ratings menu offers four fits of the same data: <b>ridge</b> (this season only — the canonical, everyone-rated view), <b>ridge with a prior</b> (section 3), <b>lasso</b> (an L1 penalty that clips small coefficients to exactly zero, keeping only the impacts the data clearly supports; α = 0.02 margin, 0.01 O/D), and <b>elastic net</b> (a half-and-half blend; α = 0.05 / 0.02, l1_ratio 0.5).</p>

      <H id="prior">3. The early-season prior</H>
      <p>A month into a season, ridge has too few stints to separate most players and pulls nearly everyone to average. The fix: shrink toward a better guess than zero — last season's rating. Mechanically, subtract the prior's prediction from every stint's outcome, fit ridge on the residual, and add the prior back:</p>
      <F>{'b = b_prior + ridge(X, y − X·b_prior)'}</F>
      <p>Returning players start at {C.meta.prior_weight != null ? <b>{C.meta.prior_weight}×</b> : null} last season's rating and move as this season's evidence accumulates. Weights above 1 help because last season's ratings are themselves ridge estimates, already pulled toward zero — scaling them back up undoes some of that shrinkage. The weight began at a conservative 1.0 and was re-tuned in December 2026 on a larger out-of-sample window, where 1.5 projected better in both leagues (the configurations are compared in section 14; 1.75 scored the same and 1.5 was kept for its calibration slope nearest 1); the ridge penalty is re-chosen by cross-validation at the chosen weight.</p>
      <p><b>Box-score prior for newcomers.</b> Freshmen and players new to D1 have no last-season rating and used to start at zero. Instead, a ridge regression fit on last season's players (150+ rated minutes, weighted by minutes) maps a per-40 box line — points, two- and three-point attempts, free-throw attempts, offensive and defensive rebounds, assists, steals, blocks, turnovers, fouls, starter share and minutes per game — to offensive and defensive RAPM, and that mapping is applied to this season's newcomers. Per-40 rates are shrunk toward league average with 120 minutes of average production, so a newcomer with two games gets a mild estimate, not an extreme one. The mapping explains about half of women's offensive ratings (R² 0.54; 0.30 defense) and less for men (0.37 / 0.17) — box scores see offense better than defense. At the re-tuned prior weight the box prior still helps the men's projections and is neutral for the women's, so it stays on in both leagues. {C.meta.box_prior ? 'This season’s projections use it.' : 'This season’s projections don’t use it.'}</p>

      <H id="rates">4. Skill rates, shot quality and shot-making</H>
      <p>The per-skill numbers on player pages are <b>observed on-floor rates, not regressions</b>. An earlier version reran RAPM with four-factor outcomes, but regression credit is collinear for teammates who always share the floor — the same identification problem RAPM has, with far less signal per outcome — so the site now shows plain counts divided by the opportunities that occurred while the player was out there. Numerators are the player's own box totals; denominators accumulate team and opponent totals over exactly the stints the player was in, restricted to games with reconstructed lineups so both sides cover the same floor time. (The four-factor skill-RAPM is kept for seasons that predate the rates.)</p>
      {rates ? (
        <>
          <div className="tbl-wrap" style={{ maxWidth: 760 }}>
            <table>
              <thead><tr><th className="l">Rate</th><th className="l">Definition</th><th>League rate</th><th>Prior strength k</th></tr></thead>
              <tbody>
                {rates.list.map(d => (
                  <tr key={d.key}>
                    <td className="l">{d.label}</td>
                    <td className="l" style={{ whiteSpace: 'normal' }}>{d.desc}</td>
                    <td>{f1(d.lg)}{d.unit === '%' ? '%' : ''}</td>
                    <td>{d.k.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">Live values for {LEAGUE_NAME[route.l].toLowerCase()} {label(route.s)}. FT rate is free-throw attempts per 100 FGA; everything else is a percentage.</p>
        </>
      ) : <p className="note">This season predates the on-floor rates; player pages fall back to the four-factor skill RAPM.</p>}
      <p>Two denominators are estimated, because stints carry eFG-weighted makes and total attempts rather than make/attempt splits: teammate field goals made (on-floor team eFG-makes × the team's season FGM-per-eFG-make ratio, minus the player's own makes) and opponent two-point attempts (opponent FGA × the league's two-point share).</p>
      <p><b>Stabilization.</b> Raw rates on few opportunities are noise, so every rate is shrunk toward the league rate by empirical Bayes:</p>
      <F>{'rate = (num + k·lg) / (den + k)'}</F>
      <p>with the prior strength k set per stat by the method of moments (between-player variance minus binomial noise) and clipped to 25–5,000 opportunities — the k column above, in denominator units. Percentiles are computed on the shrunk rates among players with {rates ? rates.min : 100}+ covered box minutes and oriented so 100 is always good: turnover rate is flipped, and usage keeps its raw orientation because it's a style stat, not a good-or-bad one.</p>
      <p><b>Shot quality and shot-making</b> come from ESPN's shot locations. Every attempt gets an expected make probability from a lookup fit on the league-season's own shots — shot family (rim finishes, two-point jumpers, threes) × 14 distance bands, shrunk toward the family average with 50 pseudo-shots. Then:</p>
      <F>{'shot quality = expected eFG% of the shots a player takes   (where they shoot from)\nshot-making  = actual eFG% − expected eFG%                 (how well they convert)'}</F>
      <p className="note">{prof.lg_xefg != null ? `League expected eFG% this season: ${f1(prof.lg_xefg)}. ` : ''}Shot charts bin attempts on a 2.5 ft grid. Team pages show the same two numbers for and against.</p>

      <H id="wins">5. Wins added & the prospect index</H>
      <p><b>Wins added</b> turns a rating into season value — how many wins a player's impact was worth over a replacement-level fill-in, given how much they actually played:</p>
      <F>{'points added = (RAPM − replacement) × possessions played / 100\nwins added   = points added / points per win'}</F>
      <p>Replacement level ({prof.repl != null ? fr(prof.repl) : 'about −1'} this season) is the minutes-weighted rating of players outside their team's top seven in minutes — the players a team would actually turn to. Points per win ({prof.ppw || 'about 32'} this season) is sd ÷ 0.399: game margins land about sd points either side of expectation (section 14's backtest), so in an evenly matched game one extra point of expected margin raises win probability by the normal density at zero. Wins added uses the this-season ridge rating, so totals grow as the season goes on.</p>
      <p><b>The prospect index</b> is a hand-weighted heuristic, not a model trained on draft outcomes:</p>
      <F>{'0.45 × z(projection rating) × min/(min+300)\n+ 0.35 × z(box-score impact estimate) × min/(min+100)\n+ 0.20 × z(height within position)\n+ 0.50 × class bonus   (Fr 1.0, So 0.5, Jr 0, Sr −0.4)'}</F>
      <p>shown as a percentile among players with 100+ rated minutes. The box-score estimate is the same mapping as the newcomer prior (section 3). Ages aren't in the data, so class year stands in for youth. Read it as "impact + production + size + youth", weighted by hand.</p>

      <H id="roles">6. Roles</H>
      <p>Roles describe offensive style and size, not quality. Players are clustered with k-means (k = 10) on standardized features: shot attempts, assists, turnovers and offensive rebounds per 40, three-point and free-throw rates, the share of shots inside 10 feet and from midrange, height, and listed position (G/F/C) at <b>half weight</b> — at full weight the clusters split almost purely by listed position, which would defeat the point that any position can play any role. The clusters were fit once per league on 2025–26 players with 150+ minutes, named by hand, and saved; every other season is assigned to the nearest saved centroid, so a role name means the same thing every year.</p>
      {prof.archetypes ? <p>The ten {LEAGUE_NAME[route.l].toLowerCase()} roles: {prof.archetypes.map(a => a.name.toLowerCase()).join(', ')}.</p> : null}
      <p className="note">Cluster counts of 6–14 were compared; fit quality falls slowly and smoothly across that range, which is what a continuum of styles looks like. No count is "correct" — ten is a choice, and players near a boundary could reasonably carry either label.</p>

      <H id="projection">7. Team ratings & the game projection</H>
      <p>A team's rating is the minute-weighted sum of its players' ratings — exactly what the regression says a full game of those players is worth. A game projection is two of those, plus home court and pace:</p>
      <ol>
        <li><b>Minutes.</b> Every player is expected to play their season-average minutes, scaled so the active roster fills exactly 200 player-minutes with nobody over 40 (water-filling: anyone who would exceed 40 is capped there and the remainder is re-spread). Minutes you type are held fixed; the rest rebalance around them.</li>
        <li><b>Team strength.</b> Offense O = Σ ORAPM·min/40, defense D = Σ DRAPM·min/40 — the expected value of the regression's five-player sums over the game.</li>
        <li><b>Scoring level.</b> Points per 100 possessions = league level ({consts.level != null ? consts.level : '—'} this season) ± half the <b>home team's own</b> home-court edge (section 8; league average{C.meta.hca100 != null ? `, ${f1(C.meta.hca100)} per 100,` : ''} when a team has no estimate) + own offense − opponent's defense. Neutral-site games get no home edge. Non-D1 opponents use the model's shared non-D1 column for all five slots.</li>
        <li><b>Pace.</b> Each team's possessions per game, regressed toward the league average with 5 pseudo-games; game possessions = pace_home × pace_away ÷ league pace. Score = points per 100 × possessions ÷ 100.</li>
        <li><b>Win probability.</b> The final margin is treated as a bell curve around the projection: P(home win) = Φ(margin / {C.meta.sd.toFixed(1)}), with the spread taken from the out-of-sample backtest in section 14.</li>
      </ol>
      <p>Marking a player OUT gives their minutes to teammates in proportion to their averages; typing minutes fixes that player and rebalances the rest. Everyone starts IN; a "missed last N" tag flags players who haven't appeared in a while. Edits stay in your browser and apply everywhere — the team rating, every remaining game, and the projected record all move together.</p>
      <p className="note">The projection was re-tuned in December 2026. The experiment grid also tried recency-weighted stints, garbage-time dampening, recent-form minutes, rest-day adjustments, blending in the plain ridge, and a possession-scaled win-probability spread — all graded out of sample and rejected; the model above — prior × {C.meta.prior_weight ?? 1.5} with the box-score prior, and the home team's own pooled home edge — is where it settled. The full grid is in METHODOLOGY.md.</p>

      <H id="homecourt">8. Home-court advantage</H>
      <p>Home court is estimated per team from final scores, pooled over several seasons, in one regression:</p>
      <F>{'home margin = rating(home team, season) − rating(away team, season)\n              + [not neutral] × (league HCA + team HCA deviation)'}</F>
      <p>Each team-season gets its own strength rating, so a team that's simply good everywhere doesn't look like it has a big home edge; each team gets one home-court deviation shared across seasons. Deviations are shrunk toward zero with a ridge penalty chosen by cross-validation{hca ? <> — worth <b>{hca.alpha}</b> games of average home court here, so a team with n home games keeps about n/(n+{hca.alpha}) of what its raw numbers say</> : null}. Margins are capped at ±40 so buy-game blowouts don't dominate.</p>
      {hca ? (
        <p>Current {LEAGUE_NAME[route.l].toLowerCase()} fit: league home edge <b>{f1(hca.common)} points</b> from {hca.games.toLocaleString()} games over {hca.seasons.length} seasons; residual spread ±{f1(hca.sigma)} points per game. A single game's margin varies by roughly ±{Math.round(hca.sigma)} points, so even ~55 home games pin a team's edge down only to within about ±1.4 — after shrinkage, most teams sit close to the league value, and that's honest, not timid. The unshrunk per-team numbers (shown for comparison on the Home court page) swing much wider and are mostly noise.</p>
      ) : <p className="note">No pooled home-court fit is available for this league yet; projections fall back to the league edge from the stint model.</p>}
      <p className="note">Since December 2026 the game projections use this table as their home-court term — each home team's own shrunk edge, converted to the per-100 scale at league pace (edge × 100 ÷ league pace), with the league value for teams without an estimate — instead of the stint regression's home-offense coefficient. Both halves of the switch helped the backtest: the stint fit's home coefficient implied about 4.5 points per game early in 2026–27 while four seasons of final scores say 3.0–3.3 (scaling it down was worth roughly 0.1–0.2 points of error on its own), and the team-specific deviations added a little more on top.</p>

      <H id="sims">9. Season simulations</H>
      <p>The Sims page plays out the rest of the season 10,000 times. Every still-scheduled game gets a win probability from the projection model (section 7, rosters at season-average minutes), and each simulation makes one Bernoulli draw per game: P(home win) = Φ(projected margin / sd). Crucially, all teams' outcomes come from the <b>same</b> simulated games — a head-to-head win is the other team's loss — so conference races are properly correlated rather than simulated team by team.</p>
      <p>Per team, the simulation reports mean final wins, their spread and percentiles, the full win-count distribution, projected conference record, and the probability of the best conference regular-season record and a top-4 finish. Standings use winning percentage; <b>ties are broken uniformly at random in each simulation</b>, which splits the probability evenly among tied teams in expectation — no real tiebreaker rules (head-to-head, and so on) are modeled. Conference numbers count regular-season conference-flagged games only; games against non-D1 opponents still count in overall win totals, projected with the shared non-D1 column. The simulation knows nothing about future injuries, and it's rebuilt (with a fresh recorded seed) on every deploy.</p>

      <H id="bracket">10. Bracketology</H>
      <p>The Bracket page projects a 68-team NCAA field and simulates the whole tournament. Selection: every conference sends an auto-bid — the team most likely to win the regular-season title in the season sim (section 9) — and at-larges fill the field by an S-curve score that blends how good the model thinks a team is with what its record actually earned against its schedule. The exact method, verbatim from the data file it ships with:</p>
      <div className="ab-quote">{BRACKET_METHOD}</div>
      <p>WAB (wins above baseline) deserves a plain-language gloss: for each completed game, take the probability a hypothetical top-25-level team (the average of teams ranked 21–30 by net rating) would have won that exact game — same opponent, same venue — and sum actual wins minus those probabilities. Beating good teams on the road raises it; losing games a top-25 team wins lowers it.</p>
      <p>Known simplifications, by design: conference tournaments are not modeled (auto-bids go to the likeliest regular-season champ); seeding is a pure snake with no geography, conference-separation, or bracketing principles; the First Four pairing is mechanical; and every tournament game is neutral-court with no travel or site effects. This is the model's bracket, not a prediction of the committee's.</p>

      <H id="market">11. Versus the betting market</H>
      {mk && mk.rows.length ? (
        <>
          <p>The honest comparison is out-of-sample: each week's games were projected with ratings refit on earlier games only, using the players who actually played, and scored against the closing line and the final margin.</p>
          <div className="tbl-wrap" style={{ maxWidth: 760 }}>
            <table>
              <thead><tr><th className="l">Month</th><th>Games with a line</th><th>Model avg miss</th><th>Line avg miss</th><th>Model picked winner</th><th>Line picked winner</th></tr></thead>
              <tbody>
                {mk.rows.map(r => (
                  <tr key={r.month}>
                    <td className="l">{mLabel(r.month)}</td><td>{r.games.toLocaleString()}</td><td>{r.model.toFixed(2)}</td><td><b>{r.line.toFixed(2)}</b></td><td>{pct(r.model_win)}</td><td>{pct(r.line_win)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">2025–26 uses DraftKings closing lines; this season uses the line ESPN lists, through {mk.through}. The line is more accurate every month. The model starts a season about two points behind and closes most of the gap by February.</p>
        </>
      ) : <p>No model-vs-line history is available for this league yet.</p>}
      <p><b>No betting edge is claimed.</b> Betting rules built on model-versus-line disagreement (thresholds of 3–5 points, requiring ridge and lasso to agree, spread caps, searched bounds) won 47–53% against the spread out of sample — coin-flip territory. Read the projections as forecasts, not picks.</p>
      <p>The Market page also shows a season-to-date scorecard (against-the-spread record by edge size, straight-up picks, calibration). Be clear about what that is: those numbers are <b>retrospective</b> — the ratings were trained on the very games being graded — so the model looks better there than it would have live. The page labels them as such. The edge board of upcoming games, by contrast, is a genuine live comparison: the line doesn't know the model and the model doesn't know the line.</p>

      <H id="brief">12. The daily brief</H>
      <p>The front page recaps the most recent completed night and ranks the coming slate. Three computed pieces:</p>
      <p><b>Top performances</b> are ranked by the full Hollinger game score, from each player's box line:</p>
      <F>{'GmSc = PTS + 0.4·FGM − 0.7·FGA − 0.4·(FTA − FTM) + 0.7·ORB + 0.3·DRB\n       + STL + 0.7·AST + 0.7·BLK − 0.4·PF − TOV'}</F>
      <p><b>Surprises</b> are that night's D1-vs-D1 finals decided by fewer than 20 points, ranked by |actual margin − projected margin|, with the projection computed from the players who actually dressed at season-average minutes (the retrospective convention of section 11 — a blowout nobody expected to be close isn't a surprise worth surfacing). A game is an upset when the model's favorite lost.</p>
      <p><b>Watchability</b> ranks the slate with a hand-weighted 0–100 score — editorial, not a model output:</p>
      <F>{'watch = 35·closeness + 30·quality + 25·rankings + 10·stakes\n\ncloseness = 1 − |projected margin| / 18, floored at 0\nquality   = (net_home + net_away + 10) / 100, clamped to [0,1]\nrankings  = (26 − AP rank)/25 per team, blended 0.7·better + 0.3·worse side\nstakes    = conference games where both sides hold live sim odds:\n            min(1, 2·√(p_home·p_away)),  p = max(pTitle, 0.6·pTop4)'}</F>
      <p className="note">One marquee team is still a draw (hence the 70/30 blend); unranked teams contribute 0; stakes are 0 without simulation data.</p>

      <H id="composites">13. Site-defined composites</H>
      <p>A few pages combine model outputs with hand-picked weights. These are editorial conveniences, clearly not fitted models — the weights were chosen by judgment, and reasonable people would choose differently.</p>
      <p><b>Awards</b> (player of the year, All-America, conference MVPs): eligibility is 100+ rated minutes and 15+ MPG, and</p>
      <F>{'award score  = wins added + 2.0 × team quality × (MPG ÷ 40)\nteam quality = ½ · win% + ½ · percentile rank of the team’s average margin'}</F>
      <p>Wins added already blends impact and playing time; the team term rewards playing for a winner, scaled by minutes so a bench player on a great team can't ride the bonus.</p>
      <p><b>Player similarity</b> (the Compare page) is a weighted z-scored distance: {rates ? `the ${rates.list.length} on-floor rates (weight 1 each), ` : prof.skills ? 'the eight skill-RAPM axes (weight 1 each), ' : ''}offensive and defensive ridge RAPM (1.5 each), minutes per game (1){prof.bio ? ', height (1) and class (0.5)' : ''} — √(Σ w·Δz² / Σ w) over all players with 100+ minutes, with missing features skipped and the weights renormalized. Smaller is more similar.</p>
      <p><b>The style map</b> plots every team on two axes chosen from a curated set: pace, the four-factor <i>values</i> (offensive and defensive eFG%, turnover rates both ways, offensive rebound rate, free-throw rate), and the model's net/offense/defense ratings plus average margin. Quadrant lines sit at the league medians; the corner labels are generated from the axis definitions.</p>
      <p><b>Conference standings</b> are computed, not scraped: conference W–L counts regular-season conference-flagged finals where both teams are members, excluding conference tournaments — which is why they can differ slightly from a school's official release when ESPN's flags do.</p>
      <p><b>Scouting reports</b> on team pages are generated text: four factors for and against ranked across D1 (top and bottom 15% become strengths and weaknesses), pace and shot mix for style, and wins added, roles and skills for the player lines.</p>

      <H id="validation">14. Validation & backtests</H>
      <h3>Does it project? {LEAGUE_NAME[route.l]} {label(route.s)}</h3>
      {bt ? (
        <>
          <p>Out-of-sample test: the player ratings <i>and</i> the team home-court table are refit on the {bt.train_games} games before {dayLong(bt.cutoff)} (pre-cutoff games only), then used to project every later D1-vs-D1 game with the players who actually dressed. Each row is a configuration of the prior (section 3); the ridge penalty is re-chosen by cross-validation for each. The row marked "used" is the site's setting.</p>
          <div className="tbl-wrap" style={{ maxWidth: 760 }}>
            <table>
              <thead><tr><th className="l">Ratings</th><th>Games</th><th>Avg miss (pts)</th><th>RMSE</th><th>Picked winner</th><th>Calibration slope</th></tr></thead>
              <tbody>
                {btRows.map(([k, x]) => (
                  <tr key={k} className={k === chosen ? 'tm-used' : ''}>
                    <td className="l">
                      {k === 'ridge' ? 'This season only (weight 0)' : `Last season × ${x.decay ?? k.split('_')[1]}${x.box ? ' + box-score prior for newcomers' : ''}`}
                      {k === chosen ? <> <span className="tag edit">used</span></> : null}
                    </td>
                    <td>{x.n_games}</td><td>{x.mae.toFixed(2)}</td><td>{x.rmse.toFixed(2)}</td><td>{pct(x.winner_acc)}</td><td>{x.slope.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">Avg miss is the mean absolute error of the projected margin. A calibration slope near 1 means projected spreads are the right size: 1.2 would mean real margins run 20% wider than projected. The projection's win-probability spread (sd = {C.meta.sd.toFixed(1)}) is this backtest's residual spread.</p>
        </>
      ) : <p>No backtest for this season.</p>}
      <h3>Pipeline checks, {label(route.s)}</h3>
      <div className="tm-stats" style={{ maxWidth: 900 }}>
        <div><b>{v.corr_margin}</b><span>Team rating vs actual margin (correlation)</span></div>
        <div><b>{v.mae_min}</b><span>Minutes error per player, reconstructed vs box score</span></div>
        <div><b>{v.excluded} / {v.games}</b><span>Games dropped for bad substitution data</span></div>
        <div><b>{v.stints.toLocaleString()}</b><span>Stints in the model</span></div>
      </div>
      <p className="note">Lineups are rebuilt from ESPN substitution events and checked against official minutes; games that don't reconcile within 1.5 minutes per player are left out, as are games with under 10 substitution events or without five identifiable starters per side. Stint points reconcile exactly to final scores, and stint seconds partition the game clock. Ridge penalty by cross-validation: {v.lam_margin} (margin) and {v.lam_od} (offense/defense).{v.corr_win != null ? ` Team rating also correlates ${v.corr_win} with win percentage.` : ''}</p>

      <H id="limits">15. Limitations</H>
      <ul>
        <li><b>Coverage.</b> Substitution events exist only from February 12, 2025, in both leagues — men's 2024–25 is late-season only, women's history starts at 2025–26, and nothing earlier can be rated from this source.</li>
        <li><b>Collinear teammates.</b> Players who almost always share the floor are genuinely hard to tell apart; ridge keeps their numbers stable but read their individual splits with care. The same problem is why the skill rates (section 4) are observed rather than regressed.</li>
        <li><b>Estimated possessions.</b> The FGA − OREB + TO + 0.44·FTA proxy is standard but not exact; nothing in the feed tracks possessions.</li>
        <li><b>Not causal.</b> Coaches don't deploy lineups randomly. RAPM is an adjusted association, and usage, role and matchups are not modeled.</li>
        <li><b>In-sample numbers on past games.</b> Any model margin shown next to a completed game — finals pages, the daily brief's surprises, the Market page's season scorecard — comes from ratings trained on that very game. They describe, they don't predict; the only honest forecasting records are the backtest and the weekly-refit market table (sections 14 and 11).</li>
        <li><b>The market scorecard is retrospective</b> (section 11), and the out-of-sample record shows the closing line is more accurate than the model. No betting edge.</li>
        <li><b>Projections know nothing about injuries</b> until you mark them, and nothing about travel, rest, altitude or motivation.</li>
        <li><b>Simulations and bracketology simplify.</b> Standings ties split at random (no real tiebreakers); conference tournaments aren't modeled; seeding ignores geography and committee principles.</li>
        <li><b>Shrinkage cuts both ways.</b> Low-minute players are pulled toward average by construction, early-season skill rates sit near the league rate until the denominator grows, and per-team home edges stay close to the league value because the data can't honestly say more. The conservative number is the feature.</li>
        <li><b>Hand-weighted composites</b> — the prospect index, award score, watchability, similarity weights — are editorial (sections 5, 12, 13), not fitted to any outcome.</li>
        <li><b>Single-season noise.</b> Treat small rating differences between players as ties.</li>
      </ul>

      <h2>Data and code</h2>
      <p>ESPN play-by-play, box scores, and schedules from the sportsdataverse releases behind <a href="https://wehoop.sportsdataverse.org/">wehoop</a> and <a href="https://hoopr.sportsdataverse.org/">hoopR</a>. Modeling in Python with scikit-learn. Everything on this page is regenerated by the pipeline on each deploy. Source: <a href="https://github.com/lukemcfaul/cbb-rapm">github.com/lukemcfaul/cbb-rapm</a>.</p>
    </div>
  );
}
