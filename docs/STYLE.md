# Floor Time — design system

Owner: design system team. Files: `web/src/styles/tokens.css`, `web/src/styles/base.css`,
`web/index.html`, `web/src/components/Header.jsx`. Page teams: read this before writing
section CSS.

## Direction

**"Box score, modernized."** Floor Time is a serious sports-analytics product, 80% data
tables. The aesthetic is Linear/Stripe-grade restraint with a basketball voice:

- **Bright by default.** Direct user feedback ("I want the website to look brighter")
  moved us off system-theme-following. The default experience is the light theme for
  everyone — near-white page, pure-white surfaces, crisp cool-neutral borders, high-key
  overall. Dark mode still exists but is **opt-in** via the header toggle; it keeps the
  warm "courtside" charcoal identity (not blue-slate), lightly retuned so it isn't muddy.
- **One accent, used a bit more generously.** Basketball orange (`--accent` #e5671b)
  appears where it carries information or identity: the 3px header keyline, the active
  section pill (`--accent-soft` fill + `--accent-ink` text), active subnav underline,
  sort arrows, focus rings, edit tags, highlighted stat tiles (`.tile.hi`), the `.hero`
  band, the brand mark. It is still never decorative wash, never a gradient.
- **Two voices of type.** Geist (UI/body — a crisp grotesque with true tabular numerals)
  does the work; Barlow Condensed (headings, uppercase wordmark) is the sports-broadcast
  voice. Geist Mono for code/raw data.
- **Hairlines over boxes, density over padding.** Tables use 1px row hairlines, no zebra
  striping, tight-but-scannable 6px row padding.

## Theming (wave 3)

One mechanism, no media queries:

- The **light palette lives on bare `:root`**; the **dark palette applies only under
  `:root[data-theme="dark"]`**. `prefers-color-scheme` is gone from `tokens.css` on
  purpose — OS preference does not pick the theme.
- An inline `<script>` in `index.html` sets `data-theme` on `<html>` from the
  localStorage key **`ft:theme`** (JSON via `lib/store.js`) *before first paint*, so
  returning dark-mode users get no light flash. Anything other than `'dark'` means light.
- The sun/moon toggle in the header (`Header.jsx` → `ThemeToggle`) persists the choice
  and re-applies the attribute plus the `color-scheme`/`theme-color` metas on change.
- Page authors do nothing: if you only use tokens, both themes work. Test both via the
  toggle (not your OS setting).

## Tokens (`tokens.css`)

Never hardcode colors or font stacks in section CSS — always `var(--…)`.

| Token | Role |
|---|---|
| `--bg` | page background |
| `--surface` | cards, tables, header |
| `--surface-2` | hover fills, tracks, tag/chip backgrounds |
| `--border` / `--border-strong` | hairlines / emphasized rules (thead bottom, tfoot top) |
| `--text` / `--text-2` / `--muted` | primary / secondary / de-emphasized ink (all ≥ 4.5:1 on `--surface` in both themes) |
| `--accent` | brand orange, graphic uses only (3.3:1 light — not body-text-safe) |
| `--accent-ink` | text-grade accent: links, hovered names, sorted-header labels |
| `--accent-soft` | light accent tint: fill behind accent-ink text (tags, `.cover`) and hero/stat surfaces (`.hero`, `.tile.hi`, active section pill) |
| `--good` / `--bad` | positive / negative values. Validated as a CVD-safe pair (ΔE ≥ 8) and ≥ 4.5:1 text contrast in both themes. **Always pair with a printed sign or label — never color alone.** |
| `--warn` | cautions, stale-data notes (text-grade in both themes) |
| `--chart-h` / `--chart-a` | neutral home/away fallbacks when a team has no color; separated by lightness |
| `--font-sans` / `--font-display` / `--font-mono` | Geist / Barlow Condensed / Geist Mono |
| `--fs-xs … --fs-2xl` | type scale (11.5 / 13 / 13.5 / 15 / 17 / 22 / 32px) |
| `--radius` / `--radius-sm` | 8px cards·tables / 6px controls |
| `--shadow-1` / `--shadow-2` | resting card / raised (modals, popovers) |
| `--page-max` | 1200px content width |

Dark mode is the `:root[data-theme="dark"]` block; every token is redefined there. If you
only use tokens, your page is dark-ready for free (see **Theming** above — the toggle, not
the OS, picks the theme). Team colors from data (hex strings) are the one sanctioned
non-token color — use them for wpbar segments and team identity marks.

## Type rules

- `h1`/`h2` are already set in the display face — just use the elements.
- Body and tables default to the right sizes; prefer `var(--fs-…)` over raw px.
- Numeric columns: `table` already sets `font-variant-numeric: tabular-nums`. If you render
  numbers outside a table that must align vertically (stat strips, tickers), set
  `font-variant-numeric: tabular-nums` yourself.
- Intermediate weights (550, 650) are intentional — Geist is a variable font.

## Class catalog (the contract)

Shell (rendered by Header/App — don't re-create): `.top`, `.top-in`, `.brand`,
`.nav.sections`, `.top-controls`, `.seg`, `.season`, `.theme-btn`, `.subnav-wrap`,
`.subnav`, `#main`, `#foot`.

### Tables
- `.tbl-wrap` — wrap **every** table. Gives the card, border, radius, and horizontal
  scroll on mobile. Never let a table paint directly on `--bg`.
- `th`/`td` right-align by default (numbers); add `.l` for text columns.
- Sortable headers get `.asc`/`.desc` (via `components/ui.jsx` `Th`) — the sorted header
  turns accent with an arrow.
- `tr.click` — clickable rows (pointer + name highlight on hover).
- `td.rank` — the `#` column: muted, smaller, width-collapsed.
- `.who` + `.nm` — entity cell: logo/headshot + name (medium weight). `tr.click:hover .nm`
  turns accent automatically.
- `.tag` — small chip. Variants: `.tag.ap` (AP rank), `.tag.edit` (user-edited marker).
- `.num-good` / `.num-bad` — signed-value text color. Include the sign in the text.
- `.rv` — signed value + magnitude bar (use the `Rv` component from `components/ui.jsx`;
  don't hand-roll).
- `.logo` (22px, contain) / `.headshot` (26px, round, cover).
- `.wpbar` — win-probability split bar; segments are `<i>` with inline width/background
  (team colors or `--chart-h`/`--chart-a`). Always show the % as text next to it.

### Page chrome
- `h1` + `.lede` — every page opens with these.
- `.bar` — the filter/control row between lede and table. `.grow` is the spacer,
  `.count` the result count.
- `.note` — footnote under a table.
- `.cover`, `.loading`, `.empty`, `.placeholder` — notices and states.
- `.two` — 2-column grid (collapses ≤ 880px). `.prose` — long-form text pages.

### Primitives (wave 3 — generic blocks for new pages)
- `.card` — plain content card (surface + border + radius + `--shadow-1`, 14/16px
  padding). For anything that isn't a table; tables keep using `.tbl-wrap`.
- `.tiles` > `.tile` — stat-tile row. Inside a tile: `.val` (big tabular number) then
  `.lbl` (small uppercase label). Tiles flex-wrap and share width. `.tile.hi` is the
  accent-highlighted tile (`--accent-soft` fill, `--accent-ink` value) — use it for the
  one number the page leads with, at most one or two per row.
- `.hero` — lede band for landing pages (the daily brief). `--accent-soft` panel; put
  `.kicker` (small uppercase accent eyebrow — e.g. the date), `h1`, and `.lede` inside.
  One per page, at the top.
- `.pills` > `.pill` — row of small toggle/filter chips. State goes on
  `aria-pressed="true"` (inverts to ink, like `.seg`). Use `.seg` for exclusive 2–3-way
  switches, `.pills` for multi-select filters or longer option rows.

### Controls
- `.btn` (+ `.btn.ghost`), `select`, `input[type=search|text|number]` — all pre-styled at
  30px min-height; don't restyle them per-section.
- `.seg` — segmented control; pressed chip inverts to ink. Reusable for any 2–3-way toggle
  (use `aria-pressed`).

## Do / don't for page authors

**Do**
- Prefix section CSS classes (`pl-`, `gm-`, `tm-`) and keep files inside your section folder.
- Use `--accent-ink` for any accent-colored *text*; reserve `--accent` for fills, bars,
  2px rules, and arrows.
- Pair every `--good`/`--bad` color with a sign, word, or icon (CVD + the color never
  carries meaning alone).
- Put wide content in a horizontally scrolling container (`.tbl-wrap` does this for tables).
- Test both themes — if you only used tokens, this is a formality.

**Don't**
- No hardcoded hex (except team colors from data), no new fonts, no shadows beyond
  `--shadow-1/2`.
- No gradients, glass/blur effects, or emoji in UI.
- No zebra striping, bold entire rows, or extra borders inside tables — hairlines are
  already there.
- Don't use `--good`/`--bad`/`--warn` as chart series colors — they are reserved for
  polarity/status. For multi-series charts, start from team colors or ask the design team
  for a categorical ramp (and validate it with the dataviz palette validator).
- Don't make text smaller than `--fs-xs` or lighter than `--muted`.

## Data-color provenance

`--good`/`--bad` were grid-searched in wave 1 and re-validated in wave 3 against the
brighter surfaces (Viénot protan/deutan simulation + Lab ΔE, plus WCAG ratios): light
`#0a5c31`/`#cc2e5a` — protan ΔE 25.4, deutan 23.1, text contrast 8.1/5.1 on white and
7.4/4.7 on `--surface-2` `#f4f5f7`; dark `#4cc383`/`#e25d78` — protan ΔE 13.0, deutan
11.5, contrast 7.7/5.0 on `#1c1b19`. (Wave 3 darkened light `--bad` and brightened dark
`--bad` slightly; both changes *increased* contrast and kept CVD separation well above the
ΔE ≥ 8 bar.) They sit outside the categorical lightness band *on purpose* — they are
status/text colors tuned for WCAG text contrast, not series colors. Other wave-3 numbers:
`--muted` `#697080` is 4.96:1 on white / 4.55:1 on `--surface-2`; `--accent-ink` `#a8450a`
is 5.96:1 on white and 5.31:1 on `--accent-soft` `#ffefe3`; dark `--accent-ink` `#ff9a57`
is 8.2:1 on surface and 6.95:1 on dark `--accent-soft` `#3a2412`. `--chart-h`/`--chart-a`
are deliberate near-neutrals separated by ~30 ΔE of lightness; the lighter one is sub-3:1
against the surface, so any bar using them must keep its printed label (the relief rule).
