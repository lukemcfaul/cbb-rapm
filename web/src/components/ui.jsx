/* Shared UI primitives. Section pages may add their own components inside
 * their section folder; promote to here only in a dedicated cleanup pass. */
import { fr, logo, headshot } from '../lib/format.js';

export const Img = ({ src, alt = '', className = '', ...rest }) => (
  <img src={src} alt={alt} className={className} loading="lazy"
       onError={e => { e.currentTarget.style.visibility = 'hidden'; }} {...rest} />
);

export const Logo = ({ id, className = 'logo' }) => <Img src={logo(id)} className={className} alt="" />;
export const Headshot = ({ l, id, className = 'headshot' }) => <Img src={headshot(l, id)} className={className} alt="" />;

/* signed rating value with a small magnitude bar */
export const Rv = ({ x, scale = 10 }) =>
  x == null ? <span className="muted">—</span> : (
    <span className={`rv ${x >= 0 ? 'num-good' : 'num-bad'}`}>
      {fr(x)}
      <i style={{ width: Math.min(Math.abs(x) / scale, 1) * 42, background: x >= 0 ? 'var(--good)' : 'var(--bad)' }} />
    </span>
  );

/* home/away win-probability bar in team colors */
export const WpBar = ({ C, g, pr }) => {
  const ha = C.tById.get(g.home), aa = C.tById.get(g.away);
  const hc = ha && ha.color ? '#' + ha.color : 'var(--chart-h)', ac = aa && aa.color ? '#' + aa.color : 'var(--chart-a)';
  return (
    <div className="wpbar" aria-hidden="true">
      <i style={{ width: `${(1 - pr.wpHome) * 100}%`, background: ac }} />
      <i style={{ width: `${pr.wpHome * 100}%`, background: hc }} />
    </div>
  );
};

export const Loading = () => <div className="loading">Loading…</div>;
export const Empty = ({ children }) => <div className="empty">{children}</div>;

/* clickable <th>; owns no state — pass {k, dir} sort state and a setter */
export const Th = ({ k, sort, setSort, dir = 'desc', className = '', children }) => (
  <th className={`${className} ${sort.k === k ? sort.dir : ''}`.trim()} data-k={k}
      onClick={() => setSort(sort.k === k ? { k, dir: sort.dir === 'desc' ? 'asc' : 'desc' } : { k, dir })}>
    {children}
  </th>
);
