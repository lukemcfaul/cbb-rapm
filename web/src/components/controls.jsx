/* Shared interactive controls tied to the edits/model store. */
import { projModel, setProjModel, editedTeams, clearEdits } from '../model/edits.js';
import { useEdits } from '../lib/hooks.js';
import { teamName } from '../lib/format.js';

export function ModelPicker({ C }) {
  useEdits();
  return (
    <label>Ratings{' '}
      <select value={projModel(C)} onChange={e => setProjModel(C, e.target.value)}>
        {C.meta.models.filter(m => m.key === 'ridge' || m.key === 'prior').map(m => (
          <option key={m.key} value={m.key}>{m.label}</option>
        ))}
      </select>
    </label>
  );
}

export function EditsNote({ C }) {
  useEdits();
  const ed = editedTeams(C);
  if (!ed.length) return null;
  return (
    <>
      <span className="tag edit" title={ed.map(t => teamName(C, t)).join(', ')}>
        {ed.length} team{ed.length > 1 ? 's' : ''} with injury or minutes edits
      </span>
      <button className="btn ghost" onClick={() => clearEdits(C)}>Clear all edits</button>
    </>
  );
}
