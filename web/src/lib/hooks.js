import { useSyncExternalStore } from 'react';
import { subscribeEdits, editsVersion } from '../model/edits.js';

/* Re-render when injury/minutes edits or the chosen model change anywhere. */
export const useEdits = () => useSyncExternalStore(subscribeEdits, editsVersion);
