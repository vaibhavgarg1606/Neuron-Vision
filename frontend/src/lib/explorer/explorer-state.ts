/** Shared state of the model explorer: one selection drives the 2D view, the 3D view and the inspector. */

export type ViewMode = '2d' | '3d';
export type InspectorTab = 'maps' | 'insights';

export interface ExplorerState {
    view: ViewMode;
    layerId: string | null;
    /** Channel shown in the large preview, or null. Always belongs to `layerId`. */
    channel: number | null;
    tab: InspectorTab;
}

export type ExplorerAction =
    | { type: 'selectLayer'; layerId: string }
    | { type: 'selectChannel'; channel: number | null }
    | { type: 'setView'; view: ViewMode }
    | { type: 'setTab'; tab: InspectorTab }
    | { type: 'analysisReady'; firstLayerId: string | null }
    | { type: 'analysisCleared' };

export const initialExplorerState: ExplorerState = { view: '2d', layerId: null, channel: null, tab: 'maps' };

export function explorerReducer(state: ExplorerState, action: ExplorerAction): ExplorerState {
    switch (action.type) {
        case 'selectLayer':
            return action.layerId === state.layerId ? state : { ...state, layerId: action.layerId, channel: null };
        case 'selectChannel':
            return state.layerId === null ? state : { ...state, channel: action.channel };
        case 'setView':
            return { ...state, view: action.view }; // the selection is deliberately untouched
        case 'setTab':
            return { ...state, tab: action.tab };
        case 'analysisReady':
            // A new analysis starts on its first layer; the view mode and tab are the user's choice and are kept.
            return { ...state, layerId: action.firstLayerId, channel: null };
        case 'analysisCleared':
            return { ...state, layerId: null, channel: null };
    }
}
