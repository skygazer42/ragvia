import { z } from 'zod'
import type { CanvasLaneId, CanvasPoint } from './ontology-canvas-model'

const pointSchema = z
  .object({ x: z.number().finite().min(160).max(6000), y: z.number().finite().min(24).max(8_000_000) })
  .strict()
const viewSchema = z
  .object({
    version: z.literal(1),
    collapsed: z.array(z.enum(['sources', 'objects', 'calculations', 'evidence'])).max(4),
    libraryCollapsed: z.boolean(),
    positions: z.record(z.string().max(1000), pointSchema).refine((value) => Object.keys(value).length <= 5000),
    viewport: z
      .object({
        x: z.number().finite().min(-12000).max(12000),
        y: z.number().finite().min(-16_000_000).max(16_000_000),
        zoom: z.number().finite().min(0.3).max(1.6),
      })
      .strict(),
  })
  .strict()

export type CanvasView = z.infer<typeof viewSchema>
export type CanvasState = { view: CanvasView; history: CanvasView['positions'][]; restored: boolean }
export type CanvasAction =
  | { type: 'restore'; view: CanvasView }
  | { type: 'move'; key: string; point: CanvasPoint }
  | { type: 'viewport'; viewport: CanvasView['viewport'] }
  | { type: 'collapse'; lane: CanvasLaneId }
  | { type: 'library' }
  | { type: 'reveal'; lane: CanvasLaneId }
  | { type: 'undo' }

export const defaultCanvasView = (): CanvasView => ({
  version: 1,
  collapsed: ['evidence'],
  libraryCollapsed: false,
  positions: {},
  viewport: { x: 12, y: 12, zoom: 1 },
})
export const canvasStorageKey = (sessionKey: string, workspaceId: string) =>
  `ragvia:ontology-canvas:1:${JSON.stringify([sessionKey, workspaceId])}`

export function parseCanvasView(text: string | null): CanvasView {
  if (!text || text.length > 1000000) return defaultCanvasView()
  try {
    const parsed = viewSchema.safeParse(JSON.parse(text))
    return parsed.success ? parsed.data : defaultCanvasView()
  } catch {
    // Browser storage is an untrusted read boundary, never a definition source.
    return defaultCanvasView()
  }
}

export function canvasReducer(state: CanvasState, action: CanvasAction): CanvasState {
  const { view } = state
  switch (action.type) {
    case 'restore':
      return { view: action.view, history: [], restored: true }
    case 'move':
      return {
        ...state,
        history: [...state.history.slice(-29), view.positions],
        view: { ...view, positions: { ...view.positions, [action.key]: action.point } },
      }
    case 'viewport':
      return { ...state, view: { ...view, viewport: action.viewport } }
    case 'collapse':
      return {
        ...state,
        view: {
          ...view,
          collapsed: view.collapsed.includes(action.lane)
            ? view.collapsed.filter((lane) => lane !== action.lane)
            : [...view.collapsed, action.lane],
        },
      }
    case 'reveal':
      return { ...state, view: { ...view, collapsed: view.collapsed.filter((lane) => lane !== action.lane) } }
    case 'library':
      return { ...state, view: { ...view, libraryCollapsed: !view.libraryCollapsed } }
    case 'undo': {
      const previous = state.history.at(-1)
      return previous
        ? { ...state, history: state.history.slice(0, -1), view: { ...view, positions: previous } }
        : state
    }
  }
}
