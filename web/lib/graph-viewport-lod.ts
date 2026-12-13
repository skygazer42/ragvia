export type GraphViewportRect = Readonly<{
  minX: number
  minY: number
  maxX: number
  maxY: number
}>

type GraphEndpoint =
  | string
  | number
  | {
      id?: string | number | null
    }
  | null
  | undefined

type GraphViewportNode = {
  id?: string | number | null
  x?: number | null
  y?: number | null
}

type GraphViewportLink = {
  id?: string | number | null
  index?: number | null
  source?: GraphEndpoint
  target?: GraphEndpoint
}

type GraphViewportTier = 'overview' | 'balanced' | 'detail'

export type GraphViewportLod = Readonly<{
  tier: GraphViewportTier
  visibleNodeIds: ReadonlySet<string>
  visibleLinkIds: ReadonlySet<string>
  hiddenNodeCount: number
  hiddenLinkCount: number
}>

const DEFAULT_LARGE_GRAPH_NODE_THRESHOLD = 600
const DEFAULT_OVERVIEW_NODE_LIMIT = 420
const DEFAULT_VIEWPORT_OVERSCAN = 0.18

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function normalizeRect(rect: GraphViewportRect): GraphViewportRect {
  const minX = Math.min(rect.minX, rect.maxX)
  const maxX = Math.max(rect.minX, rect.maxX)
  const minY = Math.min(rect.minY, rect.maxY)
  const maxY = Math.max(rect.minY, rect.maxY)
  return { minX, minY, maxX, maxY }
}

function expandRect(rect: GraphViewportRect, ratio: number): GraphViewportRect {
  const normalized = normalizeRect(rect)
  const width = Math.max(1, normalized.maxX - normalized.minX)
  const height = Math.max(1, normalized.maxY - normalized.minY)
  const padX = width * Math.max(0, ratio)
  const padY = height * Math.max(0, ratio)
  return {
    minX: normalized.minX - padX,
    minY: normalized.minY - padY,
    maxX: normalized.maxX + padX,
    maxY: normalized.maxY + padY,
  }
}

function coerceNodeId(node: GraphViewportNode): string {
  if (typeof node.id === 'string' && node.id.trim()) return node.id
  if (typeof node.id === 'number') return String(node.id)
  return ''
}

function coerceEndpointId(endpoint: GraphEndpoint): string {
  if (endpoint == null) return ''
  if (typeof endpoint === 'string' || typeof endpoint === 'number') return String(endpoint)
  if (typeof endpoint === 'object' && 'id' in endpoint) {
    const id = endpoint.id
    if (typeof id === 'string' || typeof id === 'number') return String(id)
  }
  return ''
}

function coerceLinkId(link: GraphViewportLink, index: number): string {
  if (typeof link.id === 'string' && link.id.trim()) return link.id
  if (typeof link.id === 'number') return String(link.id)
  if (typeof link.index === 'number' && Number.isFinite(link.index)) return `link-${link.index}`
  return `link-${index}`
}

function getGraphViewportTier(args: {
  globalScale: number
  totalNodeCount: number
  largeGraphNodeThreshold?: number
}): GraphViewportTier {
  const threshold = args.largeGraphNodeThreshold ?? DEFAULT_LARGE_GRAPH_NODE_THRESHOLD
  if (args.totalNodeCount <= threshold) return 'detail'
  if (args.globalScale < 0.45) return 'overview'
  if (args.globalScale < 1.45) return 'balanced'
  return 'detail'
}

export function buildNodeDegrees(links: readonly GraphViewportLink[]): Map<string, number> {
  const degree = new Map<string, number>()
  for (const link of links) {
    const source = coerceEndpointId(link.source)
    const target = coerceEndpointId(link.target)
    if (!source || !target) continue
    degree.set(source, (degree.get(source) ?? 0) + 1)
    degree.set(target, (degree.get(target) ?? 0) + 1)
  }
  return degree
}

export function buildGraphViewportLod(args: {
  nodes: readonly GraphViewportNode[]
  links: readonly GraphViewportLink[]
  viewport: GraphViewportRect
  nodeDegrees?: ReadonlyMap<string, number>
  globalScale: number
  totalNodeCount?: number
  selectedNodeIds?: ReadonlySet<string>
  maxOverviewNodes?: number
  overscanRatio?: number
  largeGraphNodeThreshold?: number
}): GraphViewportLod {
  const totalNodeCount = args.totalNodeCount ?? args.nodes.length
  const tier = getGraphViewportTier({
    globalScale: args.globalScale,
    totalNodeCount,
    largeGraphNodeThreshold: args.largeGraphNodeThreshold,
  })

  if (tier === 'detail' && totalNodeCount <= (args.largeGraphNodeThreshold ?? DEFAULT_LARGE_GRAPH_NODE_THRESHOLD)) {
    return {
      tier,
      visibleNodeIds: new Set(args.nodes.map(coerceNodeId).filter(Boolean)),
      visibleLinkIds: new Set(args.links.map((link, index) => coerceLinkId(link, index))),
      hiddenNodeCount: 0,
      hiddenLinkCount: 0,
    }
  }

  const viewport = expandRect(args.viewport, args.overscanRatio ?? DEFAULT_VIEWPORT_OVERSCAN)
  // Force simulation mutates coordinates. Each viewport update needs just one range query.
  const candidates: string[] = []
  for (const node of args.nodes) {
    const { x, y } = node
    if (!isFiniteNumber(x) || !isFiniteNumber(y)) continue
    if (!(x >= viewport.minX && x <= viewport.maxX && y >= viewport.minY && y <= viewport.maxY)) continue
    const id = coerceNodeId(node)
    if (id) candidates.push(id)
  }

  // Visibility is a membership test. Only rank nodes when the overview has to discard some.
  const limit = Math.max(1, Math.floor(args.maxOverviewNodes ?? DEFAULT_OVERVIEW_NODE_LIMIT))
  if (tier === 'overview' && candidates.length > limit) {
    const degree = args.nodeDegrees ?? buildNodeDegrees(args.links)
    candidates.sort((a, b) => (degree.get(b) ?? 0) - (degree.get(a) ?? 0) || a.localeCompare(b))
    candidates.length = limit
  }

  const visibleNodeIds = new Set(candidates)
  if (args.selectedNodeIds) {
    for (const id of args.selectedNodeIds) {
      if (id) visibleNodeIds.add(id)
    }
  }

  const visibleLinkIds = new Set<string>()
  args.links.forEach((link, index) => {
    const source = coerceEndpointId(link.source)
    const target = coerceEndpointId(link.target)
    if (!source || !target) return
    if (visibleNodeIds.has(source) && visibleNodeIds.has(target)) {
      visibleLinkIds.add(coerceLinkId(link, index))
    }
  })

  return {
    tier,
    visibleNodeIds,
    visibleLinkIds,
    hiddenNodeCount: Math.max(0, args.nodes.length - visibleNodeIds.size),
    hiddenLinkCount: Math.max(0, args.links.length - visibleLinkIds.size),
  }
}
