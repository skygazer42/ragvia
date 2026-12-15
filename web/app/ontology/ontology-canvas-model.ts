import type {
  EnterpriseOntologyAssetView,
  EnterpriseOntologyDefinitionView as Definition,
} from '@/types/enterprise-ontology'
import { assetCategories, bindingRoles, type AssetCategory } from './ontology-model'

export const canvasLanes = [
  { id: 'sources', label: '数据源', detail: '来源与字段' },
  { id: 'objects', label: '业务对象', detail: '身份与关联' },
  { id: 'calculations', label: '业务计算', detail: '指标与业务逻辑' },
  { id: 'evidence', label: '知识与依据', detail: '文档、概念与文书' },
] as const

export type CanvasLaneId = (typeof canvasLanes)[number]['id']
export type AssetSelection = { category: AssetCategory; id: string }
export type CanvasNode = {
  key: string
  asset: AssetSelection
  lane: CanvasLaneId
  label: string
  kind: string
  detail: string
}
export type CanvasEdge = {
  key: string
  from: string
  to: string
  label: string
  asset: AssetSelection
}
export type CanvasModel = { nodes: CanvasNode[]; edges: CanvasEdge[] }
export type CanvasPoint = { x: number; y: number }
export const nodeSize = { width: 180, height: 88 }
export const laneGutter = 160
export const canvasNodeKey = (category: AssetCategory, id: string) => `${category}:${id}`

export function bindingTitle(definition: Definition, index: number, labels: ReadonlyMap<string, string>) {
  const binding = definition.bindings[index]
  return (
    labels.get(binding.asset_id) ||
    `${definition.object_types[binding.object_type]?.label || binding.object_type} · ${bindingRoles[binding.role]}`
  )
}

export function deriveCanvasModel(definition: Definition, assets: EnterpriseOntologyAssetView[] = []): CanvasModel {
  const nodes: CanvasNode[] = []
  const edges: CanvasEdge[] = []
  const objectLabel = (id: string) => definition.object_types[id]?.label || id
  const addNode = (
    category: AssetCategory,
    id: string,
    lane: CanvasLaneId,
    label: string,
    detail: string,
    key = canvasNodeKey(category, id),
  ) => {
    nodes.push({
      key,
      asset: { category, id },
      lane,
      label,
      kind: assetCategories.find((item) => item.id === category)!.label,
      detail,
    })
  }
  const bindingKeys = new Map<number, string>()
  const assetLabels = new Map(assets.map((asset) => [asset.id, asset.label]))
  const documentBindings = new Map<string, string[]>()
  const occurrences = new Map<string, number>()
  definition.bindings.forEach((binding, index) => {
    if (!binding.asset_id.trim()) return
    // Binding selection uses its current array index; presentation identity survives reordering.
    const identity = JSON.stringify([binding.object_type, binding.role, binding.asset_id])
    const occurrence = occurrences.get(identity) ?? 0
    occurrences.set(identity, occurrence + 1)
    const key = `binding:${identity}:${occurrence}`
    bindingKeys.set(index, key)
    if (binding.role === 'document_evidence') {
      const source = binding.asset_id.replace(/^(?:document|doc):/, '')
      const keys = documentBindings.get(source) ?? []
      keys.push(key)
      documentBindings.set(source, keys)
    }
    addNode(
      'bindings',
      String(index),
      binding.role === 'document_evidence' ? 'evidence' : 'sources',
      bindingTitle(definition, index, assetLabels),
      `${bindingRoles[binding.role]} · ${Object.keys(binding.columns).length} 项映射`,
      key,
    )
  })
  Object.entries(definition.object_types).forEach(([id, item]) =>
    addNode(
      'object_types',
      id,
      'objects',
      item.label || id,
      `${Object.keys(item.properties).length} 个属性 · ${item.key.length} 个主键`,
    ),
  )
  Object.entries(definition.metrics ?? {}).forEach(([id, item]) =>
    addNode(
      'metrics',
      id,
      'calculations',
      item.label || id,
      `${objectLabel(item.object_type)} · ${item.aggregate}${item.unit ? ' · ' + item.unit : ''}`,
    ),
  )
  Object.entries(definition.functions ?? {}).forEach(([id, item]) =>
    addNode(
      'functions',
      id,
      'calculations',
      item.label || id,
      `依赖指标 · ${definition.metrics?.[item.metric]?.label || item.metric}`,
    ),
  )
  Object.entries(definition.rules ?? {}).forEach(([id, item]) =>
    addNode(
      'rules',
      id,
      'calculations',
      item.label || id,
      `${objectLabel(item.object_type)} · ${item.conditions.length} 个条件`,
    ),
  )
  Object.entries(definition.actions ?? {}).forEach(([id, item]) =>
    addNode(
      'actions',
      id,
      'calculations',
      item.label || id,
      `${objectLabel(item.object_type)}${item.approval_required ? ' · 需审批' : ''}`,
    ),
  )
  Object.entries(definition.action_workflows ?? {}).forEach(([id, item]) =>
    addNode('action_workflows', id, 'calculations', item.label || id, `${item.actions.length} 个执行步骤`),
  )
  Object.entries(definition.document_metadata ?? {}).forEach(([id, item]) =>
    addNode(
      'document_metadata',
      id,
      'evidence',
      item.label || id,
      `${item.method === 'manual' ? '原文补录' : '自动抽取'}${item.required ? ' · 必填' : ''}`,
    ),
  )
  Object.entries(definition.concepts ?? {}).forEach(([id, value]) => {
    // The generated schema includes unknown for patternProperties; check the actual child at this boundary.
    if (
      value &&
      typeof value === 'object' &&
      'label' in value &&
      typeof value.label === 'string' &&
      'sources' in value &&
      Array.isArray(value.sources)
    ) {
      addNode('concepts', id, 'evidence', value.label, `${value.sources.length} 份来源文档`)
    }
  })
  Object.entries(definition.document_templates ?? {}).forEach(([id, item]) =>
    addNode('document_templates', id, 'evidence', item.title, `${Object.keys(item.fields).length} 个文书字段`),
  )
  const existing = new Set(nodes.map((node) => node.key))
  const addEdge = (from: string, to: string, label: string, asset: AssetSelection) => {
    if (existing.has(from) && existing.has(to))
      edges.push({ key: `${from}>${to}:${asset.category}:${asset.id}:${label}`, from, to, label, asset })
  }
  const key = canvasNodeKey
  definition.bindings.forEach((binding, index) => {
    const from = bindingKeys.get(index)
    if (from)
      addEdge(
        from,
        key('object_types', binding.object_type),
        binding.role === 'document_evidence' ? '文档依据' : bindingRoles[binding.role],
        { category: 'bindings', id: String(index) },
      )
  })
  Object.entries(definition.relations).forEach(([id, item]) =>
    addEdge(key('object_types', item.from), key('object_types', item.to), item.label || id, {
      category: 'relations',
      id,
    }),
  )
  Object.entries(definition.metrics ?? {}).forEach(([id, item]) => {
    addEdge(key('object_types', item.object_type), key('metrics', id), '聚合', { category: 'metrics', id })
    if (item.formula)
      addEdge(key('metrics', item.formula.metric), key('metrics', id), '公式依赖', { category: 'metrics', id })
  })
  Object.entries(definition.functions ?? {}).forEach(([id, item]) =>
    addEdge(key('metrics', item.metric), key('functions', id), '计算', { category: 'functions', id }),
  )
  Object.entries(definition.rules ?? {}).forEach(([id, item]) => {
    addEdge(key('object_types', item.object_type), key('rules', id), '规则判断', { category: 'rules', id })
    item.conditions.forEach((condition) => {
      if (condition.operand === 'function' && condition.function)
        addEdge(key('functions', condition.function), key('rules', id), '条件函数', { category: 'rules', id })
    })
  })
  Object.entries(definition.actions ?? {}).forEach(([id, item]) => {
    addEdge(key('object_types', item.object_type), key('actions', id), '业务动作', { category: 'actions', id })
    item.preconditions?.forEach((rule) =>
      addEdge(key('rules', rule), key('actions', id), '前置条件', { category: 'actions', id }),
    )
  })
  Object.entries(definition.action_workflows ?? {}).forEach(([id, item]) =>
    item.actions.forEach((action, index) =>
      addEdge(key('actions', action), key('action_workflows', id), `步骤 ${index + 1}`, {
        category: 'action_workflows',
        id,
      }),
    ),
  )
  Object.entries(definition.concepts ?? {}).forEach(([id, value]) => {
    if (!value || typeof value !== 'object' || !('sources' in value) || !Array.isArray(value.sources)) return
    for (const source of value.sources) {
      if (typeof source !== 'string') continue
      for (const from of documentBindings.get(source.replace(/^(?:document|doc):/, '')) ?? [])
        addEdge(from, key('concepts', id), '概念来源', { category: 'concepts', id })
    }
  })
  Object.entries(definition.document_templates ?? {}).forEach(([id, item]) =>
    Object.values(item.fields).forEach((field) => {
      if (field.source === 'metadata' && field.metadata_field)
        addEdge(key('document_metadata', field.metadata_field), key('document_templates', id), '元数据取值', {
          category: 'document_templates',
          id,
        })
    }),
  )
  return { nodes, edges: [...new Map(edges.map((edge) => [edge.key, edge])).values()] }
}

export function layoutCanvas(
  model: CanvasModel,
  collapsed: CanvasLaneId[],
  positions: Record<string, CanvasPoint>,
  size: { width: number; height: number } = { width: 1000, height: 720 },
) {
  let top = 0
  const columnPitch = Math.max(234, Math.min(336, Math.floor((size.width - laneGutter - nodeSize.width - 40) / 2)))
  const rows = canvasLanes
    .map((lane) => ({ ...lane, members: model.nodes.filter((node) => node.lane === lane.id) }))
    .filter((lane) => lane.members.length)
  const collapsedHeight = 52
  const availableHeight = size.height - 24 - rows.filter((lane) => collapsed.includes(lane.id)).length * collapsedHeight
  const rowCount = rows.reduce(
    (sum, lane) => sum + (collapsed.includes(lane.id) ? 0 : Math.ceil(lane.members.length / 3)),
    0,
  )
  const rowPitch = Math.max(126, Math.min(164, Math.floor(availableHeight / Math.max(1, rowCount))))
  const points: Record<string, CanvasPoint> = {}
  const lanes = rows.map(({ members, ...lane }) => {
    const height = collapsed.includes(lane.id) ? collapsedHeight : Math.ceil(members.length / 3) * rowPitch
    if (!collapsed.includes(lane.id))
      members.forEach((node, index) => {
        const point = positions[node.key] ?? {
          x: laneGutter + (index % 3) * columnPitch,
          y: Math.max(24, Math.round((rowPitch - nodeSize.height) * 0.6)) + Math.floor(index / 3) * rowPitch,
        }
        points[node.key] = { x: point.x, y: top + Math.min(point.y, height - nodeSize.height - 12) }
      })
    const result = { ...lane, top, height, count: members.length }
    top += height
    return result
  })
  const width = Object.values(points).reduce(
    (right, point) => Math.max(right, point.x + nodeSize.width + 16),
    size.width - 24,
  )
  return { lanes, points, width, height: top, columnPitch, rowPitch }
}

type CanvasSize = { width: number; height: number }

export function boundViewport(view: CanvasPoint & { zoom: number }, size: CanvasSize, world: CanvasSize) {
  // Any point in the world can be centered, even at the far end of a large lane.
  const clamp = (value: number, extent: number, span: number) =>
    Math.max(Math.min(0, extent / 2 - span * view.zoom), Math.min(extent / 2, value))
  return {
    x: clamp(view.x, size.width, world.width),
    y: clamp(view.y, size.height, world.height),
    zoom: view.zoom,
  }
}

export function canvasWindow(view: CanvasPoint & { zoom: number }, size: CanvasSize, overscan: number) {
  return {
    left: -view.x / view.zoom - overscan,
    top: -view.y / view.zoom - overscan,
    right: (size.width - view.x) / view.zoom + overscan,
    bottom: (size.height - view.y) / view.zoom + overscan,
  }
}

type Layout = ReturnType<typeof layoutCanvas>
type Frame = ReturnType<typeof canvasWindow>

export function indexCanvas(model: CanvasModel, layout: Layout) {
  const bands = new Map<number, CanvasNode[]>()
  const byKey = new Map<string, CanvasNode>()
  const byAsset = new Map<string, CanvasNode>()
  const relations = new Map<string, CanvasEdge>()
  const incident = new Map<string, CanvasEdge[]>()
  for (const node of model.nodes) {
    byKey.set(node.key, node)
    byAsset.set(canvasNodeKey(node.asset.category, node.asset.id), node)
    const point = layout.points[node.key]
    if (!point) continue
    const index = Math.floor(point.y / layout.rowPitch)
    const band = bands.get(index) ?? []
    band.push(node)
    bands.set(index, band)
  }
  for (const edge of model.edges) {
    if (edge.asset.category === 'relations') relations.set(edge.asset.id, edge)
    for (const key of [edge.from, edge.to]) {
      const edges = incident.get(key) ?? []
      edges.push(edge)
      incident.set(key, edges)
    }
  }
  return { bands, byKey, byAsset, relations, incident }
}

// An edge crossing a viewport with neither endpoint in it can span thousands of rows.
// Locating a relation explicitly always keeps that edge available, even across distant lanes.
export function visibleCanvas(
  index: ReturnType<typeof indexCanvas>,
  layout: Layout,
  frame: Frame,
  selection: AssetSelection,
  movingKey?: string,
) {
  const selected = index.byAsset.get(canvasNodeKey(selection.category, selection.id))
  const nodes = new Set<CanvasNode>()
  const edges = new Set<CanvasEdge>()
  const first = Math.max(0, Math.floor((frame.top - nodeSize.height) / layout.rowPitch))
  const last = Math.floor(frame.bottom / layout.rowPitch)
  for (let row = first; row <= last; row++) {
    for (const node of index.bands.get(row) ?? []) {
      const point = layout.points[node.key]
      if (
        point.x <= frame.right &&
        point.x + nodeSize.width >= frame.left &&
        point.y <= frame.bottom &&
        point.y + nodeSize.height >= frame.top
      )
        nodes.add(node)
    }
  }
  const moving = movingKey ? index.byKey.get(movingKey) : undefined
  if (moving) nodes.add(moving)
  const chosen = selection.category === 'relations' ? index.relations.get(selection.id) : undefined
  if (chosen && layout.points[chosen.from] && layout.points[chosen.to]) edges.add(chosen)
  const edgeLimit = 240
  for (const node of nodes) {
    for (const edge of index.incident.get(node.key) ?? []) {
      if (edges.size >= edgeLimit) break
      const other = edge.from === node.key ? edge.to : edge.from
      if (!layout.points[other]) continue
      if (node === selected || node === moving || nodes.has(index.byKey.get(other)!)) edges.add(edge)
    }
  }
  if (selected && layout.points[selected.key]) nodes.add(selected)
  return { nodes: Array.from(nodes), edges: Array.from(edges), selected, limited: edges.size >= edgeLimit }
}

export function routeDependency(from: CanvasPoint, to: CanvasPoint, columnPitch: number, rowPitch: number) {
  const { width, height } = nodeSize
  const dx = to.x - from.x
  const dy = to.y - from.y
  const x1 = from.x + width / 2
  const x2 = to.x + width / 2
  const midX = (x1 + x2) / 2
  const midY = (from.y + to.y + height) / 2
  if (Math.abs(dy) < height) {
    const gap = Math.abs(dx) - width
    if (gap < 32 || Math.abs(dx) > columnPitch * 1.5) {
      // Leave the middle card and its inbound mapping clear.
      const y = Math.min(from.y, to.y) - 20
      const a = x1 + (dx < 0 ? -36 : 36)
      const b = x2 - (dx < 0 ? -36 : 36)
      return {
        path: `M${a},${from.y} Q${a},${y} ${(a * 3 + b) / 4},${y} H${(a + b * 3) / 4} Q${b},${y} ${b},${to.y}`,
        labelX: dx === 0 ? midX : midX + (Math.sign(dx) * columnPitch) / 3,
        labelY: y,
        labelWidth: 112,
      }
    }
    const a = from.x + (dx > 0 ? width : 0)
    const b = to.x + (dx > 0 ? 0 : width)
    return {
      path: `M${a},${from.y + height / 2} C${midX},${from.y + height / 2} ${midX},${to.y + height / 2} ${b},${to.y + height / 2}`,
      labelX: midX,
      labelY: midY - 13,
      labelWidth: Math.min(gap - 4, 112),
    }
  }
  const direction = Math.sign(dy)
  const y1 = from.y + (dy > 0 ? height : 0)
  const y2 = to.y + (dy > 0 ? 0 : height)
  if (Math.abs(dy) > rowPitch * 1.5) {
    // Route long dependencies in the gutter beside their target column.
    const side = Math.max(laneGutter - 28, x2 - columnPitch / 2)
    const a = y1 + direction * 16
    const b = y2 - direction * 16
    return {
      path: `M${x1},${y1} C${x1},${a} ${side},${a} ${side},${a + direction * 16} V${b - direction * 16} C${side},${b} ${x2},${b} ${x2},${y2}`,
      labelX: side,
      labelY: midY + 20,
      labelWidth: columnPitch - width - 4,
    }
  }
  return { path: `M${x1},${y1} C${x1},${midY} ${x2},${midY} ${x2},${y2}`, labelX: midX, labelY: midY, labelWidth: 104 }
}
