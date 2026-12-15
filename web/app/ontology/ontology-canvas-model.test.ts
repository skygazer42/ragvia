import { describe, expect, it } from 'vitest'
import type { EnterpriseOntologyDefinitionView as Definition } from '@/types/enterprise-ontology'
import { emptyDefinition } from './ontology-model'
import {
  boundViewport,
  canvasNodeKey,
  canvasWindow,
  deriveCanvasModel,
  indexCanvas,
  layoutCanvas,
  nodeSize,
  routeDependency,
  visibleCanvas,
} from './ontology-canvas-model'
import { canvasReducer, canvasStorageKey, defaultCanvasView, parseCanvasView } from './ontology-canvas-state'

export const canvasDefinition: Definition = {
  ...emptyDefinition(),
  ontology: 'maintenance',
  object_types: {
    equipment: { label: '设备', key: ['id'], properties: { id: 'string' } },
    order: { label: '维修工单', key: ['id'], properties: { id: 'string' } },
  },
  relations: { repairs: { label: '维修对象', from: 'order', to: 'equipment', cardinality: 'many_to_one' } },
  bindings: [
    {
      object_type: 'equipment',
      role: 'primary',
      asset_id: 'csv:long-private-id',
      identity_columns: ['id'],
      columns: { id: 'id' },
    },
    { object_type: 'equipment', role: 'document_evidence', asset_id: 'doc:manual', identity_columns: [], columns: {} },
    { object_type: 'order', role: 'primary', asset_id: '', identity_columns: [], columns: {} },
  ],
  metrics: {
    count: {
      label: '设备数',
      object_type: 'equipment',
      property: 'id',
      aggregate: 'count',
      timezone: 'UTC',
      before_observation: false,
    },
  },
  functions: {
    total: { label: '设备总数', metric: 'count', executor: 'metric', returns: 'number' },
    orphan: { metric: 'missing', executor: 'metric', returns: 'number' },
  },
  rules: {
    enough: {
      object_type: 'equipment',
      conditions: [{ property: 'id', operator: 'gt', operand: 'function', function: 'total' }],
    },
  },
  actions: {
    inspect: {
      object_type: 'equipment',
      target: 'ops',
      preconditions: ['enough'],
      parameters: {},
      approval_required: true,
    },
  },
  action_workflows: { maintenance: { actions: ['inspect'] } },
  concepts: { handbook: { label: '维修制度', description: '维修要求', sources: ['manual'] } },
  document_metadata: {
    owner: { type: 'string', method: 'extract', required: false, multiple: false, compare_across_documents: false },
  },
  document_templates: {
    report: {
      title: '维修报告',
      fields: {
        owner: { label: '负责人', source: 'metadata', metadata_field: 'owner', required: true, type: 'string' },
      },
    },
  },
}

describe('layered ontology canvas', () => {
  it('keeps a remote relation discoverable when a hub exceeds the drawing budget', () => {
    const ids = Array.from({ length: 10000 }, (_, index) => 'node_' + index)
    const model = deriveCanvasModel({
      ...emptyDefinition(),
      object_types: Object.fromEntries(ids.map((id) => [id, { key: ['id'], properties: { id: 'string' } }])),
      relations: Object.fromEntries(
        ids.slice(1).map((id) => [id, { from: ids[0], to: id, cardinality: 'one_to_many' }]),
      ),
    })
    const layout = layoutCanvas(model, [], {})
    const index = indexCanvas(model, layout)
    const frame = canvasWindow({ x: 0, y: 0, zoom: 1 }, { width: 1200, height: 600 }, layout.rowPitch)
    const hub = visibleCanvas(index, layout, frame, { category: 'object_types', id: ids[0] })
    expect(hub.limited).toBe(true)
    expect(hub.edges).toHaveLength(240)
    expect(hub.nodes.length).toBeLessThan(40)
    const last = { category: 'relations', id: 'node_9999' } as const
    const edge = index.relations.get(last.id)!
    expect(hub.edges).not.toContain(edge)
    const view = visibleCanvas(index, layout, frame, last)
    expect(view.edges).toContain(edge)
    const away = visibleCanvas(index, layout, { ...frame, top: 5000, bottom: 5400 }, last, edge.to)
    expect(away.nodes.some((node) => node.key === edge.to)).toBe(true)
    expect(away.edges).toContain(edge)
    const closed = layoutCanvas(model, ['objects'], {})
    expect(visibleCanvas(indexCanvas(model, closed), closed, frame, last).edges).toEqual([])
  })

  it('derives real assets, friendly source titles, and labelled directed dependencies only', () => {
    const before = JSON.stringify(canvasDefinition)
    const model = deriveCanvasModel(canvasDefinition)
    expect(model.nodes.filter((node) => node.asset.category === 'bindings')).toHaveLength(2)
    expect(model.nodes.find((node) => node.asset.category === 'bindings' && node.lane === 'sources')?.label).toBe(
      '设备 · 主数据',
    )
    expect(model.nodes.filter((node) => node.lane === 'evidence')).toHaveLength(4)
    expect(model.edges).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          from: 'object_types:order',
          to: 'object_types:equipment',
          label: '维修对象',
          asset: { category: 'relations', id: 'repairs' },
        }),
        expect.objectContaining({ from: 'metrics:count', to: 'functions:total', label: '计算' }),
        expect.objectContaining({ from: 'functions:total', to: 'rules:enough', label: '条件函数' }),
        expect.objectContaining({ from: 'rules:enough', to: 'actions:inspect', label: '前置条件' }),
        expect.objectContaining({ from: 'actions:inspect', to: 'action_workflows:maintenance', label: '步骤 1' }),
        expect.objectContaining({ to: 'concepts:handbook', label: '概念来源' }),
        expect.objectContaining({
          from: 'document_metadata:owner',
          to: 'document_templates:report',
          label: '元数据取值',
        }),
      ]),
    )
    expect(model.edges.some((edge) => edge.to === 'functions:orphan')).toBe(false)
    expect(JSON.stringify(canvasDefinition)).toBe(before)
    expect(deriveCanvasModel(emptyDefinition())).toEqual({ nodes: [], edges: [] })
  })

  it('keeps binding identity when reordered while selecting its current real index', () => {
    const before = deriveCanvasModel(canvasDefinition).nodes.find(
      (node) => node.asset.category === 'bindings' && node.lane === 'sources',
    )!
    const after = deriveCanvasModel({
      ...canvasDefinition,
      bindings: [...canvasDefinition.bindings].reverse(),
    }).nodes.find((node) => node.key === before.key)!
    expect(after.asset.id).toBe('2')
    expect(after.label).toBe(before.label)
  })

  it('only draws active function operands as rule dependencies', () => {
    const model = deriveCanvasModel({
      ...canvasDefinition,
      rules: {
        literal: {
          object_type: 'equipment',
          conditions: [{ property: 'id', operator: 'eq', operand: 'literal', value: 'one', function: 'total' }],
        },
      },
    })
    expect(model.edges.some((edge) => edge.from === 'functions:total' && edge.to === 'rules:literal')).toBe(false)
  })

  it('collapses without losing membership and restores moved nodes without touching semantics', () => {
    const definition = structuredClone(canvasDefinition)
    const model = deriveCanvasModel(definition)
    const initial = { view: defaultCanvasView(), history: [], restored: true }
    const key = canvasNodeKey('object_types', 'equipment')
    const moved = canvasReducer(initial, { type: 'move', key, point: { x: 300, y: 48 } })
    const collapsed = canvasReducer(moved, { type: 'collapse', lane: 'objects' })
    expect(layoutCanvas(model, collapsed.view.collapsed, collapsed.view.positions).points[key]).toBeUndefined()
    const revealed = canvasReducer(collapsed, { type: 'reveal', lane: 'objects' })
    expect(layoutCanvas(model, revealed.view.collapsed, revealed.view.positions).points[key].x).toBe(300)
    expect(canvasReducer(revealed, { type: 'undo' }).view.positions).toEqual({})
    expect(definition).toEqual(canvasDefinition)
  })

  it.each([848, 1008])(
    'keeps dependency labels clear of the middle object and crossing calculation in %ipx',
    (width) => {
      const model = deriveCanvasModel({
        ...canvasDefinition,
        object_types: {
          ...canvasDefinition.object_types,
          line: { label: '产线', key: ['id'], properties: { id: 'string' } },
        },
      })
      const { points, columnPitch, rowPitch } = layoutCanvas(model, ['evidence'], {}, { width, height: 655 })
      const [first, middle, last] = ['equipment', 'order', 'line'].map(
        (id) => points[canvasNodeKey('object_types', id)],
      )
      expect(last.x + nodeSize.width).toBeLessThan(width)
      const relation = routeDependency(first, last, columnPitch, rowPitch)
      expect(relation.labelY + 12).toBeLessThanOrEqual(middle.y)
      const above = { x: first.x, y: first.y - rowPitch }
      const below = { x: last.x, y: last.y + rowPitch }
      const rule = routeDependency(above, below, columnPitch, rowPitch)
      const calculation = routeDependency(middle, last, columnPitch, rowPitch)
      expect(rule.labelX).toBeGreaterThan(middle.x + nodeSize.width)
      expect(rule.labelX).toBeLessThan(last.x)
      expect(Math.abs(rule.labelY - calculation.labelY)).toBeGreaterThanOrEqual(24)
    },
  )

  it.each([0.3, 1, 1.6])('can center, move and restore the last of 1,000 objects at zoom %s', (zoom) => {
    const model = deriveCanvasModel({
      ...emptyDefinition(),
      object_types: Object.fromEntries(
        Array.from({ length: 1000 }, (_, i) => [`asset_${i}`, canvasDefinition.object_types.equipment]),
      ),
    })
    const size = { width: 1008, height: 755 }
    const key = canvasNodeKey('object_types', 'asset_999')
    const layout = layoutCanvas(model, [], {}, size)
    const tail = layout.points[key]
    const viewport = boundViewport(
      {
        x: size.width / 2 - (tail.x + nodeSize.width / 2) * zoom,
        y: size.height / 2 - (tail.y + nodeSize.height / 2) * zoom,
        zoom,
      },
      size,
      layout,
    )
    const moved = { x: tail.x + 36, y: tail.y }
    const stored = parseCanvasView(JSON.stringify({ ...defaultCanvasView(), viewport, positions: { [key]: moved } }))
    const restored = layoutCanvas(model, stored.collapsed, stored.positions, size).points[key]
    expect(restored).toEqual(moved)
    expect((restored.y + nodeSize.height / 2) * stored.viewport.zoom + stored.viewport.y).toBeCloseTo(size.height / 2)
    const frame = canvasWindow(stored.viewport, size, layout.rowPitch)
    expect(frame.top).toBeGreaterThan(layout.points[canvasNodeKey('object_types', 'asset_0')].y)
    expect(frame.bottom).toBeGreaterThan(restored.y + nodeSize.height)
  })

  it('keeps long names intact and rejects foreign, invalid or excessive persisted state at the boundary', () => {
    const long = '很长的业务对象名称'.repeat(40)
    const model = deriveCanvasModel({
      ...canvasDefinition,
      object_types: { equipment: { ...canvasDefinition.object_types.equipment, label: long } },
    })
    expect(model.nodes.find((node) => node.key === 'object_types:equipment')?.label).toBe(long)
    const view = defaultCanvasView()
    expect(parseCanvasView(JSON.stringify(view))).toEqual(view)
    for (const value of [
      'no-json',
      JSON.stringify({ ...view, viewport: { x: 0, y: 0, zoom: 100 } }),
      JSON.stringify({ ...view, definition: canvasDefinition }),
      JSON.stringify({ ...view, positions: { invalid: { x: 200, y: -1 } } }),
    ])
      expect(parseCanvasView(value)).toEqual(defaultCanvasView())
    expect(canvasStorageKey('alice', 'one')).not.toBe(canvasStorageKey('bob', 'one'))
    expect(canvasStorageKey('alice', 'one')).not.toBe(canvasStorageKey('alice', 'two'))
  })
})
