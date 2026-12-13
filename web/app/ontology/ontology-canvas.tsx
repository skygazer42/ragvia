'use client'

import {
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type Dispatch,
  type PointerEvent,
  type KeyboardEvent,
} from 'react'
import {
  Box,
  Database,
  BarChart3,
  RuleSet,
  Braces,
  Zap,
  Workflow,
  KnowledgeBase,
  ClipboardList,
  Document,
  ChevronDown,
  Minus,
  Plus,
  RotateCcw,
  Maximize2,
} from '@/components/icons'
import { Button } from '@/components/ui/button'
import {
  boundViewport,
  canvasWindow,
  layoutCanvas,
  laneGutter,
  routeDependency,
  nodeSize,
  type AssetSelection,
  type CanvasModel,
  type CanvasNode,
  type CanvasPoint,
} from './ontology-canvas-model'
import type { CanvasAction, CanvasState } from './ontology-canvas-state'
import styles from './ontology-canvas.module.css'

const icons = {
  object_types: Box,
  bindings: Database,
  metrics: BarChart3,
  rules: RuleSet,
  functions: Braces,
  actions: Zap,
  action_workflows: Workflow,
  concepts: KnowledgeBase,
  document_metadata: ClipboardList,
  document_templates: Document,
  relations: Workflow,
}
type Gesture = { pointerId: number; start: CanvasPoint; moved: boolean } & (
  | { kind: 'node'; node: CanvasNode; origin: CanvasPoint; point: CanvasPoint }
  | { kind: 'pan'; origin: CanvasPoint; point: CanvasPoint }
)

export function OntologyCanvas({
  model,
  state,
  dispatch,
  selection,
  onEdit,
  locate = null,
  status,
}: {
  model: CanvasModel
  state: CanvasState
  dispatch: Dispatch<CanvasAction>
  selection: AssetSelection
  onEdit: (selection: AssetSelection) => void
  locate?: AssetSelection | null
  status: string
}) {
  const surface = useRef<HTMLDivElement>(null)
  const gesture = useRef<Gesture | null>(null)
  const suppressClick = useRef('')
  const [moving, setMoving] = useState<{ key: string; point: CanvasPoint } | null>(null)
  const [panning, setPanning] = useState<CanvasPoint | null>(null)
  const markerId = useId().replace(/:/g, '')
  const { view } = state
  const [size, setSize] = useState({ width: 1000, height: 720 })
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setSize({ width, height })
    })
    observer.observe(surface.current!)
    return () => observer.disconnect()
  }, [])
  const layout = useMemo(() => {
    const positions = moving ? { ...view.positions, [moving.key]: moving.point } : view.positions
    return layoutCanvas(model, view.collapsed, positions, size)
  }, [model, view.collapsed, view.positions, moving, size])
  const labels = useMemo(() => new Map(model.nodes.map((node) => [node.key, node.label])), [model.nodes])
  const viewport = boundViewport({ ...view.viewport, ...panning }, size, layout)
  const frame = canvasWindow(viewport, size, layout.rowPitch)
  const inFrame = (point: CanvasPoint) =>
    point.x <= frame.right &&
    point.x + nodeSize.width >= frame.left &&
    point.y <= frame.bottom &&
    point.y + nodeSize.height >= frame.top
  const selectedNode = model.nodes.find(
    (node) => node.asset.category === selection.category && node.asset.id === selection.id,
  )
  const lastLocated = useRef<AssetSelection | null>(null)
  const locatedButton = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!locate || !state.restored || lastLocated.current === locate) return
    const node = model.nodes.find((node) => node.asset.category === locate.category && node.asset.id === locate.id)
    const edge = model.edges.find((edge) => edge.asset.category === locate.category && edge.asset.id === locate.id)
    const targets = node
      ? [node]
      : edge
        ? model.nodes.filter((node) => node.key === edge.from || node.key === edge.to)
        : []
    if (!targets.length) return
    const hidden = view.collapsed.filter((lane) => targets.some((target) => target.lane === lane))
    if (hidden.length) {
      hidden.forEach((lane) => dispatch({ type: 'reveal', lane }))
      return
    }
    lastLocated.current = locate
    const points = targets.map((node) => layout.points[node.key])
    const point = {
      x: points.reduce((total, point) => total + point.x, 0) / points.length + nodeSize.width / 2,
      y: points.reduce((total, point) => total + point.y, 0) / points.length + nodeSize.height / 2,
    }
    const rect = surface.current!.getBoundingClientRect()
    dispatch({
      type: 'viewport',
      viewport: boundViewport(
        {
          x: rect.width / 2 - point.x * view.viewport.zoom,
          y: rect.height / 2 - point.y * view.viewport.zoom,
          zoom: view.viewport.zoom,
        },
        rect,
        layout,
      ),
    })
    locatedButton.current?.focus({ preventScroll: true })
  }, [locate, model, state.restored, view.collapsed, layout, view.viewport.zoom, dispatch])

  function bounded(node: CanvasNode, point: CanvasPoint) {
    const lane = layout.lanes.find((lane) => lane.id === node.lane)!
    return {
      x: Math.max(laneGutter, Math.min(6000, point.x)),
      y: Math.max(24, Math.min(lane.height - nodeSize.height - 12, point.y)),
    }
  }
  function begin(event: PointerEvent<HTMLDivElement>) {
    if (
      event.button !== 0 ||
      (event.target instanceof Element && event.target.closest('button, [data-canvas-control]'))
    )
      return
    event.currentTarget.setPointerCapture(event.pointerId)
    gesture.current = {
      kind: 'pan',
      pointerId: event.pointerId,
      start: { x: event.clientX, y: event.clientY },
      moved: false,
      origin: viewport,
      point: viewport,
    }
  }
  function move(event: PointerEvent<HTMLDivElement>) {
    const current = gesture.current
    if (!current || current.pointerId !== event.pointerId) return
    const dx = event.clientX - current.start.x
    const dy = event.clientY - current.start.y
    current.moved ||= Math.hypot(dx, dy) > 5
    if (!current.moved) return
    if (current.kind === 'node') {
      current.point = bounded(current.node, {
        x: current.origin.x + dx / viewport.zoom,
        y: current.origin.y + dy / viewport.zoom,
      })
      setMoving({ key: current.node.key, point: current.point })
    } else {
      current.point = boundViewport(
        {
          x: current.origin.x + dx,
          y: current.origin.y + dy,
          zoom: viewport.zoom,
        },
        size,
        layout,
      )
      setPanning(current.point)
    }
  }
  function end(event: PointerEvent<HTMLDivElement>, canceled = false) {
    const current = gesture.current
    if (!current || current.pointerId !== event.pointerId) return
    if (current.moved && current.kind === 'node') {
      suppressClick.current = current.node.key
      if (!canceled) dispatch({ type: 'move', key: current.node.key, point: current.point })
    }
    if (current.moved && current.kind === 'pan' && !canceled)
      dispatch({ type: 'viewport', viewport: { ...view.viewport, ...current.point } })
    gesture.current = null
    setMoving(null)
    setPanning(null)
  }
  function zoom(next: number) {
    const rect = surface.current!.getBoundingClientRect()
    const value = Math.max(0.3, Math.min(1.6, next))
    const ratio = value / view.viewport.zoom
    dispatch({
      type: 'viewport',
      viewport: boundViewport(
        {
          x: rect.width / 2 - (rect.width / 2 - viewport.x) * ratio,
          y: rect.height / 2 - (rect.height / 2 - viewport.y) * ratio,
          zoom: value,
        },
        rect,
        layout,
      ),
    })
  }
  function fit() {
    const rect = surface.current!.getBoundingClientRect()
    const zoom = Math.max(
      0.3,
      Math.min(1, (rect.width - 24) / layout.width, (rect.height - 24) / Math.max(layout.height, 132)),
    )
    dispatch({ type: 'viewport', viewport: { x: 12, y: 12, zoom } })
  }
  function nodeKey(event: KeyboardEvent<HTMLButtonElement>, node: CanvasNode, point: CanvasPoint) {
    const step = event.shiftKey ? 40 : 12
    const direction = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[
      event.key
    ]
    if (!direction) return
    event.preventDefault()
    const lane = layout.lanes.find((lane) => lane.id === node.lane)!
    dispatch({
      type: 'move',
      key: node.key,
      point: bounded(node, { x: point.x + direction[0], y: point.y - lane.top + direction[1] }),
    })
  }

  return (
    <>
      <div
        className={styles.canvas}
        ref={surface}
        role="region"
        aria-label="可拖拽本体分层画布"
        tabIndex={0}
        onPointerDown={begin}
        onPointerMove={move}
        onPointerUp={(event) => end(event)}
        onPointerCancel={(event) => end(event, true)}
        onKeyDown={(event) => {
          if (
            event.target instanceof Element &&
            !event.target.closest('[data-canvas-node]') &&
            event.target !== event.currentTarget
          )
            return
          if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z') {
            event.preventDefault()
            dispatch({ type: 'undo' })
          }
        }}
      >
        <div
          className={styles.world}
          style={{
            width: layout.width,
            height: layout.height,
            transform: `translate(${viewport.x}px, ${viewport.y}px) scale(${viewport.zoom})`,
          }}
        >
          {layout.lanes.map((lane) => (
            <section
              className={styles.lane}
              key={lane.id}
              style={{ top: lane.top, height: lane.height }}
              aria-label={lane.label}
            >
              <button
                className={styles.laneHeading}
                aria-expanded={!view.collapsed.includes(lane.id)}
                onClick={() => dispatch({ type: 'collapse', lane: lane.id })}
              >
                <ChevronDown aria-hidden="true" />
                <span>
                  {lane.label}
                  <small>
                    {lane.detail} · {lane.count}
                  </small>
                </span>
              </button>
              {view.collapsed.includes(lane.id) && (
                <span className={styles.laneSummary}>已收起 · {lane.count} 项资产</span>
              )}
            </section>
          ))}
          <svg className={styles.edges} width={layout.width} height={layout.height} aria-label="资产依赖关系">
            <defs>
              <marker
                id={markerId}
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 1 1 L 9 5 L 1 9" fill="none" stroke="currentColor" strokeWidth="1.3" />
              </marker>
            </defs>
            {model.edges.map((edge) => {
              const from = layout.points[edge.from]
              const to = layout.points[edge.to]
              if (!from || !to) return null
              if (Math.max(from.y, to.y) + nodeSize.height < frame.top || Math.min(from.y, to.y) > frame.bottom)
                return null
              const { path, labelX, labelY, labelWidth } = routeDependency(
                from,
                to,
                layout.columnPitch,
                layout.rowPitch,
              )
              const wrap = labelWidth < 88 && edge.label.length > 4
              const height = wrap ? 36 : 24
              const selected = edge.asset.category === selection.category && edge.asset.id === selection.id
              const related = selected || selectedNode?.key === edge.from || selectedNode?.key === edge.to
              return (
                <g key={edge.key} data-selected={related} className={styles.edge}>
                  <title>{`${labels.get(edge.from)} → ${labels.get(edge.to)} · ${edge.label}`}</title>
                  <path d={path} markerEnd={`url(#${markerId})`} />
                  <foreignObject x={labelX - labelWidth / 2} y={labelY - height / 2} width={labelWidth} height={height}>
                    <button
                      className={styles.edgeLabel}
                      data-wrap={wrap}
                      title={`${labels.get(edge.from)} → ${labels.get(edge.to)} · ${edge.label}`}
                      aria-label={`编辑依赖：${edge.label}`}
                      onClick={() => onEdit(edge.asset)}
                    >
                      {edge.label}
                    </button>
                  </foreignObject>
                </g>
              )
            })}
          </svg>
          {model.nodes.map((node) => {
            const point = layout.points[node.key]
            if (!point) return null
            if (
              !inFrame(point) &&
              node.key !== selectedNode?.key &&
              node.key !== moving?.key &&
              !(locate?.category === node.asset.category && locate.id === node.asset.id)
            )
              return null
            const Icon = icons[node.asset.category]
            return (
              <button
                key={node.key}
                ref={
                  locate?.category === node.asset.category && locate.id === node.asset.id ? locatedButton : undefined
                }
                data-canvas-node={node.key}
                data-asset={node.asset.category}
                data-selected={selectedNode?.key === node.key}
                data-moving={moving?.key === node.key}
                className={styles.node}
                style={{ left: point.x, top: point.y, ...nodeSize }}
                aria-label={`${node.label} · ${node.kind}，打开编辑`}
                aria-describedby={`${markerId}-help`}
                title={node.label}
                onPointerDown={(event) => {
                  if (event.button !== 0) return
                  suppressClick.current = ''
                  event.currentTarget.setPointerCapture(event.pointerId)
                  const lane = layout.lanes.find((lane) => lane.id === node.lane)!
                  const origin = { x: point.x, y: point.y - lane.top }
                  gesture.current = {
                    kind: 'node',
                    node,
                    pointerId: event.pointerId,
                    start: { x: event.clientX, y: event.clientY },
                    moved: false,
                    origin,
                    point: origin,
                  }
                }}
                onKeyDown={(event) => nodeKey(event, node, point)}
                onClick={(event) => {
                  if (suppressClick.current === node.key && event.detail !== 0) {
                    suppressClick.current = ''
                    return
                  }
                  onEdit(node.asset)
                }}
              >
                <span className={styles.nodeMain}>
                  <span className={styles.nodeIcon}>
                    <Icon appearance="color" aria-hidden="true" />
                  </span>
                  <span className={styles.nodeIdentity}>
                    <strong>{node.label}</strong>
                    <small>{node.kind}</small>
                  </span>
                </span>
                <span className={styles.nodeDetail}>{node.detail}</span>
              </button>
            )
          })}
        </div>
        {!model.nodes.length && (
          <div className={styles.empty}>
            <Box appearance="color" aria-hidden="true" />
            <h2>从第一个业务对象开始</h2>
            <p>新建对象，或通过「导入与生成」带入已有定义。</p>
          </div>
        )}
      </div>
      <div className={styles.canvasBottom}>
        <span className={styles.status}>{status}</span>
        <span className="sr-only" id={`${markerId}-help`}>
          拖动节点调整位置 · 空白处平移 · 方向键微调
        </span>
        <div className={styles.zoomTools} aria-label="画布视图工具">
          <Button
            variant="ghost"
            size="iconSm"
            aria-label="撤销节点移动"
            title="撤销节点移动 · Ctrl/⌘ Z"
            disabled={!state.history.length}
            onClick={() => dispatch({ type: 'undo' })}
          >
            <RotateCcw aria-hidden="true" />
          </Button>
          <Button
            variant="ghost"
            size="iconSm"
            aria-label="缩小画布"
            title="缩小画布"
            disabled={view.viewport.zoom <= 0.3}
            onClick={() => zoom(view.viewport.zoom - 0.1)}
          >
            <Minus aria-hidden="true" />
          </Button>
          <output aria-label="画布缩放比例">{Math.round(view.viewport.zoom * 100)}%</output>
          <Button
            variant="ghost"
            size="iconSm"
            aria-label="放大画布"
            title="放大画布"
            disabled={view.viewport.zoom >= 1.6}
            onClick={() => zoom(view.viewport.zoom + 0.1)}
          >
            <Plus aria-hidden="true" />
          </Button>
          <Button variant="ghost" size="iconSm" aria-label="适应画布" title="适应画布" onClick={fit}>
            <Maximize2 aria-hidden="true" />
          </Button>
        </div>
      </div>
    </>
  )
}
