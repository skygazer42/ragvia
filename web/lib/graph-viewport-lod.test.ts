import { describe, expect, it } from 'vitest'

import { buildGraphViewportLod, buildNodeDegrees } from './graph-viewport-lod'

const viewport = { minX: 0, minY: 0, maxX: 20, maxY: 20 }
const params = { viewport, globalScale: 1, largeGraphNodeThreshold: 1, overscanRatio: 0 }

describe('graph viewport', () => {
  it('tracks moving nodes, including boundaries, without stale positions after a simulation step', () => {
    const nodes = [
      { id: 'a', x: 0, y: 20 },
      { id: 'b', x: 21, y: 19 },
      { id: 'c', x: NaN, y: 9 },
    ]
    const links = [{ source: nodes[0], target: nodes[1], index: 42 }]
    const args = { ...params, nodes, links }
    expect(buildGraphViewportLod(args)).toMatchObject({
      tier: 'balanced',
      visibleNodeIds: new Set(['a']),
      visibleLinkIds: new Set(),
      hiddenNodeCount: 2,
      hiddenLinkCount: 1,
    })
    nodes[1].x = 20
    expect(buildGraphViewportLod(args).visibleLinkIds).toEqual(new Set(['link-42']))
  })

  it('limits the overview by degree, breaks ties by ID, and retains out-of-view pins and their links', () => {
    const nodes = ['z', 'b', 'a', 'd'].map((id, x) => ({ id, x, y: x === 3 ? 30 : 0 }))
    const links = [
      { source: 'z', target: 'a' },
      { source: 'z', target: nodes[1] },
      { source: 'd', target: 'z', id: 0 },
    ]
    const args = { ...params, nodes, links, globalScale: 0.25, maxOverviewNodes: 2, selectedNodeIds: new Set(['d']) }
    const result = buildGraphViewportLod({ ...args, nodeDegrees: buildNodeDegrees(links) })
    expect(result).toEqual(buildGraphViewportLod(args))
    expect(result).toEqual({
      tier: 'overview',
      visibleNodeIds: new Set(['z', 'a', 'd']),
      visibleLinkIds: new Set(['link-0', '0']),
      hiddenNodeCount: 1,
      hiddenLinkCount: 1,
    })
  })

  it('keeps all nodes in detail mode on a small graph, even before coordinates are available', () => {
    const result = buildGraphViewportLod({ ...params, nodes: [{ id: 0 }], links: [{ source: 0, target: 0 }] })
    expect(result.visibleNodeIds).toEqual(new Set(['0']))
    expect(result.visibleLinkIds).toEqual(new Set(['link-0']))
  })
})
