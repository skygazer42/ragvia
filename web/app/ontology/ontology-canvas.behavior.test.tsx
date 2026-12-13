// @vitest-environment happy-dom

import { StrictMode, act, useEffect, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import type { EnterpriseOntologyDefinitionView as Definition } from '@/types/enterprise-ontology'
import { emptyDefinition } from './ontology-model'
import { OntologyModeling } from './ontology-modeling'
import { useOntologyWorkspace, type OntologyController } from './use-ontology-workspace'

const api = vi.hoisted(() => ({
  listWorkspaces: vi.fn(),
  listVersions: vi.fn(),
  listAssets: vi.fn(),
  validateDefinition: vi.fn(),
  previewBindings: vi.fn(),
  listFunctionCandidates: vi.fn(),
  updateDraft: vi.fn(),
  publishVersion: vi.fn(),
}))
vi.mock('@/lib/api/enterprise-ontology', () => ({ enterpriseOntologyApi: api }))
vi.mock('@/lib/api/datasets', () => ({ datasetApi: { listAll: async () => [] } }))
vi.mock('@/i18n/navigation', () => ({
  Link: ({ href, children }: { href: string; children: ReactNode }) => <a href={href}>{children}</a>,
}))

const definition: Definition = {
  ...emptyDefinition(),
  ontology: 'equipment',
  object_types: { equipment: { label: '设备', key: ['id'], properties: { id: 'string', status: 'string' } } },
  bindings: [
    {
      object_type: 'equipment',
      role: 'primary',
      asset_id: 'csv:private-id',
      identity_columns: ['id'],
      columns: { id: 'id' },
    },
    {
      object_type: 'equipment',
      role: 'document_evidence',
      asset_id: 'doc:private-document',
      identity_columns: [],
      columns: {},
    },
  ],
  metrics: {
    count: {
      label: '设备计数',
      object_type: 'equipment',
      property: 'id',
      aggregate: 'count',
      timezone: 'UTC',
      before_observation: false,
    },
  },
  functions: { total: { label: '设备总数', metric: 'count', executor: 'metric', returns: 'number' } },
}
let container: HTMLDivElement
let root: ReturnType<typeof createRoot>
let client: QueryClient
let c: OntologyController

function Harness() {
  const controller = useOntologyWorkspace('account-a')
  useEffect(() => {
    c = controller
  }, [controller])
  return <OntologyModeling controller={controller} />
}
function button(label: string, scope: ParentNode = document) {
  const value = [...scope.querySelectorAll<HTMLButtonElement>('button')].find(
    (item) => item.textContent === label || item.getAttribute('aria-label') === label,
  )
  expect(value, `button: ${label}`).toBeDefined()
  return value!
}
async function click(label: string, scope: ParentNode = document) {
  await act(async () => button(label, scope).click())
}
function fill(input: HTMLInputElement | HTMLTextAreaElement, value: string) {
  act(() => {
    Object.getOwnPropertyDescriptor(
      input instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype,
      'value',
    )!.set!.call(input, value)
    input.dispatchEvent(new Event('input', { bubbles: true }))
  })
}
function dialog() {
  return document.querySelector<HTMLElement>('[role="dialog"]')!
}
function node() {
  return container.querySelector<HTMLButtonElement>('[data-canvas-node="object_types:equipment"]')!
}
async function openObject() {
  await act(async () => node().click())
  return dialog()
}
async function render() {
  await act(async () =>
    root.render(
      <StrictMode>
        <QueryClientProvider client={client}>
          <Harness />
        </QueryClientProvider>
      </StrictMode>,
    ),
  )
  await act(async () => {
    await vi.waitFor(() => expect(c.workspace?.id).toBe('workspace-a'))
  })
}

beforeEach(() => {
  vi.resetAllMocks()
  window.localStorage.clear()
  ;(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  vi.spyOn(HTMLElement.prototype, 'setPointerCapture').mockImplementation(() => {})
  api.listWorkspaces.mockResolvedValue([
    { id: 'workspace-a', code: definition.ontology, draft: structuredClone(definition), draft_revision: 1 },
    {
      id: 'workspace-b',
      code: 'other',
      draft: {
        ...emptyDefinition(),
        ontology: 'other',
        object_types: { other: { key: ['id'], properties: { id: 'string' } } },
      },
      draft_revision: 3,
    },
  ])
  api.listVersions.mockResolvedValue([])
  api.listAssets.mockResolvedValue([])
  api.previewBindings.mockResolvedValue([])
  api.listFunctionCandidates.mockResolvedValue([])
  api.validateDefinition.mockImplementation(async ({ content }: { content: string }) => JSON.parse(content))
  container = document.createElement('div')
  document.body.append(container)
  root = createRoot(container)
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
})
afterEach(() => {
  act(() => root.unmount())
  container.remove()
  client.clear()
  vi.restoreAllMocks()
})

it('shows the real layered canvas without permanent forms and keeps collapsed assets and categories reachable', async () => {
  await render()
  expect(container.querySelector('textarea')).toBeNull()
  expect(container.querySelector('[aria-label="属性与就绪度检查"]')).toBeNull()
  expect(container.textContent).not.toContain('前往配置')
  expect(container.textContent).not.toContain('csv:private-id')
  const evidence = container.querySelector('[aria-label="知识与依据"]')!
  expect(evidence.querySelector('button')?.getAttribute('aria-expanded')).toBe('false')
  expect(container.querySelector('[data-canvas-node^="binding:"]')?.textContent).toContain('设备 · 主数据')
  await act(async () => evidence.querySelector('button')!.click())
  expect(container.querySelectorAll('[data-canvas-node^="binding:"]')).toHaveLength(2)
  await click('收起资产目录', container.querySelector('[aria-label="资产目录"]')!)
  expect(container.querySelector('[aria-label="资产目录"]')?.hasAttribute('hidden')).toBe(true)
  await click('展开资产目录')
  expect(container.querySelectorAll('nav[aria-label="本体资产类型"] button[data-asset]')).toHaveLength(11)
  await click('数据绑定')
  fill(container.querySelector<HTMLInputElement>('input[aria-label="搜索资产名称或标识"]')!, 'csv:private-id')
  expect(container.querySelectorAll('nav[aria-label="本体资产类型"] ul button')).toHaveLength(1)
  expect(container.querySelector('nav[aria-label="本体资产类型"] ul button')?.textContent).toBe('设备 · 主数据')
  fill(container.querySelector<HTMLInputElement>('input[aria-label="搜索资产名称或标识"]')!, '')
  await click('函数')
  await click('设备总数', container.querySelector('[aria-label="资产目录"]')!)
  expect(container.querySelector('[data-canvas-node="functions:total"]')?.getAttribute('data-selected')).toBe('true')
})

it('focuses a directory result after opening its collapsed lane', async () => {
  await render()
  await click('数据绑定')
  const directory = container.querySelector('nav[aria-label="本体资产类型"]')!
  const evidence = directory.querySelectorAll<HTMLButtonElement>('ul button')[1]
  await act(async () => evidence.click())
  const focused = document.activeElement
  expect(focused?.getAttribute('data-asset')).toBe('bindings')
  expect(focused?.textContent).toContain('文档证据')
})

it('moves with keyboard and pointer, undoes presentation changes and suppresses edit after a drag', async () => {
  await render()
  const before = c.definition
  const left = node().style.left
  act(() => node().dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true })))
  expect(node().style.left).not.toBe(left)
  expect(c.definition).toBe(before)
  expect(c.dirty).toBe(false)
  await click('撤销节点移动')
  expect(node().style.left).toBe(left)
  const surface = container.querySelector<HTMLElement>('[aria-label="可拖拽本体分层画布"]')!
  vi.spyOn(surface, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 960, 600))
  await click('放大画布')
  expect(container.querySelector('output')?.textContent).toBe('110%')
  await click('适应画布')
  expect(container.querySelector('output')?.textContent).not.toBe('110%')
  const world = surface.querySelector<HTMLDivElement>('div')!
  const transform = world.style.transform
  act(() =>
    surface.dispatchEvent(
      new PointerEvent('pointerdown', { pointerId: 2, button: 0, clientX: 500, clientY: 250, bubbles: true }),
    ),
  )
  act(() =>
    surface.dispatchEvent(new PointerEvent('pointermove', { pointerId: 2, clientX: 540, clientY: 280, bubbles: true })),
  )
  act(() =>
    surface.dispatchEvent(new PointerEvent('pointerup', { pointerId: 2, clientX: 540, clientY: 280, bubbles: true })),
  )
  expect(world.style.transform).not.toBe(transform)
  expect(c.definition).toBe(before)
  const target = node()
  act(() =>
    target.dispatchEvent(
      new PointerEvent('pointerdown', { pointerId: 1, button: 0, clientX: 200, clientY: 250, bubbles: true }),
    ),
  )
  act(() =>
    target.dispatchEvent(new PointerEvent('pointermove', { pointerId: 1, clientX: 300, clientY: 260, bubbles: true })),
  )
  act(() =>
    target.dispatchEvent(new PointerEvent('pointerup', { pointerId: 1, clientX: 300, clientY: 260, bubbles: true })),
  )
  act(() => target.dispatchEvent(new MouseEvent('click', { detail: 1, bubbles: true })))
  expect(dialog()).toBeNull()
  expect(c.definition).toBe(before)
  expect(node().style.left).not.toBe(left)
  await act(async () => node().click())
  expect(dialog()?.textContent).toContain('属性与主键')
})

it('restores view preferences only in their account/workspace scope and preserves directory search when collapsed', async () => {
  await render()
  fill(container.querySelector<HTMLInputElement>('input[aria-label="搜索资产名称或标识"]')!, '设备')
  act(() => node().dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true })))
  const left = node().style.left
  await click('收起资产目录', container.querySelector('[aria-label="资产目录"]')!)
  await click('展开资产目录')
  expect(container.querySelector<HTMLInputElement>('input[aria-label="搜索资产名称或标识"]')?.value).toBe('设备')
  await click('收起资产目录', container.querySelector('[aria-label="资产目录"]')!)
  act(() => c.openWorkspace('workspace-b'))
  expect(container.querySelector('[aria-label="资产目录"]')?.hasAttribute('hidden')).toBe(false)
  act(() => c.openWorkspace('workspace-a'))
  expect(container.querySelector('[aria-label="资产目录"]')?.hasAttribute('hidden')).toBe(true)
  expect(node().style.left).toBe(left)
  expect(c.definition).toEqual(definition)
  const stored = Object.values(window.localStorage).find(
    (value) => typeof value === 'string' && value.includes('object_types:equipment'),
  )
  expect(stored).not.toContain('private-id')
  expect(stored).not.toContain('"definition"')
})

it('cancels local edits and explicitly applies validated edits to the unsaved workbench draft only', async () => {
  await render()
  const before = c.definition
  let editor = await openObject()
  fill(editor.querySelector<HTMLInputElement>('input')!, '本地未提交设备')
  expect(c.definition).toBe(before)
  await click('取消', editor)
  expect(c.definition).toBe(before)
  expect(c.dirty).toBe(false)
  expect(api.validateDefinition).not.toHaveBeenCalled()
  editor = await openObject()
  fill(editor.querySelector<HTMLInputElement>('input')!, '新的设备显示名')
  await click('校验并应用到草稿', editor)
  expect(dialog()).toBeNull()
  expect(c.definition.object_types.equipment.label).toBe('新的设备显示名')
  expect(c.definition.functions).toEqual(definition.functions)
  expect(c.workspace?.draft.object_types.equipment.label).toBe('设备')
  expect(c.dirty).toBe(true)
  expect(api.updateDraft).not.toHaveBeenCalled()
  expect(api.publishVersion).not.toHaveBeenCalled()
})

it('keeps invalid advanced input local and preserves an existing unapplied workbench edit when canceled', async () => {
  await render()
  act(() => c.setDefinitionText('existing global edit'))
  await click('高级定义')
  const editor = dialog()
  const input = editor.querySelector<HTMLTextAreaElement>('textarea')!
  expect(input.value).toBe('existing global edit')
  fill(input, '{ invalid local json')
  api.validateDefinition.mockRejectedValueOnce(new Error('JSON 无法解析'))
  await click('校验并应用到草稿', editor)
  expect(editor.textContent).toContain('JSON 无法解析')
  expect(input.value).toBe('{ invalid local json')
  expect(c.definition).toEqual(definition)
  expect(c.definitionText).toBe('existing global edit')
  await click('取消', editor)
  expect(c.definitionText).toBe('existing global edit')
})

it('edits the selected source and metric through current typed schemas without losing other fields', async () => {
  await render()
  const source = [...container.querySelectorAll<HTMLButtonElement>('[data-canvas-node]')].find((item) =>
    item.textContent?.includes('设备 · 主数据'),
  )!
  await act(async () => source.click())
  const editor = dialog()
  expect(editor.querySelectorAll('[aria-label^="数据绑定 "]')).toHaveLength(1)
  expect(
    [...editor.querySelectorAll<HTMLInputElement>('input')].some((input) => input.value === 'csv:private-id'),
  ).toBe(true)
  expect(
    [...editor.querySelectorAll<HTMLInputElement>('input')].some((input) => input.value === 'doc:private-document'),
  ).toBe(false)
  await click('取消', editor)
  await act(async () => container.querySelector<HTMLButtonElement>('[data-canvas-node="metrics:count"]')!.click())
  fill(dialog().querySelector<HTMLInputElement>('input')!, '设备数量')
  await click('校验并应用到草稿', dialog())
  expect(c.definition.metrics?.count).toEqual({ ...definition.metrics!.count, label: '设备数量' })
  expect(c.definition.bindings).toEqual(definition.bindings)
})

it('keeps extra table choices local, clears the old schema revision and resets membership on source change', async () => {
  const draft = structuredClone(definition)
  draft.bindings[0].asset_revision = 'previous-schema'
  api.listWorkspaces.mockResolvedValue([{ id: 'workspace-a', code: draft.ontology, draft, draft_revision: 1 }])
  api.listAssets.mockResolvedValue([
    { id: 'csv:private-id', label: '设备主表', kind: 'snapshot', columns: [] },
    { id: 'csv:next', label: '设备追加表', kind: 'snapshot', columns: [] },
    { id: 'catalog:other', label: '远程表', kind: 'mysql', columns: [] },
  ])
  await render()
  act(() => c.setAssetDatasetId('dataset-a'))
  const openSource = async () => {
    await act(async () =>
      container.querySelector<HTMLButtonElement>('[data-canvas-node][data-asset="bindings"]')!.click(),
    )
    await act(async () => vi.waitFor(() => expect(c.assets.isSuccess).toBe(true)))
    const extra = [...dialog().querySelectorAll('details')].find((item) => item.textContent?.includes('追加同结构表'))!
    expect(extra.textContent).toContain('设备追加表')
    expect(extra.textContent).not.toContain('远程表')
    return extra.querySelector<HTMLButtonElement>('[role="checkbox"]')!
  }
  let extra = await openSource()
  await act(async () => extra.click())
  await click('取消', dialog())
  expect(c.definition.bindings[0]).toEqual(draft.bindings[0])
  extra = await openSource()
  await act(async () => extra.click())
  await click('校验并应用到草稿', dialog())
  expect(c.definition.bindings[0]).toMatchObject({ additional_asset_ids: ['csv:next'], asset_revision: null })
  expect(c.workspace?.draft.bindings[0].asset_revision).toBe('previous-schema')
  await openSource()
  const sourceId = [...dialog().querySelectorAll('input')].find((item) => item.value === 'csv:private-id')!
  fill(sourceId, 'csv:replacement')
  await click('校验并应用到草稿', dialog())
  expect(c.definition.bindings[0].additional_asset_ids).toEqual([])
})

it('rejects stale selection and draft responses, and aborts validation on workspace change', async () => {
  await render()
  await openObject()
  act(() => c.chooseAsset('metrics', 'count'))
  expect(dialog().textContent).toContain('草稿已变化')
  expect(button('校验并应用到草稿', dialog()).disabled).toBe(true)
  await click('取消', dialog())
  act(() => c.chooseAsset('object_types', 'equipment'))
  let finish!: (value: Definition) => void
  api.validateDefinition.mockImplementationOnce(
    () =>
      new Promise<Definition>((resolve) => {
        finish = resolve
      }),
  )
  const editor = await openObject()
  fill(editor.querySelector<HTMLInputElement>('input')!, '过期修改')
  await click('校验并应用到草稿', editor)
  act(() => c.mutate({ ...c.definition, ontology: 'newer-local-draft' }))
  await act(async () => finish({ ...definition, ontology: 'equipment' }))
  expect(c.definition.ontology).toBe('newer-local-draft')
  expect(dialog().textContent).toContain('局部修改未应用')
  await click('取消', dialog())
  api.validateDefinition.mockImplementationOnce(
    () =>
      new Promise<Definition>((resolve) => {
        finish = resolve
      }),
  )
  await openObject()
  await click('校验并应用到草稿', dialog())
  const options = api.validateDefinition.mock.lastCall![1]
  act(() => c.openWorkspace('workspace-b'))
  expect(options.signal.aborted).toBe(true)
  await act(async () => finish(definition))
  expect(c.workspace?.id).toBe('workspace-b')
  expect(c.definition.ontology).toBe('other')
  expect(dialog()).toBeNull()
})

it('opens the server-owned candidate workflow and keeps dirty and unapplied draft restrictions visible', async () => {
  await render()
  await click('函数候选')
  expect(dialog().textContent).toContain('关闭此窗口不会撤销已经保存的操作')
  expect(dialog().querySelector('[aria-label="指标函数候选"]')).not.toBeNull()
  expect(button('生成函数候选', dialog()).disabled).toBe(true)
  await click('关闭', dialog())
  act(() => c.mutate({ ...c.definition, ontology: 'dirty' }))
  await click('函数候选')
  expect(dialog().textContent).toContain('先保存当前本体的修改')
  await click('关闭', dialog())
  expect(c.definition.ontology).toBe('dirty')
  act(() => {
    c.mutate(definition)
    c.setDefinitionText('unapplied')
  })
  await click('函数候选')
  expect(dialog().textContent).toContain('先保存当前本体的修改')
})
