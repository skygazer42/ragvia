// @vitest-environment happy-dom

import { StrictMode, act } from 'react'
import { createRoot } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { OntologyFunctionCandidates, type CandidateController } from './ontology-function-candidates'
import { emptyDefinition } from './ontology-model'
import type { EnterpriseOntologyFunctionCandidate as Candidate } from '@/types/enterprise-ontology'

const api = vi.hoisted(() => ({
  listFunctionCandidates: vi.fn(),
  generateFunctionCandidate: vi.fn(),
  updateFunctionCandidate: vi.fn(),
  testFunctionCandidate: vi.fn(),
  reviewApplyFunctionCandidate: vi.fn(),
}))
vi.mock('@/lib/api/enterprise-ontology', () => ({ enterpriseOntologyApi: api }))

const draft = {
  ...emptyDefinition(),
  ontology: 'orders',
  metrics: {
    count: {
      object_type: 'order',
      property: 'id',
      aggregate: 'count' as const,
      label: 'Open order count',
      timezone: 'UTC',
      before_observation: false,
    },
  },
}
const row: Candidate = {
  id: 'candidate-a',
  ontology_id: 'workspace-a',
  draft_revision: 1,
  candidate_revision: 1,
  function_id: 'count_orders',
  function: { metric: 'count', label: 'Open orders', executor: 'metric', returns: 'number' },
  explanation: 'Count authorized open orders using the declared count metric.',
  requirement: 'Count open orders',
  stale: false,
  test_run: null,
  test_run_restricted: false,
  reviewed_by: null,
  reviewed_at: null,
  applied_revision: null,
}
function withTest(passed: boolean, revision: number): Candidate {
  return {
    ...row,
    candidate_revision: revision,
    test_run: {
      dependency_digest: 'digest',
      tested_by: 'editor',
      tested_at: '2026-12-12T12:00:00Z',
      passed,
      results: [
        {
          passed,
          case: { name: '业务预期 1', query: { historical_state: false }, expected_value: '2' },
          result: {
            metric: 'count',
            value: passed ? 2 : 3,
            complete: true,
            asset_id: 'asset',
            source_updated_at: null,
            query: { historical_state: false },
          },
        },
      ],
    },
  }
}

let container: HTMLDivElement
let root: ReturnType<typeof createRoot>
let client: QueryClient
const applied = vi.fn<CandidateController['acceptCandidateDraft']>()

beforeEach(() => {
  vi.resetAllMocks()
  ;(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
  api.listFunctionCandidates.mockResolvedValue([])
  container = document.createElement('div')
  document.body.append(container)
  root = createRoot(container)
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
})
afterEach(() => {
  act(() => root.unmount())
  client.clear()
  container.remove()
})

function controller(id = 'workspace-a', revision = 1): CandidateController {
  return {
    workspace: { id, code: 'orders', draft_revision: revision, draft },
    definition: draft,
    sessionKey: 'session-a',
    dirty: false,
    unappliedDefinition: false,
    busy: '',
    edoHeaders: undefined,
    acceptCandidateDraft: applied,
    run: async (_label, task) => task(),
  }
}
async function render(c = controller(), strict = false) {
  await act(async () =>
    root.render(
      <QueryClientProvider client={client}>
        {strict ? (
          <StrictMode>
            <OntologyFunctionCandidates key={`${c.workspace?.id}:${c.workspace?.draft_revision}`} controller={c} />
          </StrictMode>
        ) : (
          <OntologyFunctionCandidates key={`${c.workspace?.id}:${c.workspace?.draft_revision}`} controller={c} />
        )}
      </QueryClientProvider>,
    ),
  )
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 10))
  })
}
function button(text: string): HTMLButtonElement {
  const found = [...container.querySelectorAll('button')].find((node) => node.textContent === text)
  if (!found) throw new Error(`Missing button ${text}`)
  return found
}
function field(label: string): HTMLInputElement | HTMLTextAreaElement {
  const aria = container.querySelector<HTMLInputElement | HTMLTextAreaElement>(`[aria-label="${label}"]`)
  if (aria) return aria
  const found = [...container.querySelectorAll('label')]
    .find((item) => item.textContent?.startsWith(label))
    ?.querySelector('input,textarea')
  if (!(found instanceof HTMLInputElement || found instanceof HTMLTextAreaElement))
    throw new Error(`Missing field ${label}`)
  return found
}
async function fill(label: string, value: string) {
  const element = field(label)
  await act(async () => {
    const setter = Object.getOwnPropertyDescriptor(
      element instanceof HTMLInputElement ? HTMLInputElement.prototype : HTMLTextAreaElement.prototype,
      'value',
    )!.set!
    setter.call(element, value)
    element.dispatchEvent(new Event('input', { bubbles: true }))
  })
}
async function click(text: string) {
  await act(async () => button(text).click())
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 10))
  })
}

it('generates, persists independent failed and passed tests, then explicitly applies the reviewed draft', async () => {
  api.generateFunctionCandidate.mockResolvedValue(row)
  api.testFunctionCandidate.mockResolvedValueOnce(withTest(false, 2)).mockResolvedValueOnce(withTest(true, 3))
  const updated = { id: 'workspace-a', code: 'orders', draft_revision: 2, draft }
  api.reviewApplyFunctionCandidate.mockResolvedValue(updated)
  await render()
  await fill('业务需求', 'Count open orders')
  await click('生成函数候选')
  expect(api.generateFunctionCandidate).toHaveBeenCalledWith(
    'workspace-a',
    { expected_revision: 1, requirement: 'Count open orders' },
    expect.objectContaining({ signal: expect.any(AbortSignal) }),
  )
  expect(button('审核并应用到草稿').disabled).toBe(true)
  await fill('用例 1 预期值', '2')
  await click('运行测试并保存结果')
  expect(container.textContent).toContain('实际 3')
  expect(button('审核并应用到草稿').disabled).toBe(true)
  await click('运行测试并保存结果')
  expect(button('审核并应用到草稿').disabled).toBe(false)
  expect(api.testFunctionCandidate.mock.calls[0][2].cases[0].expected_value).toBe('2')
  await click('审核并应用到草稿')
  expect(applied).toHaveBeenCalledWith(updated)
  api.listFunctionCandidates.mockResolvedValue([{ ...withTest(true, 4), reviewed_by: 'editor', applied_revision: 2 }])
  await render(controller('workspace-a', 2))
  expect(container.textContent).toContain('已审核应用到草稿 v2')
  expect(container.textContent).toContain('生成运行版本')
})

it('requires new tests after expectation edits and offers a saved-candidate rebase for stale dependencies', async () => {
  api.listFunctionCandidates.mockResolvedValue([withTest(true, 2)])
  await render()
  expect(button('审核并应用到草稿').disabled).toBe(false)
  await fill('用例 1 预期值', '9')
  expect(button('审核并应用到草稿').disabled).toBe(true)
  await render(controller('workspace-b'))
  api.listFunctionCandidates.mockResolvedValue([{ ...withTest(true, 2), ontology_id: 'workspace-c', stale: true }])
  await render(controller('workspace-c'))
  expect(button('运行测试并保存结果').disabled).toBe(true)
  expect(button('审核并应用到草稿').disabled).toBe(true)
  api.updateFunctionCandidate.mockResolvedValue({
    ...row,
    ontology_id: 'workspace-c',
    candidate_revision: 3,
    test_run: null,
  })
  await click('编辑候选并更新依赖')
  await click('保存候选并清除旧测试')
  expect(api.updateFunctionCandidate).toHaveBeenCalled()
  expect(container.textContent).toContain('尚未测试')
})

it('ignores generation and review completions from a departed workspace', async () => {
  let complete!: (value: Candidate) => void
  api.generateFunctionCandidate.mockReturnValue(
    new Promise<Candidate>((resolve) => {
      complete = resolve
    }),
  )
  await render()
  await fill('业务需求', 'Count orders')
  await click('生成函数候选')
  const signal = api.generateFunctionCandidate.mock.calls[0][2].signal
  await render(controller('workspace-b'))
  await act(async () => complete(row))
  expect(signal.aborted).toBe(true)
  expect(container.textContent).not.toContain('count_orders')
  api.listFunctionCandidates.mockResolvedValue([withTest(true, 2)])
  await render(controller('workspace-c'))
  let finishReview!: (value: { id: string; code: string; draft_revision: number; draft: typeof draft }) => void
  api.reviewApplyFunctionCandidate.mockReturnValue(
    new Promise((resolve) => {
      finishReview = resolve
    }),
  )
  await click('审核并应用到草稿')
  await render(controller('workspace-d'))
  await act(async () => finishReview({ id: 'workspace-c', code: 'orders', draft_revision: 2, draft }))
  expect(applied).not.toHaveBeenCalled()
})

it('keeps the workflow usable when React replays effects in development', async () => {
  api.generateFunctionCandidate.mockImplementation(async (_id, _body, options) => {
    expect(options.signal.aborted).toBe(false)
    return row
  })
  await render(controller(), true)
  await fill('业务需求', 'Count open orders')
  await click('生成函数候选')
  expect(container.textContent).toContain('count_orders')
  expect(container.querySelector('[role="alert"]')).toBeNull()
})

it('keeps a generated candidate when an older list request finishes later', async () => {
  let completeList!: (value: Candidate[]) => void
  api.listFunctionCandidates.mockReturnValue(new Promise<Candidate[]>((resolve) => { completeList = resolve }))
  api.generateFunctionCandidate.mockResolvedValue(row)
  await render()
  await fill('业务需求', 'Count open orders')
  await click('生成函数候选')
  expect(container.textContent).toContain('count_orders')
  await act(async () => completeList([]))
  await act(async () => { await new Promise((resolve) => setTimeout(resolve, 10)) })
  expect(container.textContent).toContain('count_orders')
})

it('restores the saved dependency and editable fields when an edit is cancelled', async () => {
  api.listFunctionCandidates.mockResolvedValue([withTest(true, 2)])
  const c = controller()
  c.definition = { ...draft, metrics: { ...draft.metrics, closed_count: { ...draft.metrics.count, label: 'Closed order count' } } }
  await render(c)
  await click('编辑候选')
  await fill('函数标识', 'cancelled_name')
  await fill('函数名称', 'Cancelled label')
  await fill('业务说明', 'Cancelled explanation')
  const select = container.querySelector('select')!
  await act(async () => {
    const setter = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value')!.set!
    setter.call(select, 'closed_count')
    select.dispatchEvent(new Event('change', { bubbles: true }))
  })
  expect(container.querySelector('dl')?.textContent).toContain('Closed order count')
  await click('取消编辑')
  expect(container.querySelector('dl')?.textContent).toContain('Open order count')
  expect(container.querySelector('dl')?.textContent).not.toContain('Closed order count')
  await click('编辑候选')
  const values = [...container.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>('input, textarea')].map((item) => item.value)
  expect(values).toContain('count_orders')
  expect(values).not.toContain('cancelled_name')
  expect(values).not.toContain('Cancelled label')
  expect(values).not.toContain('Cancelled explanation')
})
