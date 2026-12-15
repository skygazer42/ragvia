import { expect, test, type Page } from '@playwright/test'
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { promptFixture } from './prompts-table.helpers'
import { chooseSelectOption } from './select.helpers'

const root = '/api/v1/kg/ontologies'
const workspace = '1246de08-c998-481f-9a8d-c30cf18b0ad4'
const output = process.env.ONTOLOGY_QA_OUTPUT
const run = process.env.ONTOLOGY_QA_RUN || 'local'
const version = '34b22bd9-9100-43e4-93df-900f6e388302'
const snapshot = '63df2e5e-bfd6-4152-a654-165cc622323f'

async function openModel(page: Page, count: number, width = 1440, theme: 'light' | 'dark' = 'light', distant = false) {
  const fixture = await promptFixture(page, theme)
  await page.setViewportSize({ width, height: width < 760 ? 844 : 900 })
  const ids = Array.from({ length: count }, (_, i) => 'device_' + i)
  const definition = {
    schema_version: 1,
    ontology: 'maintenance',
    object_types: Object.fromEntries(
      ids.map((id, i) => [
        id,
        {
          label: '设备 ' + i,
          key: ['device_id'],
          properties: {
            device_id: { type: 'string', label: '设备编号' },
            name: { type: 'string', label: '设备名称' },
            cost: { type: 'number', label: '金额' },
            status: { type: 'string', label: '状态', enum: ['OPEN', 'CLOSED'] },
            due_at: { type: 'datetime', label: '到期时间' },
          },
        },
      ]),
    ),
    relations: Object.fromEntries(
      ids.slice(1).map((id, i) => [
        'linked_' + i,
        {
          from: id,
          to: distant && i === count - 2 ? ids[0] : ids[i],
          label: '装配 ' + i,
          cardinality: 'many_to_one',
        },
      ]),
    ),
    bindings: ids.map((id, i) => ({
      object_type: id,
      role: 'primary',
      asset_id: 'doc:00000000-0000-4000-8000-' + String(i + 1).padStart(12, '0') + ':sheet:0',
      identity_columns: ['id'],
      columns: { device_id: 'id' },
    })),
    metrics: Object.fromEntries(
      ids.map((id, i) => [
        'count_' + i,
        { object_type: id, property: 'device_id', aggregate: 'count', label: '设备数量 ' + i },
      ]),
    ),
    rules: {
      overdue: {
        object_type: ids[0],
        label: '工单逾期',
        conditions: [{ property: 'due_at', operator: 'lt', operand: 'observed_at' }],
      },
    },
  }
  const submitted: Record<string, unknown>[] = []
  const requests: Record<string, unknown>[] = []
  const snapshots: Record<string, unknown>[] = []
  await page.route('**/api/v1/kg/ontologies**', async (route) => {
    const request = route.request()
    const endpoint = new URL(request.url()).pathname
    if (endpoint === root)
      return route.fulfill({ json: [{ id: workspace, code: 'maintenance', draft: definition, draft_revision: 1 }] })
    if (endpoint.endsWith('/versions'))
      return route.fulfill({ json: count > 100 ? [] : [{ id: version, number: 1, draft_revision: 1, definition }] })
    if (endpoint.endsWith('/assets/columns')) return route.fulfill({ json: ['id', 'name', '金额', 'status', 'dueAt'] })
    if (endpoint.endsWith('/snapshots')) {
      if (request.method() === 'GET') return route.fulfill({ json: snapshots })
      const info = {
        id: snapshot,
        label: request.postDataJSON().label,
        observed_at: '2026-11-03T01:00:00Z',
        captured_at: '2026-11-04T03:00:00Z',
        table_count: count,
        version_id: version,
      }
      snapshots.push(info)
      return route.fulfill({ json: info, status: 201 })
    }
    if (endpoint.endsWith('/ask')) {
      requests.push(request.postDataJSON())
      return route.fulfill({
        json: {
          answer: '本批共计 37 元。',
          ontology_version_id: version,
          plan: {},
          unavailable: [],
          citations: [],
          metrics: [],
          queries: [],
          conflicts: [],
        },
      })
    }
    if (endpoint.endsWith('/validate')) {
      const draft = JSON.parse(request.postDataJSON().content)
      submitted.push(draft)
      return route.fulfill({ json: draft })
    }
    return route.fulfill({ json: [] })
  })
  await page.goto('/ontology', { waitUntil: 'domcontentloaded' })
  const canvas = page.getByRole('region', { name: '可拖拽本体分层画布' })
  await expect(canvas.locator('[data-canvas-node]').first()).toBeVisible({ timeout: 90000 })
  await page.evaluate(() => document.fonts.ready)
  return { canvas, fixture, definition, submitted, requests }
}

test('large layered canvas keeps the selected object reachable', async ({ page }) => {
  test.setTimeout(180000)
  const count = Number(process.env.ONTOLOGY_QA_SIZE || 1200)
  const { canvas, fixture } = await openModel(page, count)
  const search = page.getByPlaceholder('搜索资产名称或标识')
  const id = 'device_' + Math.floor(count / 2)
  const started = Date.now()
  await search.fill(id)
  await page.getByTitle('设备 ' + Math.floor(count / 2) + ' · ' + id, { exact: true }).click()
  const card = canvas.locator('[data-canvas-node="object_types:' + id + '"]')
  await expect(card).toBeInViewport({ timeout: 20000 })
  const locateMs = Date.now() - started
  const bounds = await card.boundingBox()
  if (!bounds) throw Error('Missing centered node')
  const visibleNodes = await canvas.locator('[data-canvas-node]').count()
  const renderedEdges = await canvas.locator('svg g[data-selected]').count()
  if (output) await page.screenshot({ path: join(output, run + '-large.png') })
  await page.mouse.move(bounds.x + 65, bounds.y + 45)
  await page.mouse.down()
  const durations = []
  for (let i = 1; i <= 16; i++) {
    const start = Date.now()
    await page.mouse.move(bounds.x + 65 + i * 2, bounds.y + 45 + i)
    await page.evaluate(() => new Promise(requestAnimationFrame))
    durations.push(Date.now() - start)
  }
  await page.mouse.up()
  await expect.poll(async () => (await card.boundingBox())?.x).toBeGreaterThan(bounds.x + 10)
  const summary = { count, visibleNodes, renderedEdges, locateMs, dragFrameMs: durations }
  console.log(JSON.stringify(summary))
  if (output) writeFileSync(join(output, run + '-canvas.json'), JSON.stringify(summary))
  await expect(
    canvas.getByRole('button', { name: '编辑依赖：装配 ' + Math.floor(count / 2), exact: true }),
  ).toHaveCount(1)
  expect(fixture.errors).toEqual([])
  expect(visibleNodes).toBeLessThan(140)
  expect(renderedEdges).toBeLessThan(300)
})

test('locate and edit a distant relation without expanding every source and target', async ({ page }) => {
  test.setTimeout(180000)
  const count = Number(process.env.ONTOLOGY_QA_SIZE || 1200)
  const { canvas, fixture, submitted } = await openModel(page, count, 1280, 'light', true)
  const id = 'linked_' + (count - 2)
  const name = '装配 ' + (count - 2)
  const search = page.getByPlaceholder('搜索资产名称或标识')
  await search.fill(id)
  await page.getByTitle(name + ' · ' + id, { exact: true }).click()
  const edge = canvas.getByRole('button', { name: '编辑依赖：' + name, exact: true })
  await expect(edge).toBeInViewport()
  await edge.click()
  const dialog = page.getByRole('dialog')
  await expect(dialog.getByRole('table', { name: '关联关系定义' }).locator('tbody tr')).toHaveCount(1)
  await dialog.getByRole('combobox', { name: id + ' 终点' }).click()
  const picker = page.getByPlaceholder('搜索对象名称或标识')
  await expect(picker).toBeVisible()
  expect(await page.getByRole('option').count()).toBeLessThan(70)
  await picker.fill('device_' + (count - 3))
  await page.getByRole('option', { name: '设备 ' + (count - 3) + ' · device_' + (count - 3), exact: true }).click()
  if (output) await page.screenshot({ path: join(output, run + '-relation.png') })
  await dialog.getByRole('button', { name: '校验并应用到草稿' }).click()
  await expect(dialog).toHaveCount(0)
  expect(submitted[0]).toMatchObject({
    relations: { [id]: { from: 'device_' + (count - 1), to: 'device_' + (count - 3) } },
  })
  expect(fixture.errors).toEqual([])
})

test('mobile rule editor explains missing values before applying a draft', async ({ page }) => {
  const { fixture, submitted } = await openModel(page, 3, 390, 'dark')
  await page.getByRole('button', { name: '添加 / 配置' }).click()
  await page.getByRole('menuitem', { name: '新建规则' }).click()
  const dialog = page.getByRole('dialog')
  await dialog.getByLabel('规则名称').fill('设备编号筛选')
  const apply = dialog.getByRole('button', { name: '校验并应用到草稿' })
  await expect(apply).toBeDisabled()
  await dialog.getByRole('button', { name: '设置条件' }).click()
  await apply.click()
  await expect(dialog.getByRole('alert')).toContainText('请填写条件 1 的比较值')
  expect(submitted).toHaveLength(0)
  await dialog.getByLabel('条件值').fill('EQ-17')
  await expect(dialog.getByText('设备编号 等于 EQ-17', { exact: false })).toBeVisible()
  expect(await dialog.evaluate((node) => node.scrollWidth - node.clientWidth)).toBeLessThanOrEqual(1)
  if (output) await page.screenshot({ path: join(output, run + '-rule-390.png') })
  await apply.click()
  await expect(dialog).toHaveCount(0)
  expect(submitted[0]).toMatchObject({
    rules: { device_0_rule_1: { conditions: [{ property: 'device_id', value: 'EQ-17' }] } },
  })
  expect(fixture.errors).toEqual([])
})

test('layered canvas editor opens the current binding', async ({ page }) => {
  const { canvas, submitted, fixture } = await openModel(page, 3)
  if (output) await page.screenshot({ path: join(output, run + '-overview.png') })
  await canvas.locator('[data-asset="bindings"][data-canvas-node]').first().click()
  const dialog = page.getByRole('dialog')
  await expect(dialog).toBeVisible()
  await dialog.getByRole('button', { name: '匹配 4 个同名字段' }).click()
  await expect(dialog.getByLabel('device_id 对应源列')).toHaveValue('id')
  await expect(dialog.getByLabel('cost 对应源列')).toHaveValue('金额')
  if (output) await page.screenshot({ path: join(output, run + '-bindings.png') })
  await dialog.getByRole('button', { name: '校验并应用到草稿' }).click()
  await expect(dialog).toHaveCount(0)
  expect(submitted[0]).toMatchObject({
    bindings: expect.arrayContaining([
      expect.objectContaining({
        identity_columns: ['id'],
        columns: { device_id: 'id', name: 'name', cost: '金额', status: 'status', due_at: 'dueAt' },
      }),
    ]),
  })
  await page.getByRole('button', { name: '添加 / 配置' }).click()
  await page.getByRole('menuitem', { name: '新建规则' }).click()
  await dialog.getByLabel('规则名称').fill('大额工单')
  await dialog.getByLabel('规则标识').fill('high_cost')
  await dialog.getByRole('button', { name: '设置条件' }).click()
  const first = dialog.getByRole('group', { name: '条件 1', exact: true })
  await chooseSelectOption(page, first.getByRole('combobox', { name: '属性' }), '金额')
  await chooseSelectOption(page, first.getByRole('combobox', { name: '比较方式' }), '不低于')
  await first.getByLabel('条件值').fill('500')
  await dialog.getByRole('button', { name: '添加条件' }).click()
  const second = dialog.getByRole('group', { name: '条件 2', exact: true })
  await chooseSelectOption(page, second.getByRole('combobox', { name: '属性' }), '状态')
  await chooseSelectOption(page, second.getByRole('combobox', { name: '条件值' }), 'CLOSED')
  if (output) await page.screenshot({ path: join(output, run + '-rule.png') })
  await dialog.getByRole('button', { name: '校验并应用到草稿' }).click()
  await expect(dialog).toHaveCount(0)
  expect(submitted[1]).toMatchObject({
    rules: {
      high_cost: {
        object_type: 'device_0',
        conditions: [
          { property: 'cost', operator: 'ge', value: 500 },
          { property: 'status', operator: 'eq', value: 'CLOSED' },
        ],
      },
    },
  })
  expect(fixture.errors).toEqual([])
})

for (const [width, theme] of [
  [1440, 'light'],
  [390, 'dark'],
] as const) {
  test('snapshot and follow-up lifecycle ' + width, async ({ page }) => {
    const { requests, fixture } = await openModel(page, 3, width, theme)
    await page.getByRole('tab', { name: '运行应用' }).click()
    const studio = page.getByRole('region', { name: '问数', exact: true })
    await studio.getByRole('button', { name: /实时数据/ }).click()
    const dialog = page.getByRole('dialog')
    await dialog.getByRole('button', { name: '保存当前快照' }).click()
    await dialog.getByLabel('快照名称').fill('十一月台账')
    await dialog.getByRole('button', { name: '保存并使用' }).click()
    const input = page.locator('#ontology-runtime-question')
    for (const question of ['设备 0 的金额', '改为金额至少 10 元呢？']) {
      await input.fill(question)
      await studio.getByRole('button', { name: '查询数据' }).click()
      await expect(studio.getByText('本批共计 37 元。', { exact: true })).toBeVisible()
    }
    expect(requests[0].snapshot_id).toBe(snapshot)
    expect(requests[1].history).toEqual([{ role: 'user', content: '设备 0 的金额' }])
    if (output) await page.screenshot({ path: join(output, run + '-query-' + width + '.png') })
    await studio.getByRole('button', { name: /十一月台账/ }).click()
    await expect(dialog.getByText('十一月台账', { exact: true })).toBeVisible()
    if (output) await page.screenshot({ path: join(output, run + '-snapshots-' + width + '.png') })
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
    await dialog.getByRole('button', { name: /实时数据/ }).click()
    await expect(studio.getByRole('button', { name: /清空追问/ })).toHaveCount(0)
    await input.fill('重新查询订单')
    await studio.getByRole('button', { name: '查询数据' }).click()
    await expect.poll(() => requests.length).toBe(3)
    expect(requests[2]).not.toHaveProperty('history')
    expect(requests[2]).not.toHaveProperty('snapshot_id')
    expect(fixture.errors).toEqual([])
  })
}
