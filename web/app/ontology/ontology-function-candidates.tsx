'use client'

import { useEffect, useRef, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { z } from 'zod'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { enterpriseOntologyApi } from '@/lib/api/enterprise-ontology'
import type {
  EnterpriseOntologyFunctionCandidate as Candidate,
  EnterpriseOntologyFunctionTests as Tests,
} from '@/types/enterprise-ontology'
import { ontologyErrorText } from './ontology-model'
import type { OntologyController } from './use-ontology-workspace'
import styles from './ontology-function-candidates.module.css'

const querySchema = z
  .object({
    filters: z.record(z.string(), z.union([z.string(), z.number().finite(), z.boolean()])).optional(),
    group_by: z.array(z.string()).max(0, '数值函数不支持分组').optional(),
    start: z.string().nullable().optional(),
    end: z.string().nullable().optional(),
    observed_at: z.string().nullable().optional(),
    historical_state: z.boolean().default(false),
    comparison: z.object({ start: z.string(), end: z.string() }).strict().nullable().optional(),
  })
  .strict()

function expectation(text: string) {
  if (text.trim() === 'null') return null
  return z
    .string()
    .trim()
    .regex(/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i, '请填写独立预期数值；空集无数值时填写 null')
    .parse(text)
}

export type CandidateController = Pick<
  OntologyController,
  | 'workspace'
  | 'sessionKey'
  | 'definition'
  | 'dirty'
  | 'unappliedDefinition'
  | 'busy'
  | 'edoHeaders'
  | 'acceptCandidateDraft'
  | 'run'
>

export function OntologyFunctionCandidates({ controller: c }: { controller: CandidateController }) {
  const client = useQueryClient()
  const workspaceId = c.workspace?.id
  const lifetime = useRef(new AbortController())
  useEffect(() => {
    const controller = new AbortController()
    lifetime.current = controller
    return () => controller.abort()
  }, [])
  const key = ['enterprise-ontology', 'function-candidates', c.sessionKey, workspaceId, c.workspace?.draft_revision]
  const candidates = useQuery({
    queryKey: key,
    queryFn: ({ signal }) => enterpriseOntologyApi.listFunctionCandidates(workspaceId!, { signal }),
    enabled: Boolean(workspaceId),
    retry: false,
  })
  const [requirement, setRequirement] = useState('')
  const [selected, setSelected] = useState('')
  const [busy, setBusy] = useState('')
  const [issue, setIssue] = useState('')
  const disabled = Boolean(c.busy) || c.dirty || c.unappliedDefinition || !c.workspace
  const active = candidates.data?.find((item) => item.id === selected) ?? candidates.data?.[0]

  async function run(label: string, task: () => Promise<void>) {
    setBusy(label)
    setIssue('')
    try {
      await task()
    } catch (error) {
      if (!lifetime.current.signal.aborted) setIssue(ontologyErrorText(error))
    } finally {
      if (!lifetime.current.signal.aborted) setBusy('')
    }
  }
  async function receive(row: Candidate) {
    await client.cancelQueries({ queryKey: key, exact: true })
    if (lifetime.current.signal.aborted) return
    client.setQueryData<Candidate[]>(key, (items = []) => [row, ...items.filter((item) => item.id !== row.id)])
    setSelected(row.id)
  }
  return (
    <section className={styles.panel} aria-label="指标函数候选" aria-busy={Boolean(busy)}>
      <header>
        <h2>指标函数候选</h2>
        <span>生成 → 测试 → 审核应用 → 生成运行版本</span>
      </header>
      <p>基于已保存的指标口径生成数值函数。由平台计算授权数据，独立预期值由你填写。</p>
      {disabled && <p role="status">先保存当前本体的修改，再生成、测试或审核候选。</p>}
      {!Object.keys(c.definition.metrics ?? {}).length ? (
        <p role="status">尚未声明指标。请先在「指标」中补充业务口径和数据绑定。</p>
      ) : (
        <form
          onSubmit={(event) => {
            event.preventDefault()
            if (!c.workspace || disabled || busy) return
            const workspace = c.workspace
            void run('生成候选', async () =>
              receive(
                await enterpriseOntologyApi.generateFunctionCandidate(
                  workspace.id,
                  {
                    expected_revision: workspace.draft_revision,
                    requirement: requirement.trim(),
                  },
                  { signal: lifetime.current.signal, headers: c.edoHeaders },
                ),
              ),
            )
          }}
        >
          <label>
            业务需求
            <Textarea
              value={requirement}
              onChange={(event) => setRequirement(event.target.value)}
              required
              maxLength={4000}
              disabled={disabled || Boolean(busy)}
              placeholder="说明要封装哪个已有指标，以及业务用途"
            />
          </label>
          <Button type="submit" variant="outline" disabled={disabled || Boolean(busy) || !requirement.trim()}>
            生成函数候选
          </Button>
        </form>
      )}
      {(issue || candidates.isError) && (
        <div role="alert" className={styles.error}>
          {issue || ontologyErrorText(candidates.error)}
        </div>
      )}
      {busy && <p role="status">{busy}…</p>}
      {workspaceId && candidates.isPending && <p role="status">读取已保存候选…</p>}
      {candidates.isError && (
        <Button variant="outline" onClick={() => void candidates.refetch()}>
          重试读取候选
        </Button>
      )}
      {candidates.isSuccess && candidates.data.length === 0 && <p>还没有生成过函数候选。</p>}
      {Boolean(candidates.data?.length) && (
        <nav className={styles.queue} aria-label="已保存函数候选">
          {candidates.data?.map((item) => (
            <Button
              key={item.id}
              variant={active?.id === item.id ? 'secondary' : 'ghost'}
              aria-pressed={active?.id === item.id}
              disabled={Boolean(busy)}
              onClick={() => setSelected(item.id)}
            >
              {item.function.label || item.function_id} ·{' '}
              {item.applied_revision ? '已应用' : item.stale ? '已过期' : item.test_run?.passed ? '测试通过' : '待核验'}
            </Button>
          ))}
        </nav>
      )}
      {active && c.workspace && (
        <CandidateEditor
          key={`${active.id}:${active.candidate_revision}`}
          candidate={active}
          controller={c}
          disabled={disabled || Boolean(busy)}
          run={run}
          receive={receive}
          getSignal={() => lifetime.current.signal}
        />
      )}
    </section>
  )
}

type EditorProps = {
  candidate: Candidate
  controller: CandidateController
  disabled: boolean
  run: (label: string, task: () => Promise<void>) => Promise<void>
  receive: (row: Candidate) => void
  getSignal: () => AbortSignal
}

function CandidateEditor({ candidate, controller: c, disabled, run, receive, getSignal }: EditorProps) {
  const [editing, setEditing] = useState(false)
  const [functionId, setFunctionId] = useState(candidate.function_id)
  const [label, setLabel] = useState(candidate.function.label || '')
  const [metric, setMetric] = useState(candidate.function.metric)
  const [explanation, setExplanation] = useState(candidate.explanation)
  const [casesChanged, setCasesChanged] = useState(false)
  const [cases, setCases] = useState(
    () =>
      candidate.test_run?.results.map(({ case: item }) => ({
        name: item.name,
        query: JSON.stringify(item.query, null, 2),
        expected: String(item.expected_value),
        comparison: String(item.expected_comparison_value),
      })) ?? [{ name: '业务预期 1', query: '{}', expected: '', comparison: '' }],
  )
  const revision = { expected_revision: c.workspace!.draft_revision, candidate_revision: candidate.candidate_revision }
  const fixed = candidate.applied_revision !== null
  const metrics = c.definition.metrics ?? {}
  const currentMetric = metrics[metric]
  const canReview =
    !disabled && !fixed && !candidate.stale && !editing && !casesChanged && Boolean(candidate.test_run?.passed)
  const functionDisabled = disabled || fixed

  function changeCase(index: number, field: 'name' | 'query' | 'expected' | 'comparison', value: string) {
    setCasesChanged(true)
    setCases((items) => items.map((item, i) => (i === index ? { ...item, [field]: value } : item)))
  }
  function cancelEdit() {
    setFunctionId(candidate.function_id)
    setLabel(candidate.function.label || '')
    setMetric(candidate.function.metric)
    setExplanation(candidate.explanation)
    setEditing(false)
  }
  function parseCases(): Tests['cases'] {
    return cases.map((item) => {
      const query = querySchema.parse(JSON.parse(item.query))
      return {
        name: item.name,
        query,
        expected_value: expectation(item.expected),
        ...(query.comparison ? { expected_comparison_value: expectation(item.comparison) } : {}),
      }
    })
  }
  return (
    <article className={styles.detail} aria-label={`候选 ${candidate.function_id}`}>
      <header>
        <h3>
          {candidate.function.label} <code>{candidate.function_id}</code>
        </h3>
        <span>
          {fixed
            ? `已审核应用到草稿 v${candidate.applied_revision}`
            : candidate.stale
              ? '依赖或草稿已变化'
            : candidate.test_run_restricted
              ? '当前账号暂无可读取的测试结果'
              : candidate.test_run
                ? candidate.test_run.passed
                  ? '测试通过 · 待审核'
                  : '测试未通过'
                : '尚未测试'}
        </span>
      </header>
      <p>{candidate.explanation}</p>
      {candidate.test_run_restricted && (
        <p role="status">测试结果按测试人和当前来源权限返回。请在自己的数据范围重新运行独立预期测试后审核。</p>
      )}
      <dl>
        <dt>依赖指标</dt>
        <dd>
          {currentMetric?.label || metric} <code>{metric}</code>
        </dd>
        <dt>业务口径</dt>
        <dd>
          {currentMetric
            ? `${currentMetric.object_type} · ${currentMetric.aggregate}(${currentMetric.property})${currentMetric.unit ? ' · ' + currentMetric.unit : ''}`
            : '原指标已不在当前草稿中'}
        </dd>
      </dl>
      <details>
        <summary>查看指标定义</summary>
        <pre>{JSON.stringify(currentMetric, null, 2)}</pre>
      </details>
      {candidate.stale && !fixed && (
        <p role="status">保存候选以采用当前草稿的依赖，然后重新测试。此前测试不能用于审核。</p>
      )}
      {!fixed && !editing && (
        <Button variant="outline" disabled={disabled} onClick={() => setEditing(true)}>
          编辑候选{candidate.stale ? '并更新依赖' : ''}
        </Button>
      )}
      {editing && (
        <form
          onSubmit={(event) => {
            event.preventDefault()
            if (!c.workspace || functionDisabled) return
            void run('保存候选', async () =>
              receive(
                await enterpriseOntologyApi.updateFunctionCandidate(
                  c.workspace!.id,
                  candidate.id,
                  {
                    ...revision,
                    function_id: functionId,
                    function: { metric, label, executor: 'metric', returns: 'number' },
                    explanation,
                  },
                  { signal: getSignal() },
                ),
              ),
            )
          }}
        >
          <div className={styles.fields}>
            <label>
              函数标识
              <Input
                required
                pattern="[A-Za-z][A-Za-z0-9_]{0,63}"
                value={functionId}
                onChange={(event) => setFunctionId(event.target.value)}
                disabled={functionDisabled}
              />
            </label>
            <label>
              函数名称
              <Input
                required
                value={label}
                onChange={(event) => setLabel(event.target.value)}
                disabled={functionDisabled}
              />
            </label>
            <label>
              引用指标
              <Select value={metric} onValueChange={setMetric} disabled={functionDisabled}>
                <SelectTrigger aria-label="引用指标">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {!metrics[metric] && <SelectItem value={metric}>{metric}（已移除）</SelectItem>}
                  {Object.entries(metrics).map(([id, value]) => (
                    <SelectItem value={id} key={id}>
                      {value.label || id} · {id}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </label>
          </div>
          <label>
            业务说明
            <Textarea
              required
              value={explanation}
              onChange={(event) => setExplanation(event.target.value)}
              disabled={functionDisabled}
            />
          </label>
          <div className={styles.actions}>
            <Button type="submit" variant="outline" disabled={functionDisabled}>
              保存候选并清除旧测试
            </Button>
            <Button type="button" variant="ghost" disabled={functionDisabled} onClick={cancelEdit}>
              取消编辑
            </Button>
          </div>
        </form>
      )}
      {!fixed && !editing && (
        <form
          onSubmit={(event) => {
            event.preventDefault()
            if (!c.workspace || functionDisabled || candidate.stale) return
            void run('执行测试', async () =>
              receive(
                await enterpriseOntologyApi.testFunctionCandidate(
                  c.workspace!.id,
                  candidate.id,
                  { ...revision, cases: parseCases() },
                  { signal: getSignal(), headers: c.edoHeaders },
                ),
              ),
            )
          }}
        >
          <h4>独立预期测试</h4>
          <p>
            填写事先核对的预期值；0 与空值不同。无数值的空集用 null。输入可指定 filters、start、end、observed_at 或
            comparison，数值函数不接受分组。
          </p>
          {cases.map((item, index) => (
            <fieldset key={index} className={styles.testCase} disabled={functionDisabled || candidate.stale}>
              <legend>用例 {index + 1}</legend>
              <div className={styles.fields}>
                <label>
                  用例名称
                  <Input
                    required
                    value={item.name}
                    onChange={(event) => changeCase(index, 'name', event.target.value)}
                  />
                </label>
                <label>
                  预期值
                  <Input
                    aria-label={`用例 ${index + 1} 预期值`}
                    required
                    value={item.expected}
                    placeholder="填写数值或 null"
                    onChange={(event) => changeCase(index, 'expected', event.target.value)}
                  />
                </label>
              </div>
              <details open={item.query !== '{}'}>
                <summary>查询输入（JSON）</summary>
                <label>
                  <span className="sr-only">用例 {index + 1} 查询输入</span>
                  <Textarea
                    value={item.query}
                    onChange={(event) => changeCase(index, 'query', event.target.value)}
                    spellCheck={false}
                  />
                </label>
                <label>
                  对照期预期值（使用 comparison 时必填）
                  <Input
                    value={item.comparison}
                    onChange={(event) => changeCase(index, 'comparison', event.target.value)}
                  />
                </label>
              </details>
              {cases.length > 1 && (
                <Button
                  type="button"
                  variant="ghost"
                  onClick={() => {
                    setCasesChanged(true)
                    setCases((items) => items.filter((_, i) => i !== index))
                  }}
                >
                  移除用例 {index + 1}
                </Button>
              )}
            </fieldset>
          ))}
          <div className={styles.actions}>
            <Button
              type="button"
              variant="ghost"
              disabled={functionDisabled || candidate.stale || cases.length >= 12}
              onClick={() => {
                setCasesChanged(true)
                setCases((items) => [
                  ...items,
                  { name: `业务预期 ${items.length + 1}`, query: '{}', expected: '', comparison: '' },
                ])
              }}
            >
              添加用例
            </Button>
            <Button type="submit" variant="outline" disabled={functionDisabled || candidate.stale}>
              运行测试并保存结果
            </Button>
          </div>
        </form>
      )}
      {candidate.test_run && (
        <section aria-label="服务端测试结果" className={styles.results}>
          <h4>服务端测试结果 · {candidate.test_run.passed ? '全部通过' : '未通过'}</h4>
          <p>
            测试人 {candidate.test_run.tested_by} · {candidate.test_run.tested_at}
            {casesChanged ? ' · 输入已修改，需重新测试' : ''}
          </p>
          <ul>
            {candidate.test_run.results.map((item, index) => (
              <li key={index}>
                <strong>
                  {item.case.name} · {item.passed ? '通过' : '未通过'}
                </strong>
                <span>
                  预期 {String(item.case.expected_value)} · 实际 {String(item.result.value)} ·{' '}
                  {item.result.complete ? '结果完整' : '结果不完整'}
                  {item.result.reason ? ' · ' + item.result.reason : ''}
                </span>
                {item.result.comparison && (
                  <span>
                    对照期预期 {String(item.case.expected_comparison_value)} · 实际{' '}
                    {String(item.result.comparison.value)} ·{' '}
                    {item.result.comparison.complete ? '结果完整' : '结果不完整'}
                  </span>
                )}
              </li>
            ))}
          </ul>
        </section>
      )}
      {fixed ? (
        <p role="status">
          审核人 {candidate.reviewed_by}。通过顶部「生成运行版本」发布后，函数可在该固定版本的问数与 Skill 中使用。
        </p>
      ) : (
        <div className={styles.actions}>
          <Button
            variant="outline"
            disabled={!canReview}
            onClick={() => {
              if (!c.workspace || !canReview) return
              void run('审核并应用', () =>
                c.run('审核并应用函数', async () => {
                  const signal = getSignal()
                  const updated = await enterpriseOntologyApi.reviewApplyFunctionCandidate(
                    c.workspace!.id,
                    candidate.id,
                    revision,
                    { signal, headers: c.edoHeaders },
                  )
                  if (!signal.aborted) c.acceptCandidateDraft(updated)
                }),
              )
            }}
          >
            审核并应用到草稿
          </Button>
          <span>应用会保存新草稿；发布仍使用正常权限和绑定检查。</span>
        </div>
      )}
    </article>
  )
}
