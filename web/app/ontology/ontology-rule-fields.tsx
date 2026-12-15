'use client'

import { useState } from 'react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { SearchableSelect } from '@/components/ui/searchable-select'
import type { OpenApiSchema } from '@/types/backend'
import type { OntologyController } from './use-ontology-workspace'
import styles from './ontology-guided.module.css'

type Rule = OpenApiSchema<'RuleDefinition'>
type Condition = OpenApiSchema<'RuleCondition'>
const operators = { eq: '等于', ne: '不等于', lt: '小于', le: '不超过', gt: '大于', ge: '不低于' } as const
const operands = { literal: '指定值', observed_at: '观察时间', function: '函数结果' } as const

function PickValue({
  label,
  value,
  items,
  onSelect,
}: {
  label: string
  value: string
  items: Record<string, string>
  onSelect: (value: string) => void
}) {
  return (
    <label>
      {label}
      <SearchableSelect
        aria-label={label}
        value={value}
        placeholder={value || '请选择'}
        pageSize={60}
        options={Object.entries(items).map(([value, label]) => ({ value, label }))}
        onValueChange={onSelect}
      />
    </label>
  )
}

export function RuleFields({ controller: c }: { controller: OntologyController }) {
  const d = c.definition
  const [title, setTitle] = useState('')
  const [code, setCode] = useState('')
  const [object, setObject] = useState(c.selected || c.objectIds[0] || '')
  const current = c.selectedAsset
  const rule = d.rules?.[current]
  const objects = Object.fromEntries(
    c.objectIds.map((id) => {
      const name = d.object_types[id].label
      return [id, name && name !== id ? name + ' · ' + id : id]
    }),
  )
  const type = rule?.object_type ?? object
  const available = new Set(
    d.bindings
      .filter((b) => b.object_type === type && b.role !== 'document_evidence')
      .flatMap((b) => Object.keys(b.columns)),
  )
  const fields = d.object_types[type]?.properties ?? {}
  const names = Object.fromEntries(
    Object.entries(fields)
      .filter(([name, prop]) => available.has(name) && (typeof prop === 'string' || !prop.multiple))
      .map(([name, prop]) => [name, typeof prop === 'string' ? name : prop.label || name]),
  )
  const functions = Object.fromEntries(Object.entries(d.functions ?? {}).map(([id, f]) => [id, f.label || id]))
  const initial = (property: string): Condition => {
    const field = fields[property]
    const kind = typeof field === 'string' ? field : field.type
    if (kind === 'date' || kind === 'datetime') return { property, operator: 'lt', operand: 'observed_at' }
    return {
      property,
      operator: 'eq',
      operand: 'literal',
      value: kind === 'boolean' ? true : typeof field === 'object' && field.enum?.length ? field.enum[0] : '',
    }
  }
  const first = Object.keys(names)[0]
  const save = (id: string, value: Rule) => c.mutate({ ...d, rules: { ...d.rules, [id]: value } })
  if (!rule) {
    let serial = 1
    const prefix = object.slice(0, 48) + '_rule_'
    while (d.rules?.[prefix + serial]) serial++
    const suggestedId = prefix + serial
    const id = code.trim() || suggestedId
    const error =
      id &&
      (!/^[a-zA-Z][a-zA-Z0-9_]{0,63}$/.test(id)
        ? '以英文字母开头，限 64 位字母、数字或下划线'
        : d.rules?.[id]
          ? '规则标识已存在'
          : '')
    return (
      <section className={styles.group}>
        <h4>新建业务规则</h4>
        <div className={styles.fields}>
          <label>
            规则名称
            <Input value={title} placeholder="例如 维修费用超限" onChange={(e) => setTitle(e.target.value)} />
          </label>
          <label>
            规则标识
            <Input value={code} placeholder={suggestedId} onChange={(e) => setCode(e.target.value)} />
            <small>留空使用 {suggestedId}</small>
          </label>
          <PickValue label="目标对象" value={object} items={objects} onSelect={setObject} />
        </div>
        {error && <p role="alert">{error}</p>}
        {!first && <p>请先在目标对象的数据绑定中映射可用属性。</p>}
        <div>
          <Button
            type="button"
            variant="outline"
            disabled={!first || !id || !!error || !title.trim()}
            onClick={() => {
              save(id, { object_type: object, label: title.trim(), conditions: [initial(first)] })
              c.chooseAsset('rules', id)
            }}
          >
            设置条件
          </Button>
        </div>
      </section>
    )
  }
  const update = (next: Rule) => save(current, next)
  const change = (index: number, next: Condition) =>
    update({ ...rule, conditions: rule.conditions.map((entry, i) => (i === index ? next : entry)) })
  const describe = (item: Condition) => {
    const value =
      item.operand === 'function'
        ? functions[item.function ?? '']
        : item.operand === 'observed_at'
          ? '观察时间'
          : typeof item.value === 'boolean'
            ? item.value
              ? '是'
              : '否'
            : String(item.value ?? '')
    return (names[item.property] || item.property) + ' ' + operators[item.operator] + ' ' + (value || '待填写')
  }
  return (
    <section className={styles.group} aria-label="业务规则条件">
      <div className={styles.fields}>
        <label>
          规则显示名
          <Input value={rule.label ?? ''} onChange={(e) => update({ ...rule, label: e.target.value })} />
        </label>
        <PickValue
          label="目标对象"
          value={type}
          items={objects}
          onSelect={(object_type) => update({ ...rule, object_type })}
        />
      </div>
      <div className={styles.heading}>
        <h4>
          同时满足以下条件 <span>{rule.conditions.length} / 32</span>
        </h4>
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={!first || rule.conditions.length >= 32}
          onClick={() => update({ ...rule, conditions: [...rule.conditions, initial(first)] })}
        >
          添加条件
        </Button>
      </div>
      {!first && <p role="alert">此对象还没有映射可用的属性。</p>}
      {rule.conditions.map((item, index) => {
        const prop = fields[item.property]
        const kind = typeof prop === 'string' ? prop : prop?.type
        const temporal = kind === 'date' || kind === 'datetime'
        const numeric = kind === 'number' || kind === 'integer'
        const values = typeof prop === 'object' ? prop.enum : undefined
        const mode = item.operand || 'literal'
        const options = {
          literal: operands.literal,
          ...(temporal ? { observed_at: operands.observed_at } : {}),
          ...(numeric && Object.keys(functions).length ? { function: operands.function } : {}),
        }
        const functionDef = d.functions?.[item.function ?? '']
        const filters = functionDef ? d.metrics?.[functionDef.metric]?.allowed_filters : []
        return (
          <div key={index}>
            <div className={styles.clause} role="group" aria-label={'条件 ' + (index + 1)}>
              <PickValue
                label="属性"
                value={item.property}
                items={names}
                onSelect={(value) => change(index, initial(value))}
              />
              <PickValue
                label="比较方式"
                value={item.operator}
                items={temporal || numeric ? operators : { eq: operators.eq, ne: operators.ne }}
                onSelect={(value) => change(index, { ...item, operator: value as Condition['operator'] })}
              />
              <PickValue
                label="比较对象"
                value={mode}
                items={options}
                onSelect={(value) =>
                  change(index, {
                    property: item.property,
                    operator: item.operator,
                    operand: value as Condition['operand'],
                    ...(value === 'literal'
                      ? { value: '' }
                      : value === 'function'
                        ? { function: Object.keys(functions)[0] }
                        : {}),
                  })
                }
              />
              {mode === 'function' ? (
                <PickValue
                  label="函数"
                  items={functions}
                  value={item.function ?? ''}
                  onSelect={(name) => change(index, { ...item, function: name, function_filters: {} })}
                />
              ) : mode === 'observed_at' ? (
                <p>按查询时点判断</p>
              ) : kind === 'boolean' ? (
                <PickValue
                  label="条件值"
                  items={{ true: '是', false: '否' }}
                  value={String(item.value ?? '')}
                  onSelect={(value) => change(index, { ...item, value: value === 'true' })}
                />
              ) : values?.length ? (
                <PickValue
                  label="条件值"
                  items={Object.fromEntries(values.map((v) => [v, v]))}
                  value={String(item.value ?? '')}
                  onSelect={(value) => change(index, { ...item, value })}
                />
              ) : (
                <label>
                  条件值
                  <Input
                    aria-label="条件值"
                    type={numeric ? 'number' : kind === 'date' ? 'date' : 'text'}
                    step={kind === 'integer' ? 1 : 'any'}
                    placeholder={kind === 'datetime' ? '2026-12-01T00:00:00+08:00' : '填写比较值'}
                    value={String(item.value ?? '')}
                    onChange={(e) =>
                      change(index, {
                        ...item,
                        value: numeric && e.target.value !== '' ? Number(e.target.value) : e.target.value,
                      })
                    }
                  />
                </label>
              )}
              <Button
                variant="ghost"
                size="sm"
                type="button"
                aria-label={'移除条件 ' + (index + 1)}
                disabled={rule.conditions.length === 1}
                onClick={() => update({ ...rule, conditions: rule.conditions.filter((_, i) => i !== index) })}
              >
                移除
              </Button>
            </div>
            {!(item.property in names) && <p role="alert">请为当前对象选择已映射的属性。</p>}
            {mode === 'function' &&
              filters?.map((filter) => (
                <PickValue
                  key={filter}
                  label={'函数参数 ' + filter}
                  items={{ __all__: '不限定', ...names }}
                  value={String(item.function_filters?.[filter] ?? '__all__')}
                  onSelect={(field) => {
                    const next = { ...item.function_filters }
                    if (field === '__all__') delete next[filter]
                    else next[filter] = field
                    change(index, { ...item, function_filters: next })
                  }}
                />
              ))}
          </div>
        )
      })}
      <p className={styles.summary}>
        {objects[type]} · {rule.conditions.map(describe).join('，且 ')}
      </p>
    </section>
  )
}
