'use client'

import { z } from 'zod'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { Checkbox } from '@/components/ui/checkbox'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { commaValues, propertyTypes } from './ontology-model'
import type { OntologyController } from './use-ontology-workspace'
import styles from './ontology-canvas.module.css'

const conceptSchema = z.object({
  label: z.string(),
  description: z.string(),
  sources: z.array(z.string()),
  aliases: z.array(z.string()).optional(),
})

function Choice({
  label,
  value,
  choices,
  onChange,
}: {
  label: string
  value: string
  choices: { id: string; label: string }[]
  onChange: (value: string) => void
}) {
  return (
    <label>
      {label}
      <Select value={value || '__empty__'} onValueChange={onChange}>
        <SelectTrigger aria-label={label}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {!choices.some((item) => item.id === value) && (
            <SelectItem value={value || '__empty__'}>{value || '选择' + label}</SelectItem>
          )}
          {choices.map((item) => (
            <SelectItem value={item.id} key={item.id}>
              {item.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </label>
  )
}

export function OntologyAssetFields({ controller: c }: { controller: OntologyController }) {
  const id = c.selectedAsset
  const d = c.definition
  const objects = Object.entries(d.object_types).map(([id, item]) => ({ id, label: item.label || id }))
  const field = (label: string, value: string, change: (value: string) => void) => (
    <label key={label}>
      {label}
      <Input value={value} onChange={(event) => change(event.target.value)} />
    </label>
  )
  const listField = (label: string, values: string[], change: (values: string[]) => void) => (
    <label key={label}>
      {label}
      <Input
        key={values.join(', ')}
        defaultValue={values.join(', ')}
        onBlur={(event) => change(commaValues(event.target.value))}
      />
    </label>
  )
  const check = (label: string, value: boolean, change: (value: boolean) => void) => (
    <label key={label}>
      <span className="flex items-center gap-2">
        <Checkbox aria-label={label} checked={value} onCheckedChange={(value) => change(value === true)} />
        {label}
      </span>
    </label>
  )
  switch (c.category) {
    case 'metrics': {
      const item = d.metrics?.[id]
      if (!item) return null
      const update = (next: typeof item) => c.mutate({ ...d, metrics: { ...d.metrics, [id]: next } })
      const properties = Object.entries(d.object_types[item.object_type]?.properties ?? {}).map(([id, value]) => ({
        id,
        label: typeof value === 'string' ? id : value.label || id,
      }))
      const aggregates = ['count', 'count_distinct', 'sum', 'avg', 'min', 'max'] as const
      return (
        <div className={styles.fieldGroup}>
          {field('指标显示名', item.label ?? '', (label) => update({ ...item, label }))}
          <Choice
            label="目标对象"
            value={item.object_type}
            choices={objects}
            onChange={(object_type) => update({ ...item, object_type })}
          />
          <Choice
            label="计算属性"
            value={item.property}
            choices={properties}
            onChange={(property) => update({ ...item, property })}
          />
          <Choice
            label="聚合方式"
            value={item.aggregate}
            choices={aggregates.map((id) => ({ id, label: id }))}
            onChange={(value) => {
              const aggregate = aggregates.find((item) => item === value)!
              update({ ...item, aggregate })
            }}
          />
          {listField('可分组维度（逗号分隔）', item.dimensions ?? [], (dimensions) => update({ ...item, dimensions }))}
          {field('单位', item.unit ?? '', (unit) => update({ ...item, unit }))}
        </div>
      )
    }
    case 'functions': {
      const item = d.functions?.[id]
      if (!item) return null
      const update = (next: typeof item) => c.mutate({ ...d, functions: { ...d.functions, [id]: next } })
      return (
        <div className={styles.fieldGroup}>
          {field('函数显示名', item.label ?? '', (label) => update({ ...item, label }))}
          <Choice
            label="依赖指标"
            value={item.metric}
            choices={Object.entries(d.metrics ?? {}).map(([id, value]) => ({ id, label: value.label || id }))}
            onChange={(metric) => update({ ...item, metric })}
          />
          <p className={styles.notice}>数值函数使用已声明的指标口径。生成、独立预期测试与审核在「函数候选」中进行。</p>
        </div>
      )
    }
    case 'rules': {
      const item = d.rules?.[id]
      if (!item) return null
      const update = (next: typeof item) => c.mutate({ ...d, rules: { ...d.rules, [id]: next } })
      return (
        <div className={styles.fieldGroup}>
          {field('规则显示名', item.label ?? '', (label) => update({ ...item, label }))}
          <Choice
            label="目标对象"
            value={item.object_type}
            choices={objects}
            onChange={(object_type) => update({ ...item, object_type })}
          />
          <p className={styles.notice}>
            {item.conditions.length} 个条件。条件、函数参数与操作符可在「高级定义」中完整编辑。
          </p>
        </div>
      )
    }
    case 'actions': {
      const item = d.actions?.[id]
      if (!item) return null
      const update = (next: typeof item) => c.mutate({ ...d, actions: { ...d.actions, [id]: next } })
      return (
        <div className={styles.fieldGroup}>
          {field('动作显示名', item.label ?? '', (label) => update({ ...item, label }))}
          <Choice
            label="目标对象"
            value={item.object_type}
            choices={objects}
            onChange={(object_type) => update({ ...item, object_type })}
          />
          {field('目标系统', item.target, (target) => update({ ...item, target }))}
          {listField('前置规则（逗号分隔）', item.preconditions ?? [], (preconditions) =>
            update({ ...item, preconditions }),
          )}
          {check('需要审批', item.approval_required, (approval_required) => update({ ...item, approval_required }))}
        </div>
      )
    }
    case 'action_workflows': {
      const item = d.action_workflows?.[id]
      if (!item) return null
      const update = (next: typeof item) => c.mutate({ ...d, action_workflows: { ...d.action_workflows, [id]: next } })
      return (
        <div className={styles.fieldGroup}>
          {field('流程显示名', item.label ?? '', (label) => update({ ...item, label }))}
          {listField('动作步骤（按顺序以逗号分隔）', item.actions, (actions) => update({ ...item, actions }))}
          <p className={styles.notice}>
            可用动作：
            {Object.entries(d.actions ?? {})
              .map(([id, action]) => `${action.label || id} (${id})`)
              .join('、') || '请先配置动作'}
          </p>
        </div>
      )
    }
    case 'document_metadata': {
      const item = d.document_metadata?.[id]
      if (!item) return null
      const update = (next: typeof item) =>
        c.mutate({ ...d, document_metadata: { ...d.document_metadata, [id]: next } })
      return (
        <div className={styles.fieldGroup}>
          {field('元数据显示名', item.label ?? '', (label) => update({ ...item, label }))}
          <Choice
            label="字段类型"
            value={item.type}
            choices={propertyTypes.map((id) => ({ id, label: id }))}
            onChange={(value) => {
              const type = propertyTypes.find((item) => item === value)!
              update({ ...item, type })
            }}
          />
          <Choice
            label="填写方式"
            value={item.method}
            choices={[
              { id: 'extract', label: '自动抽取' },
              { id: 'manual', label: '从原文补录' },
            ]}
            onChange={(value) => update({ ...item, method: value === 'manual' ? 'manual' : 'extract' })}
          />
          {check('必填', item.required, (required) => update({ ...item, required }))}
          {check('多值', item.multiple, (multiple) => update({ ...item, multiple }))}
          {check('跨文档比较', item.compare_across_documents, (compare_across_documents) =>
            update({ ...item, compare_across_documents }),
          )}
        </div>
      )
    }
    case 'concepts': {
      const raw = d.concepts?.[id]
      if (!raw) return null
      const item = conceptSchema.parse(raw)
      const update = (next: typeof item) => c.mutate({ ...d, concepts: { ...d.concepts, [id]: next } })
      return (
        <div className={styles.fieldGroup}>
          {field('概念显示名', item.label, (label) => update({ ...item, label }))}
          <label>
            用途说明
            <Textarea
              value={item.description}
              onChange={(event) => update({ ...item, description: event.target.value })}
            />
          </label>
          {listField('别名（逗号分隔）', item.aliases ?? [], (aliases) => update({ ...item, aliases }))}
          {listField('来源文档 ID（逗号分隔）', item.sources, (sources) => update({ ...item, sources }))}
        </div>
      )
    }
    case 'document_templates': {
      const item = d.document_templates?.[id]
      if (!item) return null
      return (
        <div className={styles.fieldGroup}>
          {field('文书标题', item.title, (title) =>
            c.mutate({ ...d, document_templates: { ...d.document_templates, [id]: { ...item, title } } }),
          )}
          <p className={styles.notice}>
            {Object.keys(item.fields).length} 个文书字段。字段取值来源与约束可在「高级定义」中编辑。
          </p>
        </div>
      )
    }
    default:
      return null
  }
}
