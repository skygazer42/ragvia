'use client'

import { useId } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { enterpriseOntologyApi } from '@/lib/api/enterprise-ontology'
import type {
  EnterpriseOntologyBindingView as Binding,
  EnterpriseOntologyObjectDefinitionView as ObjectType,
} from '@/types/enterprise-ontology'
import { mapColumns, sourceName, suggestColumns } from './ontology-column-mapping'
import { commaValues } from './ontology-model'
import styles from './ontology-guided.module.css'

export function MappingFields({
  object,
  binding,
  session,
  known,
  onChange,
}: {
  object: ObjectType
  binding: Binding
  session: string
  known?: string[]
  onChange: (next: Binding) => void
}) {
  const listId = useId()
  const available = useQuery({
    queryKey: ['enterprise-ontology', 'columns', session, binding.asset_id],
    queryFn: ({ signal }) => enterpriseOntologyApi.assetColumns(binding.asset_id, { signal }),
    enabled:
      !known?.length &&
      !binding.edo_binding &&
      /^(catalog:[\da-f-]{36}|doc:[\da-f-]{36}:sheet:\d+)$/i.test(binding.asset_id),
    retry: false,
  })
  const columns = known?.length ? known : (available.data ?? [])
  const suggestions = suggestColumns(object, binding, columns)
  const remaining = Object.keys(suggestions).length
  const fields = Object.entries(object.properties)
  const assigned = fields.filter(([field]) => sourceName(binding.columns[field])).length
  return (
    <section className={styles.group} aria-label="属性映射">
      <div className={styles.heading}>
        <h4>
          属性映射{' '}
          <span>
            {assigned} / {fields.length}
          </span>
        </h4>
        {remaining > 0 && (
          <Button
            type="button"
            size="sm"
            variant="outline"
            onClick={() => onChange(mapColumns(object, binding, suggestions))}
          >
            匹配 {remaining} 个同名字段
          </Button>
        )}
      </div>
      {available.isFetching && <p role="status">正在读取可用列…</p>}
      {available.isError && (
        <p role="alert">
          未能读取可用列。可手动填写，或
          <Button size="sm" variant="ghost" onClick={() => void available.refetch()}>
            重新读取
          </Button>
        </p>
      )}
      <datalist id={listId}>
        {columns.map((column) => (
          <option key={column} value={column} />
        ))}
      </datalist>
      <div className={styles.mapping}>
        {fields.map(([field, prop]) => {
          const label = (typeof prop === 'string' ? '' : prop.label) || field
          const current = sourceName(binding.columns[field])
          const primary = object.key.includes(field)
          return (
            <label key={field} className={styles.mappingField}>
              <span>
                <b>{label}</b>
                {primary && <em>主键</em>}
                {label !== field && <small>{field}</small>}
              </span>
              <Input
                aria-label={field + ' 对应源列'}
                value={current}
                list={listId}
                placeholder={suggestions[field] ? '建议选用 ' + suggestions[field] : '选择或填写源列'}
                onChange={(event) => onChange(mapColumns(object, binding, { [field]: event.target.value }))}
              />
              {current && columns.length > 0 && !columns.includes(current) && (
                <small role="alert">请核对源列名称</small>
              )}
            </label>
          )
        })}
      </div>
      {binding.role === 'primary' ? (
        <p>身份列随主键同步 · {binding.identity_columns.join('、') || '待匹配主键'}</p>
      ) : (
        <label>
          物理身份列
          <Input
            key={binding.identity_columns.join(', ')}
            defaultValue={binding.identity_columns.join(', ')}
            onBlur={(event) => onChange({ ...binding, identity_columns: commaValues(event.target.value) })}
          />
        </label>
      )}
    </section>
  )
}
