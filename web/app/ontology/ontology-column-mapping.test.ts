import { describe, expect, it } from 'vitest'
import type {
  EnterpriseOntologyBindingView as Binding,
  EnterpriseOntologyObjectDefinitionView as ObjectType,
} from '@/types/enterprise-ontology'
import { mapColumns, suggestColumns } from './ontology-column-mapping'

const object: ObjectType = {
  key: ['site_id', 'code'],
  properties: {
    site_id: { type: 'string', label: '工厂' },
    code: { type: 'string', label: '设备编号' },
    name: { type: 'string', label: '设备名称' },
    state: { type: 'string', label: '状态' },
  },
}
const binding: Binding = {
  object_type: 'equipment',
  role: 'primary',
  asset_id: 'demo',
  identity_columns: ['custom_key'],
  columns: { code: 'custom_key', state: { column: 'status', values: { '1': '开' } } },
}

describe('registered column suggestions', () => {
  it('keeps manual bindings and assembles composite keys in declared order', () => {
    const matches = suggestColumns(object, binding, ['code', '设备编号', '状态', 'name', 'ＳＩＴＥ-ID', 'name'])
    expect(matches).toEqual({ site_id: 'ＳＩＴＥ-ID', name: 'name' })
    const applied = mapColumns(object, binding, matches)
    expect(applied.identity_columns).toEqual(['ＳＩＴＥ-ID', 'custom_key'])
    expect(applied.columns).toEqual({ ...binding.columns, ...matches })
    expect(suggestColumns(object, applied, ['name', 'site_id'])).toEqual({})
    expect(binding.identity_columns).toEqual(['custom_key'])
  })

  it('declines ambiguous names, occupied columns and competing properties', () => {
    expect(suggestColumns(object, binding, ['site-id', 'siteId', 'name', '设备名称'])).toEqual({})
    expect(suggestColumns(object, { ...binding, columns: { code: 'name' } }, ['name'])).toEqual({})
    const shared = {
      ...object,
      properties: { ...object.properties, label: { type: 'string' as const, label: '设备名称' } },
    }
    expect(suggestColumns(shared, binding, ['设备名称'])).toEqual({})
  })

  it('retains translation tables when a source is changed and removes a cleared key', () => {
    const mapped = mapColumns(object, binding, { state: '状态', code: '' })
    expect(mapped.columns.state).toEqual({ column: '状态', values: { '1': '开' } })
    expect(mapped.columns.code).toBeUndefined()
    expect(mapped.identity_columns).toEqual([])
    expect(mapColumns(object, { ...binding, role: 'document_evidence' }, { site_id: 'site' }).identity_columns).toEqual(
      ['custom_key'],
    )
  })
})
