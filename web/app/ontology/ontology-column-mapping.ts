import type {
  EnterpriseOntologyBindingView as Binding,
  EnterpriseOntologyObjectDefinitionView as ObjectType,
} from '@/types/enterprise-ontology'

export function sourceName(value: Binding['columns'][string] | undefined) {
  return typeof value === 'string' ? value : (value?.column ?? '')
}

const normalize = (name: string) =>
  name
    .normalize('NFKC')
    .trim()
    .toLowerCase()
    .replace(/[\s_.-]/g, '')

export function suggestColumns(object: ObjectType, binding: Binding, columns: string[]) {
  const names = new Map<string, Set<string>>()
  for (const column of columns) {
    const key = normalize(column)
    if (!names.has(key)) names.set(key, new Set())
    names.get(key)!.add(column)
  }
  const reserved = new Set(Object.values(binding.columns).map(sourceName))
  const candidates = new Map<string, string[]>()
  for (const [field, definition] of Object.entries(object.properties)) {
    if (sourceName(binding.columns[field])) continue
    const aliases = [field, typeof definition === 'string' ? '' : definition.label]
    const matches = new Set(aliases.flatMap((alias) => (alias ? [...(names.get(normalize(alias)) ?? [])] : [])))
    if (matches.size !== 1) continue
    const [match] = matches
    if (reserved.has(match)) continue
    const fields = candidates.get(match) ?? []
    fields.push(field)
    candidates.set(match, fields)
  }
  return Object.fromEntries(
    Array.from(candidates, ([column, fields]) => [fields, column] as const)
      .filter(([fields]) => fields.length === 1)
      .map(([fields, column]) => [fields[0], column]),
  )
}

export function mapColumns(object: ObjectType, binding: Binding, changes: Record<string, string>): Binding {
  const columns = { ...binding.columns }
  for (const [key, column] of Object.entries(changes)) {
    const current = columns[key]
    if (!column) delete columns[key]
    else columns[key] = typeof current === 'object' ? { ...current, column } : column
  }
  const identity =
    binding.role === 'primary'
      ? object.key.map((name) => sourceName(columns[name])).filter(Boolean)
      : binding.identity_columns
  return { ...binding, columns, identity_columns: identity }
}
