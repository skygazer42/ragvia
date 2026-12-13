// @vitest-environment happy-dom

import React, { act, type ComponentProps } from 'react'
import { createRoot } from 'react-dom/client'
import { expect, it, vi } from 'vitest'
import type { Document } from '@/types/documents'
import { KnowledgeDocumentsPanel } from './knowledge-documents-panel'

const badge = vi.hoisted(() => vi.fn(() => null))
vi.mock('@/i18n/navigation', () => ({ Link: 'a' }))
vi.mock('@/components/ui/file-type-icon', () => ({ FileTypeBadge: badge }))
vi.mock('@/components/documents/document-operations-panel', () => ({ DocumentOperationsPanel: () => null }))
vi.mock('@/components/knowledge/knowledge-inspector', () => ({ KnowledgeInspector: () => null }))
vi.mock('next-intl', () => {
  const translate = (key: string) => key
  return { useTranslations: () => translate }
})

const documents: Document[] = Array.from({ length: 50 }, (_, index) => ({
  id: String(index),
  filename: '报告' + index + '.pdf',
  file_type: 'pdf',
  file_size: 1038,
  status: 'completed',
  processing_progress: 100,
  processing_attempts: 1,
  chunk_count: 1,
  total_characters: 328,
  publication_status: 'published',
  created_at: '2026-04-29T00:00:00Z',
  updated_at: '2026-04-29T00:00:00Z',
}))

function panelProps(): ComponentProps<typeof KnowledgeDocumentsPanel> {
  return {
    documents,
    datasets: [],
    datasetLabelById: {},
    totalDocumentsCount: documents.length,
    page: 1,
    pageCount: 1,
    pageSize: 50,
    onPageChange: vi.fn(),
    onPageSizeChange: vi.fn(),
    isLoading: false,
    isPlaceholderData: false,
    hasActiveFilters: false,
    showImportIntro: false,
    onImportSource: vi.fn(),
    onFilesDrop: vi.fn(),
    onClearFilters: vi.fn(),
    onSwitchToAllDatasets: vi.fn(),
    onImport: vi.fn(),
    onRefresh: vi.fn(),
    selectedDocIds: [],
    selectedSet: new Set(),
    setSelectedDocIds: vi.fn(),
    toggleDocSelection: vi.fn(),
    toggleSelectAllVisible: vi.fn(),
    allVisibleSelected: false,
    batchDeleteOpen: false,
    setBatchDeleteOpen: vi.fn(),
    batchDeleteError: null,
    batchDeleting: false,
    confirmBatchDelete: vi.fn(),
    batchLifecycleWorking: false,
    batchReingestWorking: false,
    runBatchReingest: vi.fn(),
    runBatchLifecycle: vi.fn(),
    anySelectedDisabled: false,
    anySelectedEnabled: false,
    anySelectedArchived: false,
    anySelectedNotArchived: false,
    deleteDocument: vi.fn(),
    onOpenDocument: vi.fn(),
    onPeek: vi.fn(),
    operationsOpen: false,
    setOperationsOpen: vi.fn(),
    inspectorRailVisible: false,
    inspectorSheetOpen: false,
    onInspectorSheetOpenChange: vi.fn(),
    onInspectorRailOpenChange: vi.fn(),
  }
}

it('updates only affected document rows on selection, inspection and a background refresh', () => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  const container = document.createElement('div')
  document.body.appendChild(container)
  const root = createRoot(container)
  const props = panelProps()
  const render = (next = props) => act(() => root.render(<KnowledgeDocumentsPanel {...next} />))
  try {
    render()
    expect(container.querySelectorAll('[data-document-row]')).toHaveLength(50)
    const row = container.querySelector<HTMLTableRowElement>('[data-document-row="18"]')!
    act(() => row.querySelector<HTMLButtonElement>('[role="checkbox"]')!.click())
    expect(props.toggleDocSelection).toHaveBeenCalledWith('18')
    badge.mockClear()
    const selectedDocIds = ['18']
    const selected = { ...props, selectedDocIds, selectedSet: new Set(selectedDocIds) }
    render(selected)
    expect(row.dataset.selected).toBe('true')
    expect(badge).toHaveBeenCalledTimes(1)
    badge.mockClear()
    act(() => row.click())
    expect(row.dataset.inspected).toBe('true')
    expect(container.querySelectorAll('[data-inspected="true"]')).toHaveLength(1)
    expect(badge).toHaveBeenCalledTimes(2)
    badge.mockClear()
    render({
      ...selected,
      documents: documents.map((doc) => (doc.id === '18' ? { ...doc, filename: '已更名.pdf' } : doc)),
    })
    const filename = row.querySelector<HTMLButtonElement>('button[title="已更名.pdf"]')!
    act(() => filename.click())
    expect(props.onOpenDocument).toHaveBeenCalledWith('18')
    expect(badge).toHaveBeenCalledTimes(1)
  } finally {
    act(() => root.unmount())
    container.remove()
    vi.unstubAllGlobals()
  }
})
