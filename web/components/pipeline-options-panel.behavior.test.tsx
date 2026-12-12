// @vitest-environment happy-dom

import React, { act, useState } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { NextIntlClientProvider } from 'next-intl'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { PipelineOptionsProvider } from '@/contexts/pipeline-options-context'
import commonMessages from '@/i18n/messages/zh-CN/common'
import type { DocumentPipelineOptions } from '@/types'
import { PipelineOptionsPanel } from './pipeline-options-panel'

let container: HTMLDivElement
let root: Root

function DatasetDraft() {
  const [options, setOptions] = useState<DocumentPipelineOptions>({
    kg_enabled: false,
    governance_enabled: false,
    chunk_vector_enabled: true,
    chunk_size: 2345,
    chunk_strategy_params: { child_ratio: 0.3 },
  })
  return (
    <>
      <PipelineOptionsPanel
        compact
        layout="dataset"
        enabled
        hideEnabledToggle
        value={options}
        onOptionChange={(key, value) => setOptions((current) => ({ ...current, [key]: value }))}
      />
      <output>{JSON.stringify(options)}</output>
    </>
  )
}

describe('pipeline option disclosures', () => {
  beforeEach(() => {
    ;(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true
    localStorage.clear()
    container = document.createElement('div')
    document.body.appendChild(container)
    root = createRoot(container)
  })

  afterEach(() => {
    act(() => root.unmount())
    container.remove()
    localStorage.clear()
  })

  it.each([undefined, 'panel', 'form'] as const)(
    'only collapses index presets in the form layout (layout=%s)',
    async (layout) => {
      await act(async () => {
        root.render(
          <NextIntlClientProvider locale="zh-CN" messages={commonMessages}>
            <PipelineOptionsProvider>
              <PipelineOptionsPanel compact enabled hideEnabledToggle layout={layout} />
            </PipelineOptionsProvider>
          </NextIntlClientProvider>,
        )
      })

      const indexPreset = container.querySelector('[aria-label="索引模式"]')!
      expect(indexPreset).not.toBeNull()
      const disclosure = indexPreset.closest('details')
      if (layout === 'form') {
        expect(disclosure?.querySelector('summary')?.textContent).toBe('索引模式')
        expect(disclosure?.open).toBe(false)
      } else {
        expect(disclosure).toBeNull()
      }
      for (const details of container.querySelectorAll('details')) {
        expect(details.firstElementChild?.tagName).toBe('SUMMARY')
      }
      expect(container.textContent).toContain('高级治理参数')
    },
  )

  it('keeps dataset drafts and dependent controls intact when groups are collapsed and reopened', async () => {
    await act(async () => {
      root.render(
        <NextIntlClientProvider locale="zh-CN" messages={commonMessages}>
          <PipelineOptionsProvider>
            <DatasetDraft />
          </PipelineOptionsProvider>
        </NextIntlClientProvider>,
      )
    })
    const graph = [...container.querySelectorAll('details')].find(
      (details) => details.querySelector('summary')?.textContent === '知识图谱',
    )!
    expect(graph.open).toBe(false)
    const entity = graph.querySelector<HTMLButtonElement>('[aria-label="切换实体检索"]')!
    expect(entity.disabled).toBe(true)
    await act(async () => {
      graph.open = true
      graph.querySelector<HTMLButtonElement>('[aria-label="切换抽取实体与关系"]')!.click()
    })
    expect(entity.disabled).toBe(false)
    await act(async () => entity.click())
    await act(async () => {
      graph.open = false
      graph.open = true
    })
    expect(JSON.parse(container.querySelector('output')!.textContent!)).toEqual({
      kg_enabled: true,
      entity_vector_enabled: true,
      governance_enabled: false,
      chunk_vector_enabled: true,
      chunk_size: 2345,
      chunk_strategy_params: { child_ratio: 0.3 },
    })
    expect(entity.getAttribute('aria-checked')).toBe('true')
    const cleanup = container.querySelector<HTMLButtonElement>('[aria-label="切换清理目录行"]')!
    expect(cleanup.disabled).toBe(true)
    expect(container.querySelector<HTMLButtonElement>('[aria-label="切换解析失败时更换解析器"]')!.disabled).toBe(false)
  })

  it('previews a dataset preset before applying the complete patch to its controlled draft', async () => {
    await act(async () => {
      root.render(
        <NextIntlClientProvider locale="zh-CN" messages={commonMessages}>
          <PipelineOptionsProvider>
            <DatasetDraft />
          </PipelineOptionsProvider>
        </NextIntlClientProvider>,
      )
    })
    const before = container.querySelector('output')!.textContent
    const select = container.querySelector<HTMLButtonElement>('[aria-label="处理预设"]')!
    await act(async () => select.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true })))
    const preset = [...document.querySelectorAll<HTMLElement>('[role="option"]')].find(
      (option) => option.textContent === '完整处理',
    )!
    await act(async () => {
      preset.focus()
      preset.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
    })
    expect(container.querySelector('output')!.textContent).toBe(before)
    expect(container.textContent).toContain('将应用：完整处理')
    const apply = [...container.querySelectorAll<HTMLButtonElement>('button')].find(
      (button) => button.textContent === '应用',
    )!
    await act(async () => apply.click())
    expect(JSON.parse(container.querySelector('output')!.textContent!)).toMatchObject({
      governance_enabled: true,
      persist_parsed_content: true,
      parse_fallback_enabled: true,
      near_dedup_enabled: true,
      embedding_context_prefix_enabled: true,
      chunk_vector_enabled: true,
      bm25_index_enabled: true,
      kg_enabled: true,
      event_vector_enabled: true,
      entity_vector_enabled: true,
      chunk_size: 900,
      chunk_overlap: 200,
      chunk_merge_small_min_chars: 160,
      chunk_strategy_params: { child_ratio: 0.3 },
    })
    expect(container.textContent).not.toContain('将应用：完整处理')
  })
})
