'use client'

import { useEffect, useMemo, useReducer, useState } from 'react'
import { Plus, Braces, PanelLeftOpen, Info, ChevronDown, MoreHorizontal, PanelLeftClose } from '@/components/icons'
import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { OntologyDirectory } from './ontology-directory'
import { NewOntologyObjectDialog } from './ontology-objects'
import { OntologyCanvas } from './ontology-canvas'
import { OntologyCanvasEditor, OntologyCandidatesDialog, type OntologyEditorTarget } from './ontology-canvas-editor'
import { deriveCanvasModel, type AssetSelection } from './ontology-canvas-model'
import { canvasReducer, canvasStorageKey, defaultCanvasView, parseCanvasView } from './ontology-canvas-state'
import { assetCategories, getAssets } from './ontology-model'
import type { OntologyController } from './use-ontology-workspace'
import styles from './ontology-canvas.module.css'

export function OntologyModeling({ controller: c }: { controller: OntologyController }) {
  const scope = canvasStorageKey(c.sessionKey, c.workspace?.id ?? '__new__')
  return <ModelingCanvas key={scope} controller={c} storageKey={scope} />
}

function ModelingCanvas({ controller: c, storageKey }: { controller: OntologyController; storageKey: string }) {
  const [state, dispatch] = useReducer(canvasReducer, { view: defaultCanvasView(), history: [], restored: false })
  const [storageIssue, setStorageIssue] = useState('')
  const [editor, setEditor] = useState<OntologyEditorTarget | null>(null)
  const [candidates, setCandidates] = useState(false)
  const [creating, setCreating] = useState(false)
  const [locate, setLocate] = useState<AssetSelection | null>(null)
  const model = useMemo(() => deriveCanvasModel(c.definition, c.assets.data), [c.definition, c.assets.data])
  const selection = { category: c.category, id: c.category === 'object_types' ? c.selected : c.selectedAsset }
  const selectedNode = model.nodes.find(
    (node) => node.asset.category === selection.category && node.asset.id === selection.id,
  )
  const categoryLabel = assetCategories.find((item) => item.id === c.category)!.label

  useEffect(() => {
    let view = defaultCanvasView()
    try {
      const stored = window.localStorage.getItem(storageKey)
      view = parseCanvasView(stored)
      if (!stored && window.matchMedia('(max-width: 760px)').matches) view.libraryCollapsed = true
    } catch {
      setStorageIssue('浏览器无法保存画布偏好，本次视图仍可正常使用。')
    }
    dispatch({ type: 'restore', view })
  }, [storageKey])
  useEffect(() => {
    if (!state.restored) return
    try {
      window.localStorage.setItem(storageKey, JSON.stringify(state.view))
    } catch {
      setStorageIssue('浏览器无法保存画布偏好，本次视图仍可正常使用。')
    }
  }, [state.restored, state.view, storageKey])

  function edit(asset: AssetSelection) {
    c.chooseAsset(asset.category, asset.id)
    setEditor({ kind: 'asset', asset })
  }
  return (
    <div className={styles.modeling} data-ontology-canvas>
      <OntologyDirectory
        className={styles.library}
        hidden={state.view.libraryCollapsed}
        controller={c}
        onCollapse={() => dispatch({ type: 'library' })}
        onSelect={(asset) => {
          setLocate({ ...asset })
          if (window.matchMedia('(max-width: 760px)').matches) dispatch({ type: 'library' })
        }}
      />
      <div className={styles.main}>
        <div className={styles.toolbar}>
          <Button
            variant="ghost"
            size="iconSm"
            aria-label={state.view.libraryCollapsed ? '展开资产目录' : '收起资产目录'}
            title="资产目录"
            onClick={() => dispatch({ type: 'library' })}
          >
            {state.view.libraryCollapsed ? <PanelLeftOpen aria-hidden="true" /> : <PanelLeftClose aria-hidden="true" />}
          </Button>
          <div className={styles.toolbarTitle}>
            <h2>业务语义</h2>
            <span>/ 分层视图</span>
          </div>
          <div className={styles.toolbarActions}>
            <div className={styles.desktopTools}>
              <Button variant="ghost" size="sm" onClick={() => edit(selection)}>
                编辑{categoryLabel}
              </Button>
              <Button variant="ghost" size="sm" onClick={() => setCandidates(true)}>
                <Braces aria-hidden="true" />
                函数候选
              </Button>
              <Button
                variant="ghost"
                size="iconSm"
                aria-label="高级定义"
                title="高级定义"
                onClick={() => setEditor({ kind: 'advanced' })}
              >
                <Braces aria-hidden="true" />
              </Button>
              <Button
                variant="ghost"
                size="iconSm"
                aria-label="查看属性与就绪度"
                title="属性与就绪度"
                onClick={() => setEditor({ kind: 'inspector' })}
              >
                <Info aria-hidden="true" />
              </Button>
            </div>
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button
                  variant="ghost"
                  size="iconSm"
                  className={styles.moreTools}
                  aria-label="更多建模操作"
                  title="更多建模操作"
                >
                  <MoreHorizontal aria-hidden="true" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className={styles.mobileMenu}>
                <DropdownMenuItem onSelect={() => edit(selection)}>编辑{categoryLabel}</DropdownMenuItem>
                <DropdownMenuItem onSelect={() => setCandidates(true)}>函数候选</DropdownMenuItem>
                <DropdownMenuItem onSelect={() => setEditor({ kind: 'advanced' })}>高级定义</DropdownMenuItem>
                <DropdownMenuItem onSelect={() => setEditor({ kind: 'inspector' })}>查看属性与就绪度</DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button size="sm" variant="outline">
                  <Plus aria-hidden="true" />
                  添加 / 配置
                  <ChevronDown aria-hidden="true" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end">
                <DropdownMenuItem
                  disabled={Boolean(c.busy) || c.unappliedDefinition}
                  onSelect={() => setCreating(true)}
                >
                  新建对象
                </DropdownMenuItem>
                <DropdownMenuItem
                  disabled={Boolean(c.busy) || c.unappliedDefinition || !c.objectIds.length}
                  onSelect={() => setEditor({ kind: 'asset', asset: { category: 'rules', id: '' } })}
                >
                  新建规则
                </DropdownMenuItem>
                {assetCategories
                  .filter((item) => item.id !== 'object_types')
                  .map((category) => (
                    <DropdownMenuItem
                      key={category.id}
                      onSelect={() =>
                        edit({ category: category.id, id: getAssets(c.definition, category.id)[0]?.id ?? '' })
                      }
                    >
                      {category.label}
                    </DropdownMenuItem>
                  ))}
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
        </div>
        <OntologyCanvas
          model={model}
          state={state}
          dispatch={dispatch}
          selection={selection}
          onEdit={edit}
          locate={locate}
          status={storageIssue || (selectedNode ? `${selectedNode.label} · ${selectedNode.kind}` : categoryLabel)}
        />
      </div>
      {editor && (
        <OntologyCanvasEditor
          key={JSON.stringify(editor)}
          controller={c}
          target={editor}
          onClose={() => setEditor(null)}
        />
      )}
      {candidates && <OntologyCandidatesDialog controller={c} onClose={() => setCandidates(false)} />}
      <NewOntologyObjectDialog controller={c} open={creating} onOpenChange={setCreating} />
    </div>
  )
}
