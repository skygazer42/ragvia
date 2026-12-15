'use client'

import { useEffect, useRef, useState } from 'react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { enterpriseOntologyApi } from '@/lib/api/enterprise-ontology'
import type { EnterpriseOntologyBindingPreviewView as BindingPreview } from '@/types/enterprise-ontology'
import { assetCategories, assetObjectId, getAssets, ontologyErrorText, type AssetCategory } from './ontology-model'
import type { AssetSelection } from './ontology-canvas-model'
import { OntologyProperties, OntologyRelations } from './ontology-objects'
import { OntologyBindings } from './ontology-bindings'
import { OntologyAssets } from './ontology-assets'
import { OntologyAssetFields } from './ontology-asset-fields'
import { OntologyDefinitionEditor } from './ontology-definition-editor'
import { OntologyInspector } from './ontology-inspector'
import { OntologyFunctionCandidates } from './ontology-function-candidates'
import type { OntologyController } from './use-ontology-workspace'
import styles from './ontology-canvas.module.css'

export type OntologyEditorTarget =
  { kind: 'asset'; asset: AssetSelection } | { kind: 'advanced' } | { kind: 'inspector' }

export function OntologyCanvasEditor({
  controller: c,
  target,
  onClose,
}: {
  controller: OntologyController
  target: OntologyEditorTarget
  onClose: () => void
}) {
  const [base] = useState(() => ({
    definition: c.definition,
    text: c.definitionText,
    session: c.sessionKey,
    workspace: c.workspace?.id,
    revision: c.workspace?.draft_revision,
    category: c.category,
    selected: c.selected,
    asset: c.selectedAsset,
  }))
  const [definition, setDefinition] = useState(base.definition)
  const [definitionText, setDefinitionText] = useState(target.kind === 'advanced' ? base.text : null)
  const [selection, setSelection] = useState<AssetSelection>(
    target.kind === 'asset'
      ? target.asset
      : { category: c.category, id: c.category === 'object_types' ? c.selected : c.selectedAsset },
  )
  const [objectTab, setObjectTab] = useState('properties')
  const [advanced, setAdvanced] = useState(target.kind === 'advanced')
  const [showDefinitions, setShowDefinitions] = useState(false)
  const [busy, setBusy] = useState('')
  const [issue, setIssue] = useState('')
  const [bindingResults, setBindingResults] = useState<BindingPreview[]>([])
  const lifetime = useRef(new AbortController())
  const current = useRef(c)
  useEffect(() => {
    current.current = c
  }, [c])
  useEffect(() => {
    const controller = new AbortController()
    lifetime.current = controller
    return () => controller.abort()
  }, [])
  function isCurrent() {
    const live = current.current
    return (
      live.sessionKey === base.session &&
      live.workspace?.id === base.workspace &&
      live.workspace?.draft_revision === base.revision &&
      live.definition === base.definition &&
      live.definitionText === base.text &&
      live.category === base.category &&
      live.selected === base.selected &&
      live.selectedAsset === base.asset
    )
  }
  const stale =
    c.sessionKey !== base.session ||
    c.workspace?.id !== base.workspace ||
    c.workspace?.draft_revision !== base.revision ||
    c.definition !== base.definition ||
    c.definitionText !== base.text ||
    c.category !== base.category ||
    c.selected !== base.selected ||
    c.selectedAsset !== base.asset
  const externalPending = c.unappliedDefinition && target.kind !== 'advanced'
  const blocked = Boolean(busy || c.busy || stale || externalPending)
  const selected = assetObjectId(definition, selection.category, selection.id) || c.selected
  const active = definition.object_types[selected]
  const asset = getAssets(definition, selection.category).find((item) => item.id === selection.id)
  const categoryLabel = assetCategories.find((item) => item.id === selection.category)!.label
  const title =
    target.kind === 'advanced'
      ? '高级定义'
      : target.kind === 'inspector'
        ? '属性与就绪度'
        : (asset?.label && selection.category !== 'bindings' ? asset.label : categoryLabel) + ' · 编辑'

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
  const local: OntologyController = {
    ...c,
    definition,
    definitionText,
    selected,
    active,
    objectIds: Object.keys(definition.object_types),
    category: selection.category,
    selectedAsset: selection.id,
    objectTab,
    busy: blocked ? busy || c.busy || '编辑上下文已变化' : '',
    unappliedDefinition: definitionText !== null || externalPending,
    setDefinitionText,
    setIssue,
    run,
    bindingResults,
    mutate: (next) => {
      setDefinition(next)
      setBindingResults([])
      setIssue('')
    },
    chooseAsset: (category: AssetCategory, id = '') =>
      setSelection({ category, id: id || getAssets(definition, category)[0]?.id || '' }),
    setObjectTab: (tab) => {
      setObjectTab(tab)
      c.setObjectTab(tab)
    },
    previewBindings: () => {
      void run('预检局部绑定', async () => {
        const result = await enterpriseOntologyApi.previewBindings(definition, {
          signal: lifetime.current.signal,
          headers: c.edoHeaders,
        })
        if (!lifetime.current.signal.aborted && isCurrent()) setBindingResults(result)
      })
    },
  }
  async function apply() {
    if (blocked) return
    if (selection.category === 'rules' && definitionText === null && target.kind === 'asset') {
      const rule = definition.rules?.[selection.id]
      if (!rule) return setIssue('请先填写规则名称并设置条件。')
      const incomplete = rule.conditions.findIndex(
        (item) => (item.operand ?? 'literal') === 'literal' && !String(item.value ?? '').trim(),
      )
      if (incomplete >= 0) return setIssue('请填写条件 ' + (incomplete + 1) + ' 的比较值。')
    }
    await run('校验并应用到草稿', async () => {
      const content = definitionText ?? JSON.stringify(definition)
      const next = await enterpriseOntologyApi.validateDefinition(
        { content, format: content.trimStart().startsWith('{') ? 'json' : 'yaml' },
        { signal: lifetime.current.signal },
      )
      if (lifetime.current.signal.aborted) return
      if (!isCurrent()) throw new Error('本体或草稿已变化，请关闭后重新打开编辑器。局部修改未应用。')
      if (c.workspace && next.ontology !== c.workspace.code) throw new Error('定义的本体标识与当前编辑版本不同')
      c.mutate(next)
      if (target.kind === 'advanced') c.setDefinitionText(null)
      const nextAsset = getAssets(next, selection.category).find((item) => item.id === selection.id)
      if (nextAsset) {
        c.chooseAsset(selection.category, selection.id)
        const objectId = assetObjectId(next, selection.category, selection.id)
        if (objectId) c.setSelected(objectId)
      } else {
        const first = Object.keys(next.object_types)[0] ?? ''
        c.chooseAsset('object_types', first)
        c.setSelected(first)
      }
      onClose()
    })
  }
  const objectTabs = [
    { id: 'properties', label: '属性与主键' },
    { id: 'relations', label: '关联关系' },
    { id: 'bindings', label: '数据绑定' },
  ]
  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
    >
      <DialogContent className={styles.dialog}>
        <DialogHeader className={styles.dialogHeader}>
          <DialogTitle>{title}</DialogTitle>
          <DialogDescription>修改先保留在此弹窗，应用后进入工作台草稿；再由顶栏保存修改。</DialogDescription>
        </DialogHeader>
        <div className={styles.dialogBody}>
          {stale && (
            <p role="alert" className={styles.error}>
              本体、选定资产或草稿已变化，不能应用此次编辑。请关闭后重新打开。
            </p>
          )}
          {externalPending && (
            <p role="alert" className={styles.error}>
              高级定义有未应用的修改。请先关闭并进入「高级定义」处理。
            </p>
          )}
          {issue && (
            <p role="alert" className={styles.error}>
              {issue}
            </p>
          )}
          {busy && (
            <p role="status" className={styles.notice}>
              {busy}…
            </p>
          )}
          <fieldset className={styles.fieldGroup} disabled={blocked}>
            {target.kind !== 'advanced' && (
              <div className={styles.editorTabs} aria-label="编辑内容">
                {selection.category === 'object_types' &&
                  target.kind !== 'inspector' &&
                  objectTabs.map((tab) => (
                    <Button
                      key={tab.id}
                      size="sm"
                      variant={!advanced && objectTab === tab.id ? 'secondary' : 'ghost'}
                      aria-pressed={!advanced && objectTab === tab.id}
                      onClick={() => {
                        setAdvanced(false)
                        setObjectTab(tab.id)
                        c.setObjectTab(tab.id)
                      }}
                    >
                      {tab.label}
                    </Button>
                  ))}
                {selection.category !== 'object_types' && target.kind !== 'inspector' && (
                  <Button
                    size="sm"
                    variant={!advanced ? 'secondary' : 'ghost'}
                    aria-pressed={!advanced}
                    onClick={() => setAdvanced(false)}
                  >
                    基本定义
                  </Button>
                )}
                <Button
                  size="sm"
                  variant={advanced ? 'secondary' : 'ghost'}
                  aria-pressed={advanced}
                  onClick={() => setAdvanced(!advanced)}
                >
                  高级定义
                </Button>
              </div>
            )}
            {advanced ? (
              <OntologyDefinitionEditor controller={local} showActions={false} />
            ) : target.kind === 'inspector' ? (
              <div className={styles.inspectorPanel}>
                <OntologyInspector controller={local} />
              </div>
            ) : selection.category === 'object_types' ? (
              active ? (
                <>
                  <label>
                    对象显示名
                    <Input
                      value={active.label ?? ''}
                      disabled={local.unappliedDefinition}
                      onChange={(event) =>
                        local.mutate({
                          ...definition,
                          object_types: {
                            ...definition.object_types,
                            [selected]: { ...active, label: event.target.value || null },
                          },
                        })
                      }
                    />
                  </label>
                  {objectTab === 'properties' && <OntologyProperties controller={local} />}
                  {objectTab === 'relations' && <OntologyRelations controller={local} objectOnly />}
                  {objectTab === 'bindings' && <OntologyBindings controller={local} scope="object" />}
                </>
              ) : (
                <p className={styles.notice}>请先新建业务对象，或在高级定义中导入对象。</p>
              )
            ) : selection.category === 'relations' ? (
              <OntologyRelations controller={local} />
            ) : selection.category === 'bindings' ? (
              <OntologyBindings controller={local} scope="selected" />
            ) : (
              <>
                <fieldset className={styles.fieldGroup} disabled={local.unappliedDefinition}>
                  <OntologyAssetFields controller={local} />
                </fieldset>
                {!asset && selection.category !== 'rules' && (
                  <p className={styles.notice}>
                    尚未定义{categoryLabel}。在「高级定义」中添加配置，应用后即可在画布与目录中定位。
                  </p>
                )}
                <details className={styles.identity} onToggle={(event) => setShowDefinitions(event.currentTarget.open)}>
                  <summary>查看{categoryLabel}定义清单</summary>
                  {showDefinitions && <OntologyAssets controller={local} />}
                </details>
              </>
            )}
            {target.kind === 'asset' && (
              <details className={styles.identity}>
                <summary>查看资产标识</summary>
                <code>
                  {selection.category === 'bindings'
                    ? definition.bindings[Number(selection.id)]?.asset_id || '新绑定'
                    : selection.id || '新配置'}
                </code>
              </details>
            )}
          </fieldset>
        </div>
        <footer className={styles.dialogFooter}>
          <p>应用仅更新当前草稿，不会保存或生成运行版本。</p>
          <Button variant="outline" onClick={onClose}>
            取消
          </Button>
          <Button
            disabled={blocked || (!advanced && selection.category === 'rules' && !asset && target.kind === 'asset')}
            onClick={() => void apply()}
          >
            校验并应用到草稿
          </Button>
        </footer>
      </DialogContent>
    </Dialog>
  )
}

export function OntologyCandidatesDialog({
  controller: c,
  onClose,
}: {
  controller: OntologyController
  onClose: () => void
}) {
  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
    >
      <DialogContent className={styles.dialog}>
        <DialogHeader className={styles.dialogHeader}>
          <DialogTitle>函数候选</DialogTitle>
          <DialogDescription>
            候选生成、保存、测试与审核各自写入服务端。关闭此窗口不会撤销已经保存的操作。
          </DialogDescription>
        </DialogHeader>
        <div className={styles.dialogBody}>
          <OntologyFunctionCandidates
            key={`${c.sessionKey}:${c.workspace?.id}:${c.workspace?.draft_revision}`}
            controller={c}
          />
        </div>
        <footer className={styles.dialogFooter}>
          <p>审核应用后，仍由顶栏生成运行版本。</p>
          <Button variant="outline" onClick={onClose}>
            关闭
          </Button>
        </footer>
      </DialogContent>
    </Dialog>
  )
}
