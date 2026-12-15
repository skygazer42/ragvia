'use client'

import { useRef, useState } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { enterpriseOntologyApi } from '@/lib/api/enterprise-ontology'
import type { EnterpriseOntologySnapshot as Snapshot } from '@/types/enterprise-ontology'
import styles from './enterprise-ontology-snapshots.module.css'

const displayTime = (value: string) => new Date(value).toLocaleString('zh-CN', { hour12: false })

export function OntologySnapshots({
  ontologyId,
  versionId,
  sessionKey,
  value,
  onChange,
  busy,
  canCapture,
}: {
  ontologyId: string
  versionId: string
  sessionKey: string
  value: Snapshot | null
  onChange: (snapshot: Snapshot | null) => void
  busy: boolean
  canCapture: boolean
}) {
  const [open, setOpen] = useState(false)
  const [creating, setCreating] = useState(false)
  const [label, setLabel] = useState('')
  const [at, setAt] = useState('')
  const [filter, setFilter] = useState('')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const request = useRef('')
  const client = useQueryClient()
  const scope = ['ontology-data-snapshots', sessionKey, ontologyId, versionId]
  const snapshots = useQuery({
    queryKey: [...scope, filter],
    queryFn: ({ signal }) =>
      enterpriseOntologyApi.listSnapshots(ontologyId, versionId, filter ? new Date(filter).toISOString() : undefined, {
        signal,
      }),
    enabled: open && !creating,
    retry: false,
  })
  function choose(next: Snapshot | null) {
    onChange(next)
    setOpen(false)
    setCreating(false)
    setError('')
  }
  async function capture() {
    if (!label.trim() || saving) return
    setSaving(true)
    setError('')
    request.current ||= crypto.randomUUID()
    try {
      const saved = await enterpriseOntologyApi.captureSnapshot(ontologyId, versionId, {
        label: label.trim(),
        request_id: request.current,
        ...(at ? { observed_at: new Date(at).toISOString() } : {}),
      })
      request.current = ''
      setLabel('')
      setAt('')
      setFilter('')
      choose(saved)
      await client.invalidateQueries({ queryKey: scope })
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '保存失败，请检查数据绑定。')
    } finally {
      setSaving(false)
    }
  }
  return (
    <>
      <Button
        variant="outline"
        size="sm"
        type="button"
        disabled={busy || saving}
        className={styles.timeButton}
        title={value ? displayTime(value.observed_at) : '选择或保存数据快照'}
        onClick={() => setOpen(true)}
      >
        <span>{value ? '快照 · ' + value.label : '实时数据'}</span>
        <span>切换</span>
      </Button>
      <Dialog
        open={open}
        onOpenChange={(show) => {
          if (!saving) {
            setOpen(show)
            setCreating(false)
            setError('')
          }
        }}
      >
        <DialogContent className={styles.dialog}>
          <DialogHeader>
            <DialogTitle>{creating ? '保存当前快照' : '数据时间'}</DialogTitle>
            <DialogDescription>
              {creating
                ? '保存当前版本已绑定的表格及增量分片。保存后可切回查看，实时数据不受影响。'
                : '快照按业务时间从新到旧排列。切换后会清空本次追问记录。'}
            </DialogDescription>
          </DialogHeader>
          {creating ? (
            <div className={styles.form}>
              <label>
                快照名称
                <Input
                  value={label}
                  maxLength={120}
                  disabled={saving}
                  placeholder="例如 12 月结账台账"
                  onChange={(e) => {
                    request.current = ''
                    setLabel(e.target.value)
                  }}
                />
              </label>
              <label>
                业务时间（可选）
                <Input
                  type="datetime-local"
                  value={at}
                  disabled={saving}
                  onChange={(e) => {
                    request.current = ''
                    setAt(e.target.value)
                  }}
                />
              </label>
              <p>默认使用当前时间。只有台账本身对应历史时点时，才填写过去的业务时间。实际保存时间会另行记录。</p>
              {error && <p role="alert">{error}</p>}
              <div className={styles.actions}>
                <Button variant="outline" disabled={saving} onClick={() => setCreating(false)}>
                  返回
                </Button>
                <Button disabled={!label.trim() || saving} onClick={() => void capture()}>
                  {saving ? '正在保存…' : '保存并使用'}
                </Button>
              </div>
            </div>
          ) : (
            <>
              <div className={styles.actions}>
                <label>
                  截至时间
                  <Input type="datetime-local" value={filter} onChange={(e) => setFilter(e.target.value)} />
                </label>
                <Button type="button" variant="outline" disabled={!canCapture} onClick={() => setCreating(true)}>
                  保存当前快照
                </Button>
              </div>
              {!canCapture && <p>快照适用于已登记的表格数据源。在线数据库请先导入历史台账。</p>}
              <div className={styles.list}>
                <button type="button" aria-pressed={!value} onClick={() => choose(null)}>
                  实时数据 <small>使用最新可读数据</small>
                </button>
                {snapshots.isFetching ? (
                  <p role="status">正在读取快照…</p>
                ) : snapshots.isError ? (
                  <p role="alert">
                    无法读取快照。
                    <Button variant="ghost" onClick={() => void snapshots.refetch()}>
                      重试
                    </Button>
                  </p>
                ) : snapshots.data?.length ? (
                  snapshots.data.map((item) => (
                    <button
                      type="button"
                      key={item.id}
                      aria-pressed={item.id === value?.id}
                      onClick={() => choose(item)}
                    >
                      <strong>{item.label}</strong>
                      <span>业务时间 {displayTime(item.observed_at)}</span>
                      <small>
                        {item.table_count} 张表 · 保存于 {displayTime(item.captured_at)}
                      </small>
                    </button>
                  ))
                ) : (
                  <p>{filter ? '此时间之前暂无快照' : '此运行版本暂无快照'}</p>
                )}
              </div>
            </>
          )}
        </DialogContent>
      </Dialog>
    </>
  )
}
