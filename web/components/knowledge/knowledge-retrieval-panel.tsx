'use client'

import { useTranslations } from 'next-intl'
import { AlertCircle, Check, Clock, RefreshCw } from '@/components/icons'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Badge, type BadgeProps } from '@/components/ui/badge'
import { LoadingButton } from '@/components/ui/loading-button'
import { useIndexAudit } from '@/hooks/use-index-audit'
import { detachPromise } from '@/lib/utils'
import type { IndexAuditResponse } from '@/types/observability'

type KnowledgeRetrievalPanelProps = {
  selectedDatasetId?: string
  selectedDocumentIds?: string[]
  scopeLabel?: string
  aggregateDocuments?: number
  aggregateChunks?: number
}

const channelNames: Record<string, string> = {
  vector: '向量',
  bm25: 'BM25',
  kg: '知识图谱',
  event_vector: '事件向量',
  entity_vector: '实体向量',
}

const statusNames: Record<string, string> = {
  ready: '已就绪',
  disabled: '已停用',
  skipped: '已跳过',
  error: '异常',
  pending: '等待中',
  processing: '处理中',
  unknown: '未知',
}

type AuditStatus = { label: string; variant: BadgeProps['variant'] }

function auditResult(audit: IndexAuditResponse): AuditStatus {
  const channels = audit.index_channels
  if (audit.vector_id_missing || audit.vector_ids_missing_in_backend || channels?.required_error_documents ||
    channels?.required_error_channels) {
    return { label: '发现索引错误', variant: 'destructive' }
  }
  if (audit.milvus_orphan_ids_sample.length) return { label: '发现孤立向量', variant: 'warning' }
  if (channels?.required_pending_documents || channels?.required_pending_channels) {
    return { label: '索引同步中', variant: 'info' }
  }
  if (audit.active_documents === 0) return { label: '无可审计文档', variant: 'secondary' }
  if (channels?.documents_using_legacy_fallback) return { label: '含兼容记录', variant: 'warning' }
  if (!channels || channels.ready_documents !== audit.active_documents) {
    return { label: '通道状态未知', variant: 'secondary' }
  }
  return { label: '正常运行', variant: 'success' }
}

function ChannelResults({ audit }: Readonly<{ audit: IndexAuditResponse }>) {
  const counts = audit.index_channels?.status_counts_by_channel ?? {}
  const legacy = audit.index_channels?.legacy_by_channel ?? {}
  const channels = new Set([...Object.keys(counts), ...Object.keys(legacy)])

  return (
    <section className="space-y-2">
      <h3 className="text-sm font-medium">索引通道</h3>
      {channels.size === 0 ? <p className="text-sm text-muted-foreground">暂无通道明细</p> : null}
      <dl className="divide-y divide-border">
        {Array.from(channels, (channel) => {
          const records = counts[channel] ?? {}
          const items = Object.entries(records)
            .filter(([, count]) => count > 0)
            .map(([state, count]) => `${statusNames[state] ?? state} ${count.toLocaleString()}`)
          if (legacy[channel]) items.push(`兼容记录 ${legacy[channel].toLocaleString()}`)
          const ready = records.ready > 0 && items.length === 1
          return (
            <div key={channel} className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 py-3 text-sm">
              <dt className="flex min-w-0 items-center gap-2">
                {records.error > 0 ? (
                  <AlertCircle className="size-4 shrink-0 text-destructive" aria-hidden="true" />
                ) : ready ? (
                  <Check className="size-4 shrink-0 text-success" aria-hidden="true" />
                ) : (
                  <Clock className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                )}
                {channelNames[channel] ?? channel}
              </dt>
              <dd className="text-muted-foreground tabular-nums">{items.join(' · ') || '未知'}</dd>
            </div>
          )
        })}
      </dl>
    </section>
  )
}

function AuditDetails({ audit }: Readonly<{ audit: IndexAuditResponse }>) {
  const t = useTranslations('KnowledgeRetrievalPanel')
  const details = [
    ['向量后端', audit.vector_backend],
    ['缺失向量标识', audit.vector_id_missing.toLocaleString()],
    ['向量库缺失', audit.vector_ids_missing_in_backend.toLocaleString()],
    ['已采样向量', audit.milvus_ids_sampled.toLocaleString()],
    ['孤立向量样本', audit.milvus_orphan_ids_sample.length.toLocaleString()],
  ]
  const samples = [
    [t('samples.missingInBackend'), audit.vector_ids_missing_in_backend_sample],
    [t('samples.orphanIds'), audit.milvus_orphan_ids_sample],
  ] as const

  return (
    <details className="border-t border-border text-sm" open={samples.some(([, ids]) => ids.length > 0)}>
      <summary className="cursor-pointer py-3 font-medium focus-ring">索引明细</summary>
      <dl className="space-y-2">
        {details.map(([label, value]) => (
          <div key={label} className="flex justify-between gap-4">
            <dt className="text-muted-foreground">{label}</dt>
            <dd className="text-right tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
      {samples.map(([title, ids]) =>
        ids.length ? (
          <div key={title} className="mt-4 space-y-2">
            <h4 className="font-medium">{title}</h4>
            <pre className="max-h-48 overflow-auto rounded-md bg-muted p-3 text-xs leading-5">{ids.join('\n')}</pre>
          </div>
        ) : null,
      )}
    </details>
  )
}

export function KnowledgeRetrievalPanel({
  selectedDatasetId,
  selectedDocumentIds,
  scopeLabel,
  aggregateDocuments,
  aggregateChunks,
}: Readonly<KnowledgeRetrievalPanelProps>) {
  const t = useTranslations('KnowledgeRetrievalPanel')
  const {
    indexAudit: audit,
    indexAuditError,
    indexAuditLoading,
    indexAuditHasDocumentScope,
    indexAuditReconcileState: repair,
    runIndexAudit,
    reconcileIndexAudit,
  } = useIndexAudit({ selectedDatasetId, selectedDocumentIds })
  const aggregate = !selectedDatasetId && (aggregateDocuments !== undefined || aggregateChunks !== undefined)
  const metrics = audit
    ? [['文档总数', audit.active_documents], ['分片总数', audit.active_chunks], ['已检查向量', audit.vector_ids_checked]] as const
    : aggregate ? [['文档总数', aggregateDocuments], ['分片总数', aggregateChunks]] as const : []
  const result = audit ? auditResult(audit) : null

  return (
    <div className="min-w-0 space-y-6 [overflow-wrap:anywhere]">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0 flex-1 space-y-2">
          <h3 className="text-base font-medium">{scopeLabel || selectedDatasetId || '全部数据集'}</h3>
          <div role="status">
            {indexAuditLoading ? (
              <Badge variant="info">检查中</Badge>
            ) : indexAuditError ? (
              <Badge variant="destructive">检查失败</Badge>
            ) : result ? (
              <Badge variant={result.variant}>{result.label}</Badge>
            ) : (
              <Badge variant="secondary">{aggregate ? '聚合数据（未审计）' : '尚未检查'}</Badge>
            )}
          </div>
        </div>
        {selectedDatasetId ? (
          <LoadingButton
            loading={indexAuditLoading}
            variant={audit ? 'outline' : 'default'}
            onClick={() => detachPromise(runIndexAudit())}
          >
            <RefreshCw className="size-4" aria-hidden="true" />
            {indexAuditError ? '重试' : audit ? '重新检查' : t('actions.run')}
          </LoadingButton>
        ) : null}
      </div>
      {indexAuditError ? (
        <Alert variant="destructive" role="alert"><AlertDescription>{indexAuditError}</AlertDescription></Alert>
      ) : null}
      {metrics.length > 0 ? (
        <section className="border-y border-border py-4">
          {audit && (indexAuditError || indexAuditLoading) ? (
            <p className="mb-3 text-xs text-muted-foreground">上次检查结果</p>
          ) : null}
          <dl className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,6rem),1fr))] gap-4">
            {metrics.map(([label, value]) => (
              <div key={label}>
                <dt className="text-xs text-muted-foreground">{label}</dt>
                <dd className="mt-1 text-lg font-medium tabular-nums">{value?.toLocaleString() ?? '未返回'}</dd>
              </div>
            ))}
          </dl>
        </section>
      ) : null}
      {!selectedDatasetId ? <p className="text-sm text-muted-foreground">{t('empty.waitingForDataset')}</p> : null}
      {audit ? (
        <>
          <ChannelResults audit={audit} />
          <AuditDetails audit={audit} />
        </>
      ) : null}
      {indexAuditHasDocumentScope && selectedDatasetId ? (
        <section className="space-y-3 border-t border-border pt-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-sm font-medium">当前文档</h3>
            <LoadingButton
              loading={repair.status === 'loading'}
              variant="outline"
              onClick={() => detachPromise(reconcileIndexAudit())}
            >
              修复索引
            </LoadingButton>
          </div>
          {repair.status !== 'idle' ? (
            <p role={repair.status === 'error' ? 'alert' : 'status'} className="text-sm text-muted-foreground">
              {repair.message}
              {repair.backendStatus ? <span className="ml-2">{statusNames[repair.backendStatus] ?? repair.backendStatus}</span> : null}
            </p>
          ) : null}
        </section>
      ) : null}
    </div>
  )
}
