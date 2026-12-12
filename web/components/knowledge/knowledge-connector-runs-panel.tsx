'use client'

import { useEffect, useMemo, useState } from 'react'
import { ChevronDown, Copy, History, Link2, Loader2, RefreshCw, RotateCcw, X } from '@/components/icons'
import { useTranslations } from 'next-intl'
import { motion, AnimatePresence, useReducedMotion } from 'framer-motion'
import { toast } from 'sonner'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { IconButton } from '@/components/ui/icon-button'
import { Switch } from '@/components/ui/switch'
import { toTrimmedPrimitiveString } from '@/lib/primitive-text'
import { cn, formatDate } from '@/lib/utils'
import type { ConnectorRunOut } from '@/types'

type ConnectorRunStatusFilter = 'all' | 'active' | 'failed' | 'completed'

type KnowledgeConnectorRunsPanelProps = {
  selectedDatasetId?: string
  connectorRuns: ConnectorRunOut[]
  connectorRunsLoading: boolean
  connectorRunsError: string | null
  onCancelConnectorRun: (id: string) => void | Promise<void>
  onResumeConnectorRun: (id: string) => void | Promise<void>
  onRetryFailedConnectorRun: (id: string) => void | Promise<void>
  onLoadConnectorRuns: (params: { datasetId?: string }) => void | Promise<void>
}

type TaskCardProps = {
  run: ConnectorRunOut
  onCancel: (id: string) => void | Promise<void>
  onResume?: (id: string) => void | Promise<void>
  onRetry: (id: string) => void | Promise<void>
  isExpanded: boolean
  onToggleExpand: () => void
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function readProgressCount(value: unknown): number | null {
  const count = typeof value === 'string' && value.trim() !== '' ? Number(value) : value
  return typeof count === 'number' && Number.isInteger(count) && count >= 0 ? count : null
}

function getConnectorRunProgress(rawStats: unknown) {
  if (!isRecord(rawStats)) return null
  const total = readProgressCount(rawStats.total_items ?? rawStats.items_total ?? rawStats.total_urls)
  const processed = readProgressCount(rawStats.processed_items ?? rawStats.items_processed ?? rawStats.processed_urls)
  if (total === null || total === 0 || processed === null) return null
  return { total, processed, percentage: Math.round((processed / total) * 100) }
}

function getConnectorRunErrors(stats: unknown): Record<string, unknown>[] {
  return isRecord(stats) && Array.isArray(stats.errors) ? stats.errors.filter(isRecord) : []
}

function isActiveRun(run: ConnectorRunOut): boolean {
  return run.status === 'running' || run.status === 'pending'
}

export function KnowledgeConnectorRunsPanel({
  selectedDatasetId,
  connectorRuns,
  connectorRunsLoading,
  connectorRunsError,
  onCancelConnectorRun,
  onResumeConnectorRun,
  onRetryFailedConnectorRun,
  onLoadConnectorRuns,
}: Readonly<KnowledgeConnectorRunsPanelProps>) {
  const t = useTranslations('KnowledgeConnectorRunsPanel')
  const reduceMotion = useReducedMotion()
  const [runStatusFilter, setRunStatusFilter] = useState<ConnectorRunStatusFilter>('all')
  const [autoRefresh, setAutoRefresh] = useState(true)
  const [expandedRunId, setExpandedRunId] = useState<string | null>(null)

  const stats = useMemo(
    () => ({
      total: connectorRuns.length,
      active: connectorRuns.filter(isActiveRun).length,
      failed: connectorRuns.filter((r) => r.status === 'failed').length,
      completed: connectorRuns.filter((r) => r.status === 'completed').length,
    }),
    [connectorRuns],
  )

  const visibleRuns = useMemo(() => {
    return connectorRuns
      .filter((run) => {
        if (runStatusFilter === 'active') return isActiveRun(run)
        return runStatusFilter === 'all' || run.status === runStatusFilter
      })
      .sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime())
  }, [connectorRuns, runStatusFilter])

  useEffect(() => {
    if (!autoRefresh || stats.active === 0 || connectorRunsLoading) return
    const id = setInterval(() => onLoadConnectorRuns({ datasetId: selectedDatasetId }), 5000)
    return () => clearInterval(id)
  }, [autoRefresh, stats.active, connectorRunsLoading, selectedDatasetId, onLoadConnectorRuns])

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="space-y-3 border-b border-border px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-medium">{t('connectorRuns.title')}</h3>

          <div className="flex items-center gap-2">
            <label className="flex min-h-11 items-center gap-2 text-xs text-muted-foreground sm:min-h-8">
              {t('connectorRuns.liveBadge')}
              <Switch checked={autoRefresh} onCheckedChange={setAutoRefresh} />
            </label>
            <IconButton
              label="刷新"
              variant="ghost"
              size="iconSm"
              onClick={() => onLoadConnectorRuns({ datasetId: selectedDatasetId })}
              disabled={connectorRunsLoading}
            >
              <RefreshCw className={cn('size-4', connectorRunsLoading && 'animate-spin motion-reduce:animate-none')} />
            </IconButton>
          </div>
        </div>

        <div role="group" aria-label="任务状态" className="flex flex-wrap gap-1 rounded-lg bg-muted p-1">
          {(
            [
              {
                key: 'all',
                label: t('connectorRuns.summary.all'),
                count: stats.total,
                color: 'text-foreground',
              },
              {
                key: 'active',
                label: t('connectorRuns.summary.active'),
                count: stats.active,
                color: 'text-primary',
              },
              {
                key: 'failed',
                label: t('runStatus.failed'),
                count: stats.failed,
                color: 'text-destructive',
              },
              {
                key: 'completed',
                label: t('runStatus.completed'),
                count: stats.completed,
                color: 'text-success',
              },
            ] satisfies Array<{
              key: ConnectorRunStatusFilter
              label: string
              count: number
              color: string
            }>
          ).map((item) => (
            <button
              key={item.key}
              type="button"
              aria-pressed={runStatusFilter === item.key}
              onClick={() => setRunStatusFilter(item.key)}
              className={cn(
                'focus-ring flex min-h-11 flex-auto items-center justify-center gap-1 rounded-md px-1.5 text-xs font-medium transition-colors sm:min-h-8',
                runStatusFilter === item.key
                  ? cn('bg-background shadow-sm ring-1 ring-border/10', item.color)
                  : 'text-muted-foreground hover:bg-card/60 hover:text-foreground',
              )}
            >
              <span>{item.label}</span>
              {item.count > 0 && <span className="tabular-nums">{item.count}</span>}
            </button>
          ))}
        </div>
      </div>

      <div className="min-h-0 flex-1 divide-y divide-border overflow-y-auto overscroll-contain px-4">
        {connectorRunsError ? (
          <Alert variant="destructive" className="my-3">
            <AlertDescription>{connectorRunsError}</AlertDescription>
          </Alert>
        ) : null}
        <AnimatePresence mode="popLayout">
          {visibleRuns.length === 0
            ? !connectorRunsError && (
                <motion.div
                  initial={reduceMotion ? false : { opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="flex flex-col items-center justify-center gap-3 px-5 py-16 text-center"
                >
                  {connectorRunsLoading ? (
                    <Loader2 className="size-6 animate-spin motion-reduce:animate-none text-muted-foreground" />
                  ) : (
                    <History className="size-7 text-muted-foreground" />
                  )}
                  <p className="text-[13px] text-muted-foreground">
                    {connectorRunsLoading ? t('connectorRuns.loading') : t('connectorRuns.empty.title')}
                  </p>
                </motion.div>
              )
            : visibleRuns.map((run) => (
                <TaskCard
                  key={run.id}
                  run={run}
                  onCancel={onCancelConnectorRun}
                  onResume={onResumeConnectorRun}
                  onRetry={onRetryFailedConnectorRun}
                  isExpanded={expandedRunId === run.id}
                  onToggleExpand={() => setExpandedRunId(expandedRunId === run.id ? null : run.id)}
                />
              ))}
        </AnimatePresence>
      </div>
    </div>
  )
}

function TaskCard({ run, onCancel, onResume, onRetry, isExpanded, onToggleExpand }: Readonly<TaskCardProps>) {
  const t = useTranslations('KnowledgeConnectorRunsPanel')
  const reduceMotion = useReducedMotion()
  const progress = getConnectorRunProgress(run.stats)
  const runErrors = getConnectorRunErrors(run.stats)
  const isFailed = run.status === 'failed'
  const isRunning = isActiveRun(run)
  const isCancelled = run.status === 'cancelled'

  return (
    <motion.div
      layout={!reduceMotion}
      initial={reduceMotion ? false : { opacity: 0, scale: 0.98 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={reduceMotion ? undefined : { opacity: 0, scale: 0.95 }}
      className="relative min-w-0 py-3"
    >
      <div className="space-y-2">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <Link2 className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="min-w-0 text-sm font-medium [overflow-wrap:anywhere]">
                  {run.connector_id}
                </span>
                <span className={cn('text-xs', isFailed ? 'text-destructive' : 'text-muted-foreground')}>
                  {t(`runStatus.${run.status}`)}
                </span>
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-x-2 text-xs tabular-nums text-muted-foreground">
                <span>{formatDate(run.created_at)}</span>
                <span title={run.id} className="font-mono">{run.id.slice(0, 8)}</span>
              </div>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-1">
            {isRunning && (
              <IconButton
                label="取消"
                variant="ghost"
                size="iconSm"
                className="text-muted-foreground hover:text-destructive"
                onClick={() => onCancel(run.id)}
              >
                <X className="size-3.5" />
              </IconButton>
            )}
            {isFailed && run.supports_retry_failed === true && (
              <IconButton
                label="重试"
                variant="ghost"
                size="iconSm"
                onClick={() => onRetry(run.id)}
              >
                <RotateCcw className="size-3.5" />
              </IconButton>
            )}
            {isCancelled && run.supports_resume === true && onResume ? (
              <IconButton
                label="继续"
                variant="ghost"
                size="iconSm"
                onClick={() => onResume(run.id)}
              >
                <RefreshCw className="size-3.5" />
              </IconButton>
            ) : null}
            <IconButton
              label="复制"
              variant="ghost"
              size="iconSm"
              className="text-muted-foreground"
              onClick={async () => {
                try {
                  await navigator.clipboard.writeText(run.id)
                  toast.success('已复制任务 ID')
                } catch {
                  toast.error('复制任务 ID 失败')
                }
              }}
            >
              <Copy className="size-4" />
            </IconButton>
          </div>
        </div>

        {progress !== null && (
          <div className="space-y-1.5">
            <div
              className="h-1.5 w-full overflow-hidden rounded-full bg-muted"
              role="progressbar"
              aria-label="任务进度"
              aria-valuenow={Math.min(progress.percentage, 100)}
              aria-valuetext={`已处理 ${progress.processed} 项，共 ${progress.total} 项`}
            >
              <motion.div
                initial={reduceMotion ? false : { width: 0 }}
                animate={{ width: `${progress.percentage}%` }}
                className={cn('h-full transition-colors', isFailed ? 'bg-destructive/60' : 'bg-primary/70')}
              />
            </div>
            <div className="flex items-center justify-between text-xs tabular-nums text-muted-foreground">
              <span>已处理 {progress.percentage}%</span>
              <span>
                {progress.processed}/{progress.total}
              </span>
            </div>
          </div>
        )}

        {isFailed && (run.error_message || runErrors.length > 0) && (
          <button
            type="button"
            aria-expanded={isExpanded}
            onClick={onToggleExpand}
            className="focus-ring flex min-h-11 w-full items-center justify-between rounded-md bg-destructive/5 px-3 text-sm text-foreground hover:bg-destructive/10 sm:min-h-9"
          >
            <span>错误详情</span>
            <ChevronDown className={cn('size-4 transition-transform motion-reduce:transition-none', isExpanded && 'rotate-180')} />
          </button>
        )}
      </div>

      <AnimatePresence>
        {isExpanded && isFailed && (
          <motion.div
            initial={reduceMotion ? false : { height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={reduceMotion ? undefined : { height: 0, opacity: 0 }}
            className="overflow-hidden"
          >
            <div className="max-h-56 space-y-2 overflow-y-auto px-3 py-2 text-sm leading-relaxed [overflow-wrap:anywhere]">
              {run.error_message && <p>{run.error_message}</p>}
              {runErrors.map((err, index) => (
                <p key={index} className="text-muted-foreground">
                  {toTrimmedPrimitiveString(err.error ?? err.message ?? err.code, '未提供错误原因')}
                </p>
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  )
}
