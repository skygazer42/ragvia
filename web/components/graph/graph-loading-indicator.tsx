'use client'

import { Loader2 } from '@/components/icons'
import { cn } from '@/lib/utils'

type GraphLoadingIndicatorProps = Readonly<{
  className?: string
  message?: string
  hint?: string
}>

export function GraphLoadingIndicator({ className, message = '正在加载图谱…', hint }: GraphLoadingIndicatorProps) {
  return (
    <div role="status" className={cn('flex flex-col items-center justify-center gap-2 text-center', className)}>
      <div className="flex items-center gap-2 text-sm font-medium text-foreground">
        <Loader2 className="size-4 shrink-0 animate-spin text-accent motion-reduce:animate-none" aria-hidden="true" />
        {message}
      </div>
      {hint ? <p className="text-xs leading-5 text-muted-foreground">{hint}</p> : null}
    </div>
  )
}
