import type { ReactNode } from 'react'
import { cn } from '@/lib/utils'

export const pageStatusActionClass = 'h-11 gap-2 rounded-md px-4 text-[13px] sm:h-9'
export const pageStatusStandaloneActionClass = 'h-11 gap-2 px-5 text-sm font-medium sm:h-10'

type PageStatusProps = Readonly<{
  title: string
  description: ReactNode
  icon: ReactNode
  actions: ReactNode
  metadata?: ReactNode
  variant?: 'embedded' | 'standalone'
  tone?: 'default' | 'error'
  className?: string
}>

export function PageStatus({
  title,
  description,
  icon,
  actions,
  metadata,
  variant = 'embedded',
  tone = 'default',
  className,
}: PageStatusProps) {
  const standalone = variant === 'standalone'

  return (
    <section
      aria-label={title}
      data-page-status
      className={cn(
        standalone
          ? 'flex min-h-0 w-full min-w-0 flex-1 flex-col'
          : 'flex min-h-0 w-full min-w-0 flex-1 flex-col items-center overflow-y-auto bg-background bg-[radial-gradient(hsl(var(--foreground)/0.06)_1px,transparent_1px)] px-6 py-12 font-sans text-foreground [background-size:20px_20px] sm:px-10',
        className,
      )}
    >
      <div className={standalone ? 'w-full min-w-0' : 'my-auto w-full max-w-[520px] shrink-0'}>
        {standalone ? (
          <div
            aria-hidden="true"
            className={cn('mx-auto my-4 grid size-8 place-items-center [&>svg]:size-7', tone === 'error' ? 'text-destructive' : 'text-accent')}
          >
            {icon}
          </div>
        ) : (
          <div
            aria-hidden="true"
            className={cn('mb-4 inline-flex items-center [&>svg]:size-7', tone === 'error' ? 'text-destructive' : 'text-accent')}
          >
            {icon}
          </div>
        )}
        <h1
          className={cn(
            standalone ? 'text-center text-[22px] leading-8' : 'text-[24px] leading-[34px]',
            'm-0 font-semibold text-balance [overflow-wrap:anywhere]',
          )}
        >
          {title}
        </h1>
        {description ? (
          <div
            className={cn(
              standalone ? 'mt-1.5 text-center text-[14px] leading-6' : 'mt-3 text-[14px] leading-[26px]',
              'text-muted-foreground [overflow-wrap:anywhere]',
            )}
          >
            {description}
          </div>
        ) : null}
        <div className={cn('mt-6 flex flex-wrap items-center gap-2.5', standalone && 'justify-center')}>{actions}</div>
        {metadata ? (
          <div
            className={cn(
              'border-t border-border text-[12px] leading-[22px] text-muted-foreground',
              standalone ? 'mt-6 pt-3 text-left' : 'mt-7 pt-4',
            )}
          >
            {metadata}
          </div>
        ) : null}
      </div>
    </section>
  )
}
