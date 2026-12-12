'use client'

import { Switch } from '@/components/ui/switch'
import { cn } from '@/lib/utils'

type SettingsSwitchIndicatorProps = { readonly checked: boolean; readonly className?: string }

export function SettingsSwitchIndicator({ checked, className }: Readonly<SettingsSwitchIndicatorProps>) {
  return (
    <span
      aria-hidden="true"
      data-state={checked ? 'checked' : 'unchecked'}
      className={cn(
        'inline-flex h-5 w-9 shrink-0 items-center rounded-full p-0.5 ring-1 ring-inset ring-foreground/12 transition-colors duration-200 ease-[var(--ease-snappy)] motion-reduce:transition-none',
        checked ? 'bg-primary dark:bg-primary/40' : 'bg-input',
        className,
      )}
    >
      <span
        className={cn(
          'block size-4 rounded-full dark:bg-primary shadow-[var(--shadow-switch-thumb)] transition-transform duration-200 ease-[var(--ease-snappy)] motion-reduce:transition-none',
          checked ? 'translate-x-4 bg-card' : 'translate-x-0 bg-muted-foreground',
        )}
      />
    </span>
  )
}

export { Switch as SettingsSwitch }
