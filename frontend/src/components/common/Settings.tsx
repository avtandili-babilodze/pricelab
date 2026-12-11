/** Small form controls for analysis settings (shown in the empty state and behind "Settings"). */
import type * as React from 'react'

import { Checkbox } from '@/components/ui/checkbox'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'

export function SliderSetting({
  label,
  value,
  display,
  min,
  max,
  step = 1,
  onChange,
  help,
}: {
  label: string
  value: number
  display?: string
  min: number
  max: number
  step?: number
  onChange: (value: number) => void
  help?: string
}) {
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-baseline justify-between gap-3 text-[13px]">
        <span className="font-medium text-ink-2">{label}</span>
        <span className="tabular text-ink">{display ?? value}</span>
      </div>
      <Slider value={[value]} min={min} max={max} step={step} onValueChange={([v = value]) => onChange(v)} aria-label={label} />
      {help && <p className="text-xs text-muted-ink">{help}</p>}
    </div>
  )
}

export function CheckboxGroup<T extends string>({
  legend,
  options,
  value,
  onChange,
}: {
  legend: string
  options: readonly { value: T; label: React.ReactNode }[]
  value: readonly T[]
  onChange: (value: T[]) => void
}) {
  return (
    <fieldset className="flex flex-col gap-2">
      <legend className="mb-1.5 text-[13px] font-medium text-ink-2">{legend}</legend>
      {options.map((option) => {
        const checked = value.includes(option.value)
        return (
          <Label key={option.value} className="font-normal text-ink">
            <Checkbox
              checked={checked}
              // At least one option must stay selected (the API requires a non-empty list).
              disabled={checked && value.length === 1}
              onCheckedChange={(next) =>
                onChange(
                  next
                    ? options.map((o) => o.value).filter((v) => v === option.value || value.includes(v))
                    : value.filter((v) => v !== option.value),
                )
              }
            />
            {option.label}
          </Label>
        )
      })}
    </fieldset>
  )
}
