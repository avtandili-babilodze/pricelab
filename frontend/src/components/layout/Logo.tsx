/** The PriceLab mark: an interval glyph (a point on its 95% whisker) beside the word mark. */
export function Logo() {
  return (
    <span className="flex items-center gap-2.5">
      <svg width="28" height="20" viewBox="0 0 28 20" aria-hidden className="shrink-0">
        <rect x="0.5" y="0.5" width="27" height="19" rx="5" fill="var(--ink)" />
        <g stroke="#ffffff" strokeWidth="1.6" strokeLinecap="round">
          <line x1="6" x2="22" y1="10" y2="10" />
          <line x1="6" x2="6" y1="6.5" y2="13.5" />
          <line x1="22" x2="22" y1="6.5" y2="13.5" />
        </g>
        <circle cx="15.5" cy="10" r="3" fill="var(--series-1)" stroke="#ffffff" strokeWidth="1.4" />
      </svg>
      <span className="font-display text-[17px] font-semibold tracking-[-0.01em] text-ink">PriceLab</span>
    </span>
  )
}
