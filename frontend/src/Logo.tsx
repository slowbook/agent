/** Gradient mark: an orchestrator node linked to three specialist nodes. */
export default function Logo({ size = 40 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" aria-hidden="true" className="logo-mark">
      <defs>
        <linearGradient id="logo-bg" x1="0" y1="0" x2="48" y2="48" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#8b7bff" />
          <stop offset="0.55" stopColor="#5b8cff" />
          <stop offset="1" stopColor="#3ee0c5" />
        </linearGradient>
      </defs>
      <rect width="48" height="48" rx="14" fill="url(#logo-bg)" />
      <g stroke="rgba(255,255,255,0.85)" strokeWidth="2" strokeLinecap="round">
        <line x1="24" y1="22" x2="13" y2="33" />
        <line x1="24" y1="22" x2="24" y2="36" />
        <line x1="24" y1="22" x2="35" y2="33" />
      </g>
      <circle cx="24" cy="18" r="6" fill="#fff" />
      <circle cx="13" cy="34" r="3.6" fill="rgba(255,255,255,0.9)" />
      <circle cx="24" cy="37" r="3.6" fill="rgba(255,255,255,0.9)" />
      <circle cx="35" cy="34" r="3.6" fill="rgba(255,255,255,0.9)" />
    </svg>
  );
}
