import { useId } from "react";

interface TensaLogoProps {
  className?: string;
}

/**
 * Tensa Studio emblem: an impossible 3-axis interlocking Penrose tensor hexagon
 * (anodized terracotta-copper, ceramic ivory, and brushed champagne titanium)
 * framing a levitating isometric tensor core cube on a machined obsidian die.
 * Matches `public/favicon.svg`.
 */
export function TensaLogo({ className = "h-10 w-10" }: TensaLogoProps) {
  const uid = useId().replace(/:/g, "");
  const id = (name: string) => `tensa-${uid}-${name}`;

  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 64 64"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={id("bg")} x1="8" y1="2" x2="56" y2="62" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#2E2B27" />
          <stop offset="48%" stopColor="#191816" />
          <stop offset="100%" stopColor="#0E0D0C" />
        </linearGradient>

        <radialGradient id={id("aura")} cx="32" cy="32" r="21" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#F09675" stopOpacity="0.38" />
          <stop offset="42%" stopColor="#D97757" stopOpacity="0.14" />
          <stop offset="100%" stopColor="#D97757" stopOpacity="0" />
        </radialGradient>

        <linearGradient id={id("rim")} x1="10" y1="2" x2="54" y2="62" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#F6D5C7" stopOpacity="0.54" />
          <stop offset="28%" stopColor="#766E66" stopOpacity="0.28" />
          <stop offset="76%" stopColor="#2E2B27" stopOpacity="0.50" />
          <stop offset="100%" stopColor="#D97757" stopOpacity="0.44" />
        </linearGradient>

        <linearGradient id={id("r0-f1")} x1="20" y1="10" x2="52" y2="34" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#F9BDA3" />
          <stop offset="48%" stopColor="#E38261" />
          <stop offset="100%" stopColor="#C86140" />
        </linearGradient>
        <linearGradient id={id("r0-f2")} x1="32" y1="18" x2="48" y2="42" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#AE4E2F" />
          <stop offset="100%" stopColor="#7D321B" />
        </linearGradient>

        <linearGradient id={id("r1-f1")} x1="48" y1="30" x2="18" y2="54" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#FFFDF9" />
          <stop offset="55%" stopColor="#F1ECE1" />
          <stop offset="100%" stopColor="#D8D0C0" />
        </linearGradient>
        <linearGradient id={id("r1-f2")} x1="38" y1="36" x2="18" y2="46" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#C2B9AA" />
          <stop offset="100%" stopColor="#8F8779" />
        </linearGradient>

        <linearGradient id={id("r2-f1")} x1="12" y1="44" x2="32" y2="12" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#B08A6F" />
          <stop offset="52%" stopColor="#D7B49A" />
          <stop offset="100%" stopColor="#F1D9C5" />
        </linearGradient>
        <linearGradient id={id("r2-f2")} x1="18" y1="36" x2="32" y2="16" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#866651" />
          <stop offset="100%" stopColor="#5B4334" />
        </linearGradient>

        <filter id={id("sh")} x="-16%" y="-16%" width="132%" height="132%">
          <feDropShadow dx="0" dy="1.8" stdDeviation="2.1" floodColor="#000000" floodOpacity="0.58" />
        </filter>
        <filter id={id("core-glow")} x="-40%" y="-40%" width="180%" height="180%">
          <feDropShadow dx="0" dy="1.2" stdDeviation="2.4" floodColor="#E88462" floodOpacity="0.45" />
        </filter>
      </defs>

      <rect x="2" y="2" width="60" height="60" rx="15" fill={`url(#${id("bg")})`} />
      <rect
        x="6"
        y="6"
        width="52"
        height="52"
        rx="11.5"
        fill="#141311"
        stroke="#FFFFFF"
        strokeOpacity="0.045"
        strokeWidth="0.75"
      />
      <rect x="2" y="2" width="60" height="60" rx="15" fill={`url(#${id("aura")})`} />
      <rect
        x="2.5"
        y="2.5"
        width="59"
        height="59"
        rx="14.5"
        stroke={`url(#${id("rim")})`}
        strokeWidth="1"
      />

      <g filter={`url(#${id("sh")})`}>
        {/* Ribbon 2 (Left: Brushed Champagne Titanium) */}
        <path
          d="M 19.13 39.43 L 19.13 18.04 L 24.79 14.77 L 24.79 36.16 Z"
          fill={`url(#${id("r2-f2")})`}
        />
        <path
          d="M 20.69 46.86 L 13.48 42.70 L 13.48 21.30 L 19.13 18.04 L 19.13 39.43 L 26.34 43.59 Z"
          fill={`url(#${id("r2-f1")})`}
        />
        <path
          d="M 19.13 39.43 L 19.13 18.04"
          stroke="#FFF5EC"
          strokeOpacity="0.32"
          strokeWidth="0.6"
        />
        <path
          d="M 20.69 46.86 L 26.34 43.59"
          stroke="#121110"
          strokeOpacity="0.75"
          strokeWidth="0.9"
        />

        {/* Ribbon 1 (Bottom: Ceramic Ivory) */}
        <path
          d="M 44.87 39.43 L 26.34 50.12 L 20.69 46.86 L 39.21 36.16 Z"
          fill={`url(#${id("r1-f2")})`}
        />
        <path
          d="M 50.52 34.37 L 50.52 42.70 L 32.00 53.39 L 26.34 50.12 L 44.87 39.43 L 44.87 31.10 Z"
          fill={`url(#${id("r1-f1")})`}
        />
        <path
          d="M 44.87 39.43 L 26.34 50.12"
          stroke="#FFFFFF"
          strokeOpacity="0.55"
          strokeWidth="0.65"
        />
        <path
          d="M 50.52 34.37 L 44.87 31.10"
          stroke="#121110"
          strokeOpacity="0.75"
          strokeWidth="0.9"
        />

        {/* Ribbon 0 (Top-Right: Anodized Terracotta-Copper) */}
        <path
          d="M 32.00 17.14 L 50.52 27.84 L 50.52 34.37 L 32.00 23.67 Z"
          fill={`url(#${id("r0-f2")})`}
        />
        <path
          d="M 24.79 14.77 L 32.00 10.61 L 50.52 21.30 L 50.52 27.84 L 32.00 17.14 L 24.79 21.30 Z"
          fill={`url(#${id("r0-f1")})`}
        />
        <path
          d="M 32.00 17.14 L 50.52 27.84"
          stroke="#FFE7DC"
          strokeOpacity="0.45"
          strokeWidth="0.65"
        />
        <path
          d="M 24.79 14.77 L 32.00 10.61 L 50.52 21.30"
          stroke="#FFF4EE"
          strokeOpacity="0.48"
          strokeWidth="0.7"
          strokeLinejoin="round"
        />
        <path
          d="M 24.79 14.77 L 24.79 21.30"
          stroke="#121110"
          strokeOpacity="0.75"
          strokeWidth="0.9"
        />
      </g>

      {/* Levitating Unified Tensor Core Cube */}
      <g filter={`url(#${id("core-glow")})`}>
        <path d="M 32.00 32.00 L 26.67 28.93 L 32.00 25.85 L 37.33 28.93 Z" fill="#F9BE9F" />
        <path d="M 32.00 32.00 L 26.67 28.93 L 26.67 35.08 L 32.00 38.15 Z" fill="#FFFDF9" />
        <path d="M 32.00 32.00 L 37.33 28.93 L 37.33 35.08 L 32.00 38.15 Z" fill="#D36B49" />
        <path
          d="M 26.67 28.93 L 32.00 32.00 L 37.33 28.93"
          stroke="#FFFFFF"
          strokeOpacity="0.55"
          strokeWidth="0.55"
          strokeLinejoin="round"
        />
      </g>
    </svg>
  );
}
