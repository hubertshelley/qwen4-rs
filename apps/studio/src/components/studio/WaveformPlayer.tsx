import { Pause, Play, RotateCcw } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { formatTimecode } from "../../lib/audioUtils";

export interface WaveformHighlight {
  start: number;
  end: number;
  color?: string;
  label?: string;
}

interface WaveformPlayerProps {
  /** Audio source URL (blob URL or `/v1/artifacts/...`). */
  src: string | null;
  /** Optional highlights rendered behind the bars (e.g. CutDesk filler spans). */
  highlights?: WaveformHighlight[];
  /** Imperative seek target (in seconds). Increment `seekNonce` to trigger repeated seeks. */
  seekTarget?: { time: number; autoplay?: boolean; nonce: number } | null;
  /** Live playback time callback (fires smoothly via requestAnimationFrame while playing). */
  onTimeUpdate?: (time: number, duration: number, playing: boolean) => void;
  /** Enable Spacebar global toggle when focus is not inside an input/textarea. */
  enableSpaceShortcut?: boolean;
  /** Canvas height in CSS pixels (default 76). */
  height?: number;
  /** Optional right-aligned extra badge / action slot. */
  extraControls?: React.ReactNode;
  /** Compact variant without outer card border. */
  compact?: boolean;
}

const BAR_COUNT = 180;

export function WaveformPlayer({
  src,
  highlights = [],
  seekTarget = null,
  onTimeUpdate,
  enableSpaceShortcut = false,
  height = 76,
  extraControls,
  compact = false,
}: WaveformPlayerProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [peaks, setPeaks] = useState<number[]>([]);
  const [duration, setDuration] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [decoding, setDecoding] = useState(false);

  // Decode audio peaks whenever `src` changes.
  useEffect(() => {
    setPeaks([]);
    setCurrentTime(0);
    setDuration(0);
    setPlaying(false);
    if (!src) return;

    let cancelled = false;
    setDecoding(true);

    const decode = async () => {
      try {
        const resp = await fetch(src);
        if (!resp.ok) return;
        const buf = await resp.arrayBuffer();
        const AudioCtx =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        const ctx = new AudioCtx();
        try {
          const decoded = await ctx.decodeAudioData(buf);
          if (cancelled) return;
          const ch = decoded.getChannelData(0);
          const blockSize = Math.max(1, Math.floor(ch.length / BAR_COUNT));
          const computed: number[] = [];
          let maxPeak = 0.01;
          for (let i = 0; i < BAR_COUNT; i++) {
            const start = i * blockSize;
            const end = Math.min(ch.length, start + blockSize);
            let peak = 0;
            for (let j = start; j < end; j++) {
              const v = Math.abs(ch[j]);
              if (v > peak) peak = v;
            }
            if (peak > maxPeak) maxPeak = peak;
            computed.push(peak);
          }
          setPeaks(computed.map((p) => Math.max(0.06, p / maxPeak)));
          setDuration(decoded.duration);
        } finally {
          await ctx.close().catch(() => {});
        }
      } catch {
        // Fallback placeholder bars if browser cannot decode format directly.
        if (!cancelled) {
          setPeaks(
            Array.from({ length: BAR_COUNT }, (_, i) => 0.25 + 0.4 * Math.abs(Math.sin(i * 0.23))),
          );
        }
      } finally {
        if (!cancelled) setDecoding(false);
      }
    };
    void decode();
    return () => {
      cancelled = true;
    };
  }, [src]);

  // Handle imperative seek from parent (e.g. clicking word timestamp / filler pill).
  useEffect(() => {
    if (!seekTarget || !audioRef.current) return;
    const audio = audioRef.current;
    const clamped = Math.max(0, Number.isFinite(seekTarget.time) ? seekTarget.time : 0);
    audio.currentTime = clamped;
    setCurrentTime(clamped);
    if (seekTarget.autoplay) {
      void audio.play().catch(() => {});
    }
  }, [seekTarget]);

  // Smooth rAF time sync while playing.
  useEffect(() => {
    if (!playing) return;
    let rafId = 0;
    const tick = () => {
      const audio = audioRef.current;
      if (audio) {
        const t = audio.currentTime;
        const d = audio.duration || duration;
        setCurrentTime(t);
        if (d > 0 && Number.isFinite(d)) setDuration(d);
        onTimeUpdate?.(t, d, !audio.paused);
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [playing, duration, onTimeUpdate]);

  const togglePlay = useCallback(() => {
    const audio = audioRef.current;
    if (!audio || !src) return;
    if (audio.paused) {
      void audio.play().catch(() => {});
    } else {
      audio.pause();
    }
  }, [src]);

  const restart = useCallback(() => {
    const audio = audioRef.current;
    if (!audio || !src) return;
    audio.currentTime = 0;
    setCurrentTime(0);
    onTimeUpdate?.(0, audio.duration || duration, !audio.paused);
    void audio.play().catch(() => {});
  }, [src, duration, onTimeUpdate]);

  // Optional Space shortcut.
  useEffect(() => {
    if (!enableSpaceShortcut || !src) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== "Space") return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      e.preventDefault();
      togglePlay();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [enableSpaceShortcut, src, togglePlay]);

  // Draw crisp DPR waveform + highlight bands + playhead.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(120, Math.floor(rect.width));
    const cssH = height;
    if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
      canvas.width = cssW * dpr;
      canvas.height = cssH * dpr;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cssW, cssH);

    const isDark = document.documentElement.classList.contains("dark");
    const dur = duration > 0 ? duration : 1;
    const progress = Math.max(0, Math.min(1, currentTime / dur));

    // Render CutDesk / span highlights behind bars.
    for (const h of highlights) {
      if (!Number.isFinite(h.start) || !Number.isFinite(h.end) || h.end <= h.start) continue;
      const x1 = (h.start / dur) * cssW;
      const x2 = (h.end / dur) * cssW;
      ctx.fillStyle = h.color ?? (isDark ? "rgba(239, 68, 68, 0.28)" : "rgba(220, 38, 38, 0.2)");
      ctx.fillRect(x1, 0, Math.max(2, x2 - x1), cssH);
    }

    const bars = peaks.length > 0 ? peaks : Array.from({ length: BAR_COUNT }, () => 0.08);
    const step = cssW / bars.length;
    const barW = Math.max(1.5, step * 0.64);
    const midY = cssH / 2;
    const maxBarH = cssH * 0.84;

    for (let i = 0; i < bars.length; i++) {
      const frac = i / bars.length;
      const barH = Math.max(3, bars[i] * maxBarH);
      const x = i * step + (step - barW) / 2;
      const y = midY - barH / 2;

      ctx.fillStyle =
        frac <= progress
          ? "#D97757"
          : isDark
            ? "rgba(244, 243, 238, 0.24)"
            : "rgba(20, 20, 19, 0.22)";

      const radius = Math.min(barW / 2, 2);
      ctx.beginPath();
      ctx.roundRect(x, y, barW, barH, radius);
      ctx.fill();
    }

    // Playhead cursor.
    if (duration > 0) {
      const px = progress * cssW;
      ctx.fillStyle = "#D97757";
      ctx.fillRect(Math.max(0, px - 1), 0, 2, cssH);
    }

    ctx.restore();
  }, [peaks, duration, currentTime, highlights, height]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const audio = audioRef.current;
    const canvas = canvasRef.current;
    if (!audio || !canvas || !src) return;
    const dur = audio.duration || duration;
    if (!dur || !Number.isFinite(dur)) return;
    const rect = canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const target = frac * dur;
    audio.currentTime = target;
    setCurrentTime(target);
    onTimeUpdate?.(target, dur, !audio.paused);
  };

  return (
    <div
      className={
        compact
          ? "w-full space-y-2"
          : "w-full rounded-xl border border-[#E5E2D9] bg-white p-3.5 shadow-xs dark:border-[#2E2E2B] dark:bg-[#1C1C1A]"
      }
    >
      <audio
        ref={audioRef}
        src={src ?? undefined}
        onLoadedMetadata={(e) => {
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setDuration(d);
        }}
        onPlay={() => setPlaying(true)}
        onPause={() => {
          setPlaying(false);
          const a = audioRef.current;
          if (a) onTimeUpdate?.(a.currentTime, a.duration || duration, false);
        }}
        onEnded={() => {
          setPlaying(false);
          const a = audioRef.current;
          if (a) onTimeUpdate?.(a.duration || duration, a.duration || duration, false);
        }}
        className="hidden"
      />

      <div className="relative w-full overflow-hidden rounded-lg bg-[#F5F3EC] dark:bg-[#141413]">
        <canvas
          ref={canvasRef}
          onClick={handleCanvasClick}
          style={{ height: `${height}px` }}
          className={`block w-full ${src ? "cursor-pointer" : "opacity-40"}`}
        />
        {decoding && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-[#FAF9F5]/50 text-xs text-[#6B6A64] dark:bg-[#141413]/50 dark:text-[#A3A199]">
            Decoding waveform…
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!src}
            onClick={togglePlay}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[#D97757] px-3 text-xs font-medium text-white transition hover:bg-[#C66545] disabled:cursor-not-allowed disabled:opacity-40"
          >
            {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {playing ? "Pause" : "Play"}
          </button>
          <button
            type="button"
            disabled={!src}
            onClick={restart}
            title="Restart"
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[#E5E2D9] text-[#57564F] transition hover:bg-[#F5F3EC] disabled:opacity-40 dark:border-[#2E2E2B] dark:text-[#B5B3AB] dark:hover:bg-[#262624]"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
          <span className="font-mono text-xs text-[#6B6A64] dark:text-[#A3A199]">
            {formatTimecode(currentTime)} / {formatTimecode(duration)}
          </span>
        </div>
        {extraControls && <div className="flex items-center gap-2">{extraControls}</div>}
      </div>
    </div>
  );
}
