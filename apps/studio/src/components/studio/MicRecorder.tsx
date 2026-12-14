import { Mic, Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { blobToBase64, encodeWavMono16 } from "../../lib/audioUtils";

export interface RecordedAudioResult {
  wavBlob: Blob;
  base64: string;
  durationSecs: number;
  sampleRate: number;
  peakLevel: number;
}

interface MicRecorderProps {
  onRecorded: (result: RecordedAudioResult) => void;
  onError?: (message: string) => void;
  /** Preserve raw microphone fidelity (disables browser AGC/AEC/NS for voice cloning & LoRA). */
  rawFidelity?: boolean;
  /** Compact inline button layout vs expanded studio meter card. */
  compact?: boolean;
  /** Optional external Space-key binding for LoRA recording booth. */
  toggleSignal?: number;
  startLabel?: string;
  stopLabel?: string;
}

export function MicRecorder({
  onRecorded,
  onError,
  rawFidelity = true,
  compact = false,
  toggleSignal = 0,
  startLabel = "Record Mic",
  stopLabel = "Stop Recording",
}: MicRecorderProps) {
  const [recording, setRecording] = useState(false);
  const [elapsedSecs, setElapsedSecs] = useState(0);
  const [rmsLevel, setRmsLevel] = useState(0);
  const [peakLevel, setPeakLevel] = useState(0);
  const [clipping, setClipping] = useState(false);

  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const procRef = useRef<ScriptProcessorNode | null>(null);
  const chunksRef = useRef<Float32Array[]>([]);
  const maxPeakRef = useRef(0);
  const timerRef = useRef<number | null>(null);
  const startedAtRef = useRef(0);
  const recordingRef = useRef(false);

  const cleanup = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    try {
      procRef.current?.disconnect();
    } catch {
      // Ignore disconnect errors.
    }
    procRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (ctxRef.current) {
      void ctxRef.current.close().catch(() => {});
      ctxRef.current = null;
    }
  }, []);

  useEffect(() => cleanup, [cleanup]);

  const stopRecording = useCallback(async () => {
    if (!recordingRef.current) return;
    recordingRef.current = false;
    setRecording(false);
    const sampleRate = ctxRef.current?.sampleRate ?? 48000;
    const chunks = chunksRef.current;
    chunksRef.current = [];
    const peak = maxPeakRef.current;
    cleanup();
    setRmsLevel(0);
    setPeakLevel(0);

    let totalLen = 0;
    for (const c of chunks) totalLen += c.length;
    if (totalLen === 0) {
      onError?.("No audio captured from microphone.");
      return;
    }
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    const wavBlob = encodeWavMono16(merged, sampleRate);
    const base64 = await blobToBase64(wavBlob);
    onRecorded({
      wavBlob,
      base64,
      durationSecs: totalLen / sampleRate,
      sampleRate,
      peakLevel: peak,
    });
  }, [cleanup, onError, onRecorded]);

  const startRecording = useCallback(async () => {
    if (recordingRef.current) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: rawFidelity
          ? {
              channelCount: 1,
              echoCancellation: false,
              noiseSuppression: false,
              autoGainControl: false,
            }
          : true,
      });
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      // Route through a zero-gain node so ScriptProcessorNode ticks without speaker feedback.
      const zeroGain = ctx.createGain();
      zeroGain.gain.value = 0;

      chunksRef.current = [];
      maxPeakRef.current = 0;
      setClipping(false);

      processor.onaudioprocess = (ev) => {
        if (!recordingRef.current) return;
        const input = ev.inputBuffer.getChannelData(0);
        const copy = new Float32Array(input.length);
        copy.set(input);
        chunksRef.current.push(copy);

        let sumSq = 0;
        let localPeak = 0;
        for (let i = 0; i < input.length; i++) {
          const v = Math.abs(input[i]);
          sumSq += v * v;
          if (v > localPeak) localPeak = v;
        }
        const rms = Math.sqrt(sumSq / input.length);
        if (localPeak > maxPeakRef.current) maxPeakRef.current = localPeak;
        setRmsLevel(Math.min(1, rms * 3.5));
        setPeakLevel(localPeak);
        if (localPeak >= 0.92) setClipping(true);
      };

      source.connect(processor);
      processor.connect(zeroGain);
      zeroGain.connect(ctx.destination);

      streamRef.current = stream;
      ctxRef.current = ctx;
      procRef.current = processor;
      recordingRef.current = true;
      startedAtRef.current = performance.now();
      setElapsedSecs(0);
      setRecording(true);
      timerRef.current = window.setInterval(() => {
        setElapsedSecs((performance.now() - startedAtRef.current) / 1000);
      }, 100);
    } catch (err) {
      cleanup();
      onError?.(
        err instanceof Error
          ? `Microphone error: ${err.message}`
          : "Failed to access microphone",
      );
    }
  }, [cleanup, onError, rawFidelity]);

  // Allow parent keyboard shortcuts (e.g. Space in LoRA Recording Booth) to toggle recording.
  const lastToggleRef = useRef(toggleSignal);
  useEffect(() => {
    if (toggleSignal === lastToggleRef.current) return;
    lastToggleRef.current = toggleSignal;
    if (recordingRef.current) {
      void stopRecording();
    } else {
      void startRecording();
    }
  }, [toggleSignal, startRecording, stopRecording]);

  if (compact) {
    return (
      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={() => (recording ? void stopRecording() : void startRecording())}
          className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
            recording
              ? "bg-red-600 text-white hover:bg-red-500"
              : "border border-[#E5E2D9] bg-white text-[#141413] hover:bg-[#F5F3EC] dark:border-[#2E2E2B] dark:bg-[#1C1C1A] dark:text-[#F4F3EE] dark:hover:bg-[#262624]"
          }`}
        >
          {recording ? <Square className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
          {recording ? `${stopLabel} (${elapsedSecs.toFixed(1)}s)` : startLabel}
        </button>
        {recording && (
          <div className="flex items-center gap-1.5">
            <div className="h-2 w-20 overflow-hidden rounded-full bg-[#E5E2D9] dark:bg-[#2E2E2B]">
              <div
                className={`h-full transition-all duration-75 ${
                  peakLevel >= 0.92 ? "bg-red-500" : "bg-[#D97757]"
                }`}
                style={{ width: `${Math.round(rmsLevel * 100)}%` }}
              />
            </div>
            {clipping && (
              <span className="text-[10px] font-semibold text-red-500">CLIP</span>
            )}
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-2.5">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={() => (recording ? void stopRecording() : void startRecording())}
          className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold transition ${
            recording
              ? "bg-red-600 text-white shadow-sm hover:bg-red-500"
              : "bg-[#D97757] text-white shadow-sm hover:bg-[#C66545]"
          }`}
        >
          {recording ? <Square className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
          {recording ? stopLabel : startLabel}
        </button>

        <div className="flex flex-1 flex-col gap-1">
          <div className="flex items-center justify-between text-xs">
            <span className="font-mono text-[#57564F] dark:text-[#A3A199]">
              {recording ? `REC ${elapsedSecs.toFixed(1)}s` : "Ready (16-bit WAV)"}
            </span>
            {clipping && (
              <span className="rounded bg-red-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-red-600 dark:text-red-400">
                Clipping detected (peak ≥ 0.92)
              </span>
            )}
          </div>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#ECE9DF] dark:bg-[#262624]">
            <div
              className={`h-full transition-all duration-75 ${
                peakLevel >= 0.92
                  ? "bg-red-500"
                  : peakLevel >= 0.72
                    ? "bg-amber-500"
                    : "bg-emerald-500"
              }`}
              style={{ width: `${Math.round(Math.max(rmsLevel, peakLevel * 0.65) * 100)}%` }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
