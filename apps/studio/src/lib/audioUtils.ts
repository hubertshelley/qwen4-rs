/**
 * Shared client-side audio utilities for Tensa Studio:
 * - 16-bit mono PCM WAV encoding
 * - Universal audio file decoding (MP3/M4A/OGG/WebM/FLAC/WAV) -> 16-bit mono WAV
 * - Real-time Web Audio PCM streaming scheduler with seamless WAV assembly
 */

export function encodeWavMono16(samples: Float32Array, sampleRate: number): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

export function encodeWavFromPcm16Bytes(chunks: Uint8Array[], sampleRate: number): Blob {
  let totalBytes = 0;
  for (const c of chunks) totalBytes += c.byteLength;
  const header = new ArrayBuffer(44);
  const view = new DataView(header);
  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + totalBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, totalBytes, true);
  const parts: BlobPart[] = [header];
  for (const c of chunks) {
    parts.push(new Uint8Array(c));
  }
  return new Blob(parts, { type: "audio/wav" });
}

export function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const res = typeof reader.result === "string" ? reader.result : "";
      const comma = res.indexOf(",");
      resolve(comma >= 0 ? res.slice(comma + 1) : res);
    };
    reader.onerror = () => reject(reader.error ?? new Error("Failed reading blob"));
    reader.readAsDataURL(blob);
  });
}

export function base64ToUint8Array(b64: string): Uint8Array {
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

export async function decodeAudioFileToWav(file: File | Blob): Promise<{
  wavBlob: Blob;
  base64: string;
  durationSecs: number;
  sampleRate: number;
}> {
  const arrayBuf = await file.arrayBuffer();
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
    const len = decoded.length;
    const mono = new Float32Array(len);
    const chCount = decoded.numberOfChannels;
    for (let ch = 0; ch < chCount; ch++) {
      const data = decoded.getChannelData(ch);
      for (let i = 0; i < len; i++) {
        mono[i] += data[i] / chCount;
      }
    }
    const wavBlob = encodeWavMono16(mono, decoded.sampleRate);
    const base64 = await blobToBase64(wavBlob);
    return {
      wavBlob,
      base64,
      durationSecs: decoded.duration,
      sampleRate: decoded.sampleRate,
    };
  } finally {
    await ctx.close().catch(() => {});
  }
}

export interface StreamingPcmPlayer {
  pushPcm16(bytes: Uint8Array, sampleRate?: number): void;
  stopPlayback(): void;
  finishToWav(): Blob;
  dispose(): void;
}

/**
 * Schedules incoming s16le mono PCM byte chunks onto Web Audio seamlessly while buffering all
 * raw PCM chunks so a complete downloadable WAV blob can be assembled when the stream finishes.
 */
export function createStreamingPcmPlayer(
  defaultSampleRate: number,
  enableAudioPlayback = true,
): StreamingPcmPlayer {
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  let ctx: AudioContext | null = enableAudioPlayback ? new AudioCtx() : null;
  let nextStartTime = 0;
  let playbackStopped = !enableAudioPlayback;
  let activeRate = defaultSampleRate;
  const rawChunks: Uint8Array[] = [];
  const activeSources = new Set<AudioBufferSourceNode>();
  let leftoverByte: number | null = null;

  const pushPcm16 = (incoming: Uint8Array, sampleRate?: number) => {
    if (sampleRate && sampleRate > 0) activeRate = sampleRate;
    let aligned: Uint8Array;
    if (leftoverByte !== null) {
      aligned = new Uint8Array(incoming.byteLength + 1);
      aligned[0] = leftoverByte;
      aligned.set(incoming, 1);
      leftoverByte = null;
    } else {
      aligned = incoming;
    }
    if (aligned.byteLength % 2 === 1) {
      leftoverByte = aligned[aligned.byteLength - 1];
      aligned = aligned.subarray(0, aligned.byteLength - 1);
    }
    if (aligned.byteLength === 0) return;

    const copy = new Uint8Array(aligned.byteLength);
    copy.set(aligned);
    rawChunks.push(copy);

    if (playbackStopped || !ctx) return;
    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => {});
    }

    const sampleCount = copy.byteLength / 2;
    const view = new DataView(copy.buffer, copy.byteOffset, copy.byteLength);
    const floats = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
      floats[i] = view.getInt16(i * 2, true) / 32768;
    }

    const audioBuf = ctx.createBuffer(1, sampleCount, activeRate);
    audioBuf.copyToChannel(floats, 0);
    const src = ctx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(ctx.destination);
    const now = ctx.currentTime;
    const startAt = Math.max(now + 0.02, nextStartTime);
    nextStartTime = startAt + audioBuf.duration;
    activeSources.add(src);
    src.onended = () => activeSources.delete(src);
    try {
      src.start(startAt);
    } catch {
      activeSources.delete(src);
    }
  };

  const stopPlayback = () => {
    playbackStopped = true;
    for (const src of activeSources) {
      try {
        src.stop();
      } catch {
        // Ignore already-stopped source.
      }
    }
    activeSources.clear();
    if (ctx) {
      void ctx.close().catch(() => {});
      ctx = null;
    }
  };

  const finishToWav = () => encodeWavFromPcm16Bytes(rawChunks, activeRate);

  const dispose = () => {
    stopPlayback();
  };

  return { pushPcm16, stopPlayback, finishToWav, dispose };
}

export function formatTimecode(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "00:00.00";
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  const cs = Math.floor((seconds - Math.floor(seconds)) * 100);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
}
