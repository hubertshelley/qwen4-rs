export type ModelCapability = "chat" | "tts" | "asr" | "music" | "video" | "svg";
export type ModelState = "unloaded" | "loading" | "ready" | "unloading";

export interface RuntimeStatus {
  deviceName: string;
  backend: string;
  metalTier?: string;
  recommendedMaxWorkingSetBytes: number;
  memoryBudgetBytes: number;
  deviceAllocatedBytes: number;
  trackedModelBytes: number;
  loadedModels: number;
  registeredModels: number;
}

export interface ModelDescriptor {
  id: string;
  family: string;
  capabilities: ModelCapability[];
  estimatedBytes: number;
  sourcePath?: string;
  defaultKeepAliveS?: number;
}

export interface ModelSnapshot {
  descriptor: ModelDescriptor;
  state: ModelState;
  allocatedBytes: number;
  activeLeases: number;
  pinned: boolean;
  keepAliveS?: number;
  idleSeconds?: number;
  loadedAtUnixS?: number;
}

export interface JobRecord {
  id: string;
  capability: ModelCapability;
  modelId: string;
  state: "queued" | "loading_model" | "running" | "completed" | "failed" | "cancelled";
  progress: number;
  stage: string;
  artifactId?: string;
  error?: string;
}

export async function fetchRuntimeStatus(): Promise<RuntimeStatus | null> {
  try {
    const resp = await fetch("/v1/runtime/status");
    if (!resp.ok) return null;
    return (await resp.json()) as RuntimeStatus;
  } catch {
    return null;
  }
}

export async function fetchRuntimeModels(): Promise<ModelSnapshot[]> {
  try {
    const resp = await fetch("/v1/runtime/models");
    if (!resp.ok) return [];
    const data = (await resp.json()) as { models?: ModelSnapshot[] };
    return data.models ?? [];
  } catch {
    return [];
  }
}

export async function fetchJobs(): Promise<JobRecord[]> {
  try {
    const resp = await fetch("/v1/jobs");
    if (!resp.ok) return [];
    const data = (await resp.json()) as { jobs?: JobRecord[] };
    return data.jobs ?? [];
  } catch {
    return [];
  }
}

export async function loadRuntimeModel(modelId: string, pin = false): Promise<void> {
  const resp = await fetch("/v1/runtime/models/load", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ modelId, pin }),
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(text || `HTTP ${resp.status}`);
  }
}

export async function unloadRuntimeModel(modelId?: string, all = false): Promise<void> {
  const resp = await fetch("/v1/runtime/models/unload", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ modelId, all }),
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(text || `HTTP ${resp.status}`);
  }
}

export async function cancelRuntimeJob(jobId: string): Promise<void> {
  await fetch(`/v1/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
}

export function formatBytes(bytes: number): string {
  const gib = 1024 ** 3;
  if (bytes >= gib) return `${(bytes / gib).toFixed(2)} GiB`;
  const mib = 1024 ** 2;
  if (bytes >= mib) return `${(bytes / mib).toFixed(0)} MiB`;
  return `${Math.round(bytes / 1024)} KiB`;
}
