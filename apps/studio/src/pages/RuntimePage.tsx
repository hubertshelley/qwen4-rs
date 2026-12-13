import { Cpu, Download, Pin, Power, RefreshCw, XCircle } from "lucide-react";
import { useState } from "react";
import {
  cancelRuntimeJob,
  formatBytes,
  type JobRecord,
  loadRuntimeModel,
  type ModelSnapshot,
  type RuntimeStatus,
  unloadRuntimeModel,
} from "../runtimeApi";

interface RuntimePageProps {
  status: RuntimeStatus | null;
  models: ModelSnapshot[];
  jobs: JobRecord[];
  onRefresh: () => void;
}

export function RuntimePage({ status, models, jobs, onRefresh }: RuntimePageProps) {
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleLoad = async (id: string, pin: boolean) => {
    setBusyId(id);
    setError(null);
    try {
      await loadRuntimeModel(id, pin);
      onRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyId(null);
    }
  };

  const handleUnload = async (id?: string, all = false) => {
    setBusyId(all ? "__all__" : (id ?? null));
    setError(null);
    try {
      await unloadRuntimeModel(id, all);
      onRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyId(null);
    }
  };

  const usedPct =
    status && status.memoryBudgetBytes > 0
      ? Math.min(100, (status.deviceAllocatedBytes / status.memoryBudgetBytes) * 100)
      : 0;

  return (
    <div className="h-full overflow-y-auto bg-zinc-950 text-zinc-100 p-6">
      <div className="max-w-5xl mx-auto space-y-6">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-xl font-semibold tracking-tight">Models &amp; Runtime</h1>
            <p className="text-sm text-zinc-400">
              On-demand GPU model loading, memory budget enforcement, and instant unloading.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onRefresh}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-800"
            >
              <RefreshCw className="h-3.5 w-3.5" /> Refresh
            </button>
            <button
              type="button"
              disabled={busyId !== null}
              onClick={() => handleUnload(undefined, true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-red-900/60 bg-red-950/50 px-3 py-1.5 text-xs font-medium text-red-200 hover:bg-red-900/50 disabled:opacity-50"
            >
              <Power className="h-3.5 w-3.5" /> Unload All Idle
            </button>
          </div>
        </div>

        {error && (
          <div className="rounded-lg border border-red-800/70 bg-red-950/40 px-4 py-3 text-sm text-red-200">
            {error}
          </div>
        )}

        {status ? (
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-sm font-medium">
                <Cpu className="h-4 w-4 text-emerald-400" />
                <span>{status.deviceName}</span>
                <span className="rounded bg-zinc-800 px-2 py-0.5 text-xs text-zinc-300 uppercase">
                  {status.metalTier ?? status.backend}
                </span>
              </div>
              <div className="text-xs text-zinc-400">
                Allocated {formatBytes(status.deviceAllocatedBytes)} / Budget{" "}
                {formatBytes(status.memoryBudgetBytes)} (Max{" "}
                {formatBytes(status.recommendedMaxWorkingSetBytes)})
              </div>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-800">
              <div
                className="h-full rounded-full bg-emerald-500 transition-all"
                style={{ width: `${usedPct}%` }}
              />
            </div>
          </div>
        ) : (
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5 text-sm text-zinc-400">
            Runtime control plane (`/v1/runtime/status`) is not attached on this server instance.
            Start `tensa serve` to enable live model lifecycle controls.
          </div>
        )}

        <section className="space-y-3">
          <h2 className="text-sm font-medium uppercase tracking-wider text-zinc-400">
            Registered Models ({models.length})
          </h2>
          {models.length === 0 ? (
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-6 text-sm text-zinc-400">
              No models registered yet. Pass `--qwen4-model-dir &lt;DIR&gt;` to `tensa serve` to
              register a local checkpoint.
            </div>
          ) : (
            <div className="grid gap-3">
              {models.map((m) => {
                const isBusy = busyId === m.descriptor.id;
                const isReady = m.state === "ready";
                return (
                  <div
                    key={m.descriptor.id}
                    className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-zinc-800 bg-zinc-900/60 px-4 py-3.5"
                  >
                    <div className="space-y-1">
                      <div className="flex items-center gap-2">
                        <span className="font-medium text-zinc-100">{m.descriptor.id}</span>
                        <span
                          className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                            isReady
                              ? "bg-emerald-950 text-emerald-300 border border-emerald-800/60"
                              : "bg-zinc-800 text-zinc-400"
                          }`}
                        >
                          {m.state}
                        </span>
                        {m.pinned && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-amber-950/70 px-2 py-0.5 text-[11px] text-amber-300">
                            <Pin className="h-3 w-3" /> pinned
                          </span>
                        )}
                      </div>
                      <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-400">
                        <span>family: {m.descriptor.family}</span>
                        <span>caps: {m.descriptor.capabilities.join(", ")}</span>
                        <span>
                          mem: {formatBytes(isReady ? m.allocatedBytes : m.descriptor.estimatedBytes)}
                        </span>
                        <span>leases: {m.activeLeases}</span>
                        {m.idleSeconds !== undefined && <span>idle: {m.idleSeconds}s</span>}
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      {!isReady ? (
                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => handleLoad(m.descriptor.id, false)}
                          className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
                        >
                          <Download className="h-3.5 w-3.5" /> Load
                        </button>
                      ) : (
                        <button
                          type="button"
                          disabled={isBusy || m.activeLeases > 0}
                          onClick={() => handleUnload(m.descriptor.id, false)}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-700 disabled:opacity-50"
                        >
                          <Power className="h-3.5 w-3.5" /> Unload
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {jobs.length > 0 && (
          <section className="space-y-3">
            <h2 className="text-sm font-medium uppercase tracking-wider text-zinc-400">
              Async Jobs ({jobs.length})
            </h2>
            <div className="grid gap-2">
              {jobs.map((job) => (
                <div
                  key={job.id}
                  className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-900/50 px-4 py-2.5 text-xs"
                >
                  <div className="space-y-0.5">
                    <div className="font-mono text-zinc-200">
                      {job.capability} · {job.modelId} · {job.state} ({Math.round(job.progress * 100)}
                      %)
                    </div>
                    <div className="text-zinc-400">{job.stage}</div>
                  </div>
                  {(job.state === "queued" ||
                    job.state === "loading_model" ||
                    job.state === "running") && (
                    <button
                      type="button"
                      onClick={() => {
                        void cancelRuntimeJob(job.id).then(onRefresh);
                      }}
                      className="inline-flex items-center gap-1 text-red-300 hover:text-red-200"
                    >
                      <XCircle className="h-3.5 w-3.5" /> Cancel
                    </button>
                  )}
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}
