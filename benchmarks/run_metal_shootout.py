#!/usr/bin/env python3
"""Reproducible Apple Silicon (Metal) shootout benchmark for tensa vs mlx-vlm, mlx-audio, and whisper.cpp.

Runs serially (one model resident at a time) so 48-64 GB Macs never oversubscribe unified memory.
Writes timestamped JSON output into benchmarks/results/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

PROMPT_LLM = "Implement a thread-safe generic LRU cache in Rust with O(1) get and put. Output code only."
PROMPT_TTS = "Native CUDA Tensor Cores and unified on-demand memory make multimodal inference effortless."


def wait_health(url: str, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"tensa server at {url} did not become healthy in {timeout_s}s")


def bench_tensa_multimodal(tmp: Path, port: int) -> dict:
    url = f"http://127.0.0.1:{port}"
    log_path = tmp / "tensa-server.log"
    with log_path.open("wb") as log_f:
        proc = subprocess.Popen(
            ["tensa", "serve", "--bind", f"127.0.0.1:{port}", "--data-dir", str(tmp / "data")],
            stdout=log_f,
            stderr=subprocess.STDOUT,
        )
    results: dict = {"tts_voxcpm2": [], "asr_cohere_dual": []}
    try:
        wait_health(url)
        # 1. VoxCPM2 warm synthesis
        subprocess.run(
            ["tensa", "--url", url, "tts", "-m", "voxcpm2-8bit", "Warmup utterance.", "-o", str(tmp / "warm.wav")],
            check=True,
        )
        ref_48k = tmp / "ref_48k.wav"
        for i in range(2):
            out = ref_48k if i == 0 else tmp / f"vox_{i}.wav"
            ts = time.perf_counter()
            subprocess.run(
                ["tensa", "--url", url, "tts", "-m", "voxcpm2-8bit", PROMPT_TTS, "-o", str(out)],
                check=True,
            )
            dt_s = time.perf_counter() - ts
            with wave.open(str(out), "rb") as w:
                dur = w.getnframes() / w.getframerate()
            results["tts_voxcpm2"].append({"wall_s": round(dt_s, 3), "audio_s": round(dur, 2), "rtf": round(dur / dt_s, 2)})
        subprocess.run(["tensa", "--url", url, "unload", "--all"], check=True, stdout=subprocess.DEVNULL)

        # 2. Cohere ASR dual on exact same WAV
        subprocess.run(
            ["tensa", "--url", url, "asr", "-m", "cohere-transcribe-nano", "--dual", "--format", "json", str(ref_48k)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        with wave.open(str(ref_48k), "rb") as w:
            ref_dur = w.getnframes() / w.getframerate()
        for _ in range(3):
            ts = time.perf_counter()
            subprocess.run(
                ["tensa", "--url", url, "asr", "-m", "cohere-transcribe-nano", "--dual", "--format", "json", str(ref_48k)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            dt_s = time.perf_counter() - ts
            results["asr_cohere_dual"].append(
                {"wall_ms": round(dt_s * 1000, 1), "audio_s": round(ref_dur, 2), "rtf": round(ref_dur / dt_s, 2)}
            )
        subprocess.run(["tensa", "--url", url, "unload", "--all"], check=True, stdout=subprocess.DEVNULL)
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    return results


def bench_whisper_cpp(ref_48k: Path, tmp: Path) -> dict | None:
    if not shutil.which("whisper-cli") or not shutil.which("afconvert"):
        return None
    ref_16k = tmp / "ref_16k.wav"
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(ref_48k), str(ref_16k)], check=True)
    model_bin = tmp / "ggml-large-v3-turbo-q5_0.bin"
    subprocess.run(
        [
            "curl",
            "-sL",
            "-o",
            str(model_bin),
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        ],
        check=True,
    )
    subprocess.run(["whisper-cli", "-m", str(model_bin), "-f", str(ref_16k), "-nt"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with wave.open(str(ref_16k), "rb") as w:
        dur = w.getnframes() / w.getframerate()
    runs = []
    for _ in range(3):
        ts = time.perf_counter()
        subprocess.run(["whisper-cli", "-m", str(model_bin), "-f", str(ref_16k), "-nt"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        dt_s = time.perf_counter() - ts
        runs.append({"wall_ms": round(dt_s * 1000, 1), "audio_s": round(dur, 2), "rtf": round(dur / dt_s, 2)})
    model_bin.unlink(missing_ok=True)
    return {"model": "ggml-large-v3-turbo-q5_0.bin", "runs_e2e": runs}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible Apple Silicon Metal shootout benchmarks.")
    parser.add_argument("--port", type=int, default=18429, help="Temporary tensa serve port")
    parser.add_argument("--out", type=Path, help="Output JSON path (defaults to benchmarks/results/<date>-metal.json)")
    args = parser.parse_args()

    out_path = args.out or Path(__file__).parent / "results" / f"{dt.date.today().isoformat()}-m5-pro-metal.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="tensa-metal-shootout-") as td:
        tmp = Path(td)
        report = {
            "date": dt.date.today().isoformat(),
            "tensa_multimodal": bench_tensa_multimodal(tmp, args.port),
            "whisper_cpp": bench_whisper_cpp(tmp / "ref_48k.wav", tmp),
        }

    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote benchmark report to {out_path}")


if __name__ == "__main__":
    main()
