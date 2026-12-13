#!/usr/bin/env python3
"""Reproducible NVIDIA CUDA shootout benchmark (vLLM, Ollama, faster-whisper, PyTorch Whisper).

Run on a Linux NVIDIA GPU host (e.g. A100-SXM4-40GB) with vllm, faster-whisper, transformers,
and ollama installed. Writes structured JSON results for comparison against `tensa`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.request
from pathlib import Path

PROMPT_LLM = "Implement a thread-safe generic LRU cache in Rust with O(1) get and put. Output code only."


def bench_vllm(model_repo: str) -> dict:
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(
        model=model_repo,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        dtype="bfloat16",
    )
    t_load = time.perf_counter() - t0
    tok = llm.get_tokenizer()
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": PROMPT_LLM}],
        tokenize=False,
        add_generation_prompt=True,
    )
    _ = llm.generate([prompt], SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)

    sp = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)
    b1 = []
    for _ in range(3):
        t1 = time.perf_counter()
        outs = llm.generate([prompt], sp, use_tqdm=False)
        elapsed = time.perf_counter() - t1
        n = len(outs[0].outputs[0].token_ids)
        b1.append(round(n / elapsed, 2))

    batches = {}
    for bs in (8, 16):
        t1 = time.perf_counter()
        outs = llm.generate([prompt] * bs, sp, use_tqdm=False)
        elapsed = time.perf_counter() - t1
        total = sum(len(o.outputs[0].token_ids) for o in outs)
        batches[f"batch_{bs}"] = {
            "agg_tok_s": round(total / elapsed, 2),
            "per_req_tok_s": round(total / elapsed / bs, 2),
        }

    return {
        "engine": "vLLM",
        "version": vllm.__version__,
        "torch": torch.__version__,
        "checkpoint": model_repo,
        "load_s": round(t_load, 2),
        "batch_1_runs_tok_s": b1,
        "batch_1_best_tok_s": max(b1),
        **batches,
    }


def bench_ollama(model_name: str, base_url: str = "http://127.0.0.1:11434") -> dict:
    def call(num_predict: int) -> dict:
        payload = json.dumps(
            {
                "model": model_name,
                "messages": [{"role": "user", "content": PROMPT_LLM}],
                "stream": False,
                "think": False,
                "options": {"temperature": 0.0, "num_predict": num_predict},
            }
        ).encode()
        req = urllib.request.Request(f"{base_url}/api/chat", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read())

    _ = call(16)
    runs = []
    for _ in range(2):
        data = call(256)
        tps = data["eval_count"] / max(data["eval_duration"] / 1e9, 1e-6)
        runs.append(round(tps, 2))
    return {"engine": "Ollama", "checkpoint": model_name, "batch_1_runs_tok_s": runs, "batch_1_best_tok_s": max(runs)}


def bench_asr(wav_16k: Path) -> dict:
    import soundfile as sf
    import torch
    import transformers
    import faster_whisper
    from faster_whisper import WhisperModel
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    audio, sr = sf.read(str(wav_16k), dtype="float32")
    dur = len(audio) / sr

    fw = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    _ = list(fw.transcribe(audio, beam_size=1)[0])
    fw_b1 = []
    for _ in range(3):
        ts = time.perf_counter()
        segs, _ = fw.transcribe(audio, beam_size=1)
        _ = list(segs)
        fw_b1.append(round((time.perf_counter() - ts) * 1000, 1))

    pt = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.bfloat16).to("cuda")
    proc = AutoProcessor.from_pretrained("openai/whisper-large-v3-turbo")

    def run_pt() -> float:
        feats = proc(audio, sampling_rate=sr, return_tensors="pt").input_features.to("cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.inference_mode():
            _ = pt.generate(feats, max_new_tokens=128)
        torch.cuda.synchronize()
        return (time.perf_counter() - ts) * 1000

    _ = run_pt()
    pt_runs = [round(run_pt(), 1) for _ in range(3)]
    return {
        "audio_duration_s": round(dur, 2),
        "faster_whisper": {"version": faster_whisper.__version__, "beam_1_ms": fw_b1, "best_rtf": round(dur / (min(fw_b1) / 1000), 2)},
        "pytorch_whisper": {"torch": torch.__version__, "transformers": transformers.__version__, "bf16_ms": pt_runs, "best_rtf": round(dur / (min(pt_runs) / 1000), 2)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible NVIDIA CUDA shootout benchmarks.")
    parser.add_argument("--vllm-model", default="Brian6145/Qwen4-35B-A3B-AWQ-INT4")
    parser.add_argument("--ollama-model", default="qwen3.5:35b")
    parser.add_argument("--wav-16k", type=Path, help="Optional 16 kHz WAV file for ASR comparison")
    parser.add_argument("--skip-vllm", action="store_true")
    parser.add_argument("--skip-ollama", action="store_true")
    parser.add_argument("--out", type=Path, help="Output JSON path")
    args = parser.parse_args()

    out_path = args.out or Path(__file__).parent / "results" / f"{dt.date.today().isoformat()}-cuda.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {"date": dt.date.today().isoformat()}

    if not args.skip_ollama:
        report["ollama"] = bench_ollama(args.ollama_model)
    if not args.skip_vllm:
        report["vllm"] = bench_vllm(args.vllm_model)
    if args.wav_16k:
        report["asr"] = bench_asr(args.wav_16k)

    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote benchmark report to {out_path}")


if __name__ == "__main__":
    main()
