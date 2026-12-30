"""PyTorch single-utterance baseline benchmark for SenseVoice-Small (CPU/GPU)."""

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp.common import (
    SampleRecord,
    get_peak_rss_mb,
    get_peak_vram_mb,
    load_manifest,
    now_s,
    save_bench_result,
    save_transcripts,
    summarize_latencies,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="iic/SenseVoiceSmall")
    parser.add_argument("--manifest", type=Path, help="Path to manifest.jsonl")
    parser.add_argument("--smoke", action="store_true", help="Run built-in example clips")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU intra-op threads")
    parser.add_argument("--language", default="zh")
    parser.add_argument("--use-itn", action="store_true", default=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--machine", default="unknown")
    parser.add_argument("--config-name", default="baseline")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path")
    parser.add_argument("--hyp-dir", type=Path, help="Directory to save <id>.txt transcripts")
    return parser.parse_args()


def _build_smoke_records(model_path: str) -> List[SampleRecord]:
    import soundfile as sf

    example_dir = Path(model_path) / "example"
    records: List[SampleRecord] = []
    for name in ("zh.mp3", "en.mp3"):
        path = example_dir / name
        if path.is_file():
            info = sf.info(str(path))
            records.append(SampleRecord(id=path.stem, audio_path=path, duration_s=float(info.duration)))
    if not records:
        raise FileNotFoundError(f"No smoke audio files found under {example_dir}")
    return records


def _run_once(
    model,
    infer_kwargs: dict,
    records: List[SampleRecord],
    device: str,
    dtype: str,
    language: str,
    use_itn: bool,
) -> Tuple[List[float], List[float], Dict[str, str]]:
    from contextlib import nullcontext
    import torch
    from funasr.utils.postprocess_utils import rich_transcription_postprocess

    e2e_ms: List[float] = []
    infer_ms: List[float] = []
    transcripts: Dict[str, str] = {}
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.float16)
        if dtype == "fp16" and device.startswith("cuda")
        else nullcontext()
    )

    with torch.no_grad(), amp_ctx:
        for rec in records:
            t0 = now_s(device)
            res, meta = model.inference(
                data_in=str(rec.audio_path),
                language=language,
                use_itn=use_itn,
                ban_emo_unk=False,
                **infer_kwargs,
            )
            dt_s = now_s(device) - t0
            prep_s = float(meta.get("load_data", 0.0)) + float(meta.get("extract_feat", 0.0))
            e2e_ms.append(dt_s * 1000.0)
            infer_ms.append(max(dt_s - prep_s, 0.0) * 1000.0)
            transcripts[rec.id] = rich_transcription_postprocess(res[0]["text"])
    return e2e_ms, infer_ms, transcripts


def main() -> None:
    args = parse_args()
    if not args.smoke and args.manifest is None:
        raise SystemExit("Pass either --manifest <path> or --smoke.")

    import torch
    from model import SenseVoiceSmall

    if args.device == "cpu":
        torch.set_num_threads(args.threads)

    model, infer_kwargs = SenseVoiceSmall.from_pretrained(model=args.model_id, device=args.device)
    model.eval()
    records = _build_smoke_records(infer_kwargs["model_path"]) if args.smoke else load_manifest(args.manifest)

    for i in range(args.warmup):
        sample = records[i % len(records)]
        _run_once(model, infer_kwargs, [sample], args.device, args.dtype, args.language, args.use_itn)

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(args.device)

    all_e2e_ms: List[float] = []
    all_infer_ms: List[float] = []
    transcripts: Dict[str, str] = {}
    for _ in range(args.repeats):
        e2e_ms, infer_ms, transcripts = _run_once(
            model, infer_kwargs, records, args.device, args.dtype, args.language, args.use_itn
        )
        all_e2e_ms.extend(e2e_ms)
        all_infer_ms.extend(infer_ms)

    total_audio_s = sum(r.duration_s for r in records)
    e2e_time_s = sum(all_e2e_ms) / 1000.0 / args.repeats
    infer_time_s = sum(all_infer_ms) / 1000.0 / args.repeats
    payload = {
        "machine": args.machine,
        "config": args.config_name,
        "device": args.device,
        "dtype": args.dtype,
        "threads": args.threads if args.device == "cpu" else None,
        "batch_size": 1,
        "warmup_runs": args.warmup,
        "repeat_runs": args.repeats,
        "n_utterances": len(records),
        "total_audio_s": round(total_audio_s, 3),
        "e2e_time_s": round(e2e_time_s, 4),
        "infer_time_s": round(infer_time_s, 4),
        "rtf": round(infer_time_s / total_audio_s, 5) if total_audio_s > 0 else None,
        "latency_ms": summarize_latencies(all_infer_ms),
        "e2e_latency_ms": summarize_latencies(all_e2e_ms),
        "throughput_audio_s_per_s": round(total_audio_s / infer_time_s, 3) if infer_time_s > 0 else None,
        "peak_rss_mb": get_peak_rss_mb(),
        "peak_vram_mb": get_peak_vram_mb(args.device),
        "cer": None,
        "extra": {"smoke": args.smoke},
    }
    save_bench_result(args.output, payload)
    if args.hyp_dir is not None:
        save_transcripts(args.hyp_dir, transcripts)
    print(f"[{args.config_name}] rtf={payload['rtf']} infer_s={payload['infer_time_s']} e2e_s={payload['e2e_time_s']}")


if __name__ == "__main__":
    main()
