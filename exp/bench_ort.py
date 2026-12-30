"""ONNX Runtime CPU benchmark for SenseVoice-Small (FP32 / INT8, Arena, threads, NumPy CTC)."""

import argparse
from pathlib import Path
import re
import sys
from typing import Dict, List, Tuple

import librosa
import numpy as np
import onnxruntime as ort
import sentencepiece as spm
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp.common import (
    SampleRecord,
    get_peak_rss_mb,
    load_manifest,
    now_s,
    save_bench_result,
    save_transcripts,
    summarize_latencies,
)
from utils.frontend import WavFrontend
from utils.infer_utils import read_yaml

LID_MAP = {"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12, "nospeech": 13}
TEXTNORM_MAP = {"withitn": 14, "woitn": 15}
TAG_RE = re.compile(r"<\|[^|]+?\|>")
GRAPH_OPT_MAP = {
    "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


def ctc_greedy_decode_numpy(logits: np.ndarray, length: int, blank_id: int = 0) -> List[int]:
    """Greedy CTC collapse in NumPy to avoid PyTorch tensor roundtrips."""
    ids = np.argmax(logits[:length], axis=-1)
    if ids.size == 0:
        return []
    keep = np.empty(ids.shape, dtype=bool)
    keep[0] = True
    keep[1:] = ids[1:] != ids[:-1]
    collapsed = ids[keep]
    return collapsed[collapsed != blank_id].tolist()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-dir", type=Path, required=True, help="Directory with model(.onnx/_quant.onnx), config.yaml, am.mvn, bpe")
    parser.add_argument("--quantize", action="store_true", help="Load model_quant.onnx instead of model.onnx")
    parser.add_argument("--manifest", type=Path, help="Path to manifest.jsonl")
    parser.add_argument("--smoke-dir", type=Path, help="Directory with example/*.mp3 for smoke testing")
    parser.add_argument("--threads", type=int, default=4, help="ORT intra_op_num_threads")
    parser.add_argument("--inter-threads", type=int, default=1, help="ORT inter_op_num_threads")
    parser.add_argument("--graph-opt", choices=("disable", "basic", "all"), default="all")
    parser.add_argument("--no-cpu-mem-arena", action="store_true", help="Disable CPU memory arena (ablation)")
    parser.add_argument("--language", choices=tuple(LID_MAP.keys()), default="zh")
    parser.add_argument("--use-itn", action="store_true", default=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--machine", default="fedora-thinkpad")
    parser.add_argument("--config-name", default="ort-fp32")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hyp-dir", type=Path)
    return parser.parse_args()


def build_session(
    onnx_path: Path,
    threads: int,
    inter_threads: int,
    graph_opt: str,
    enable_arena: bool,
) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = inter_threads
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = enable_arena
    opts.enable_mem_pattern = enable_arena
    opts.graph_optimization_level = GRAPH_OPT_MAP[graph_opt]
    opts.log_severity_level = 3
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _build_smoke_records(smoke_dir: Path) -> List[SampleRecord]:
    example_dir = smoke_dir / "example" if (smoke_dir / "example").is_dir() else smoke_dir
    records: List[SampleRecord] = []
    for name in ("zh.mp3", "en.mp3"):
        path = example_dir / name
        if path.is_file():
            records.append(SampleRecord(id=path.stem, audio_path=path, duration_s=float(sf.info(str(path)).duration)))
    if not records:
        raise FileNotFoundError(f"No smoke clips found in {example_dir}")
    return records


def _run_once(
    session: ort.InferenceSession,
    frontend: WavFrontend,
    sp: spm.SentencePieceProcessor,
    records: List[SampleRecord],
    lang_id: int,
    norm_id: int,
) -> Tuple[List[float], List[float], Dict[str, str]]:
    in_names = [i.name for i in session.get_inputs()]
    out_names = [o.name for o in session.get_outputs()]
    sample_rate = frontend.opts.frame_opts.samp_freq
    lang_arr = np.asarray([lang_id], dtype=np.int32)
    norm_arr = np.asarray([norm_id], dtype=np.int32)

    e2e_ms: List[float] = []
    infer_ms: List[float] = []
    transcripts: Dict[str, str] = {}

    for rec in records:
        t_e2e = now_s("cpu")
        wav, _ = librosa.load(str(rec.audio_path), sr=sample_rate)
        speech, _ = frontend.fbank(wav)
        feats, feat_len = frontend.lfr_cmvn(speech)
        feats = feats[None, :, :].astype(np.float32, copy=False)
        feats_len = np.asarray([feat_len], dtype=np.int32)

        t_inf = now_s("cpu")
        ctc_logits, enc_lens = session.run(
            out_names,
            dict(zip(in_names, (feats, feats_len, lang_arr, norm_arr))),
        )
        token_ids = ctc_greedy_decode_numpy(ctc_logits[0], int(enc_lens[0]), blank_id=0)
        raw_text = sp.decode(token_ids)
        t_end = now_s("cpu")

        e2e_ms.append((t_end - t_e2e) * 1000.0)
        infer_ms.append((t_end - t_inf) * 1000.0)
        transcripts[rec.id] = TAG_RE.sub("", raw_text).strip()
    return e2e_ms, infer_ms, transcripts


def main() -> None:
    args = parse_args()
    if args.manifest is None and args.smoke_dir is None:
        raise SystemExit("Pass either --manifest <path> or --smoke-dir <path>.")

    onnx_name = "model_quant.onnx" if args.quantize else "model.onnx"
    onnx_path = args.onnx_dir / onnx_name
    config = read_yaml(args.onnx_dir / "config.yaml")
    config["frontend_conf"]["cmvn_file"] = str(args.onnx_dir / "am.mvn")
    frontend = WavFrontend(**config["frontend_conf"])

    sp = spm.SentencePieceProcessor()
    sp.load(str(args.onnx_dir / "chn_jpn_yue_eng_ko_spectok.bpe.model"))

    enable_arena = not args.no_cpu_mem_arena
    session = build_session(onnx_path, args.threads, args.inter_threads, args.graph_opt, enable_arena)
    records = _build_smoke_records(args.smoke_dir) if args.smoke_dir is not None else load_manifest(args.manifest)

    lang_id = LID_MAP[args.language]
    norm_id = TEXTNORM_MAP["withitn" if args.use_itn else "woitn"]

    for i in range(args.warmup):
        _run_once(session, frontend, sp, [records[i % len(records)]], lang_id, norm_id)

    all_e2e_ms: List[float] = []
    all_infer_ms: List[float] = []
    transcripts: Dict[str, str] = {}
    for _ in range(args.repeats):
        e2e_ms, infer_ms, transcripts = _run_once(session, frontend, sp, records, lang_id, norm_id)
        all_e2e_ms.extend(e2e_ms)
        all_infer_ms.extend(infer_ms)

    total_audio_s = sum(r.duration_s for r in records)
    e2e_time_s = sum(all_e2e_ms) / 1000.0 / args.repeats
    infer_time_s = sum(all_infer_ms) / 1000.0 / args.repeats
    payload = {
        "machine": args.machine,
        "config": args.config_name,
        "device": "cpu",
        "dtype": "int8" if args.quantize else "fp32",
        "threads": args.threads,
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
        "peak_vram_mb": None,
        "cer": None,
        "extra": {
            "cpu_mem_arena": enable_arena,
            "graph_opt": args.graph_opt,
            "inter_threads": args.inter_threads,
            "numpy_ctc": True,
        },
    }
    save_bench_result(args.output, payload)
    if args.hyp_dir is not None:
        save_transcripts(args.hyp_dir, transcripts)
    print(f"[{args.config_name}] rtf={payload['rtf']} infer_s={payload['infer_time_s']} e2e_s={payload['e2e_time_s']}")


if __name__ == "__main__":
    main()
