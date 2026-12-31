#!/usr/bin/env python3
"""Windows GPU benchmark for SenseVoice-Small: PyTorch FP32/FP16 and ORT CUDA EP.

Loads the official iic/SenseVoiceSmall (PyTorch) and iic/SenseVoiceSmall-onnx
(ONNX Runtime CUDAExecutionProvider) releases on the shared deterministic
200-utterance AISHELL-1 manifest. Every timed call is bracketed by
torch.cuda.synchronize() (via exp.common.now_s) and peak VRAM is recorded.
"""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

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

LID_MAP = {"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12, "nospeech": 13}
TEXTNORM_MAP = {"withitn": 14, "woitn": 15}
TAG_RE = re.compile(r"<\|[^|]+?\|>")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("pt", "ort"), required=True)
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32",
                        help="PyTorch autocast dtype (backend=pt only)")
    parser.add_argument("--model-id", default="iic/SenseVoiceSmall")
    parser.add_argument("--onnx-model-id", default="iic/SenseVoiceSmall-onnx")
    parser.add_argument("--onnx-dir", type=Path, default=None,
                        help="Local dir of the ONNX release (default: ModelScope snapshot)")
    parser.add_argument("--fp32-onnx-dir", type=Path, default=None,
                        help="Local dir for the FP32 ONNX exported from official weights "
                             "(default: ../outputs_onnx_win, outside Git)")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--language", choices=tuple(LID_MAP.keys()), default="zh")
    parser.add_argument("--use-itn", action="store_true", default=True)
    parser.add_argument("--intra-threads", type=int, default=1, help="ORT CPU fallback threads")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--machine", default="win-b")
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hyp-dir", type=Path)
    return parser.parse_args()


def setup_cuda_dll_path() -> None:
    """Prepend the CUDA 13 / cuDNN runtime DLL dirs bundled in the venv to PATH.

    ORT 1.32 GPU builds load cublasLt64_13.dll & co. at session creation; without
    these dirs on PATH the CUDA EP silently falls back to CPUExecutionProvider.
    Must run before importing onnxruntime.
    """
    import sysconfig

    site = Path(sysconfig.get_paths()["purelib"])
    for rel in ("nvidia/cu13/bin/x86_64", "nvidia/cudnn/bin"):
        dll_dir = site / rel
        if dll_dir.is_dir():
            os.environ["PATH"] = f"{dll_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def gpu_used_mb() -> Optional[float]:
    import torch

    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    return (total - free) / (1024.0 * 1024.0)


def assemble_payload(
    args: argparse.Namespace,
    records: List[SampleRecord],
    e2e_ms: List[float],
    infer_ms: List[float],
    dtype: str,
    peak_vram_mb: Optional[float],
    extra: Dict,
) -> Dict:
    total_audio_s = sum(r.duration_s for r in records)
    e2e_time_s = sum(e2e_ms) / 1000.0 / args.repeats
    infer_time_s = sum(infer_ms) / 1000.0 / args.repeats
    return {
        "machine": args.machine,
        "config": args.config_name,
        "device": args.device,
        "dtype": dtype,
        "threads": None,
        "batch_size": 1,
        "warmup_runs": args.warmup,
        "repeat_runs": args.repeats,
        "n_utterances": len(records),
        "total_audio_s": round(total_audio_s, 3),
        "e2e_time_s": round(e2e_time_s, 4),
        "infer_time_s": round(infer_time_s, 4),
        "rtf": round(infer_time_s / total_audio_s, 5) if total_audio_s > 0 else None,
        "latency_ms": summarize_latencies(infer_ms),
        "e2e_latency_ms": summarize_latencies(e2e_ms),
        "throughput_audio_s_per_s": round(total_audio_s / infer_time_s, 3) if infer_time_s > 0 else None,
        "peak_rss_mb": get_peak_rss_mb(),
        "peak_vram_mb": peak_vram_mb,
        "cer": None,
        "extra": extra,
    }


def run_pt(args: argparse.Namespace, records: List[SampleRecord]) -> Tuple[Dict, Dict[str, str]]:
    import torch
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
    from model import SenseVoiceSmall

    model, infer_kwargs = SenseVoiceSmall.from_pretrained(model=args.model_id, device=args.device)
    model.eval()
    amp_ctx = {
        "fp32": nullcontext(),
        "fp16": torch.amp.autocast("cuda", dtype=torch.float16),
        "bf16": torch.amp.autocast("cuda", dtype=torch.bfloat16),
    }[args.dtype]

    def run_once(rec: SampleRecord) -> Tuple[float, float, str]:
        t0 = now_s(args.device)
        res, meta = model.inference(
            data_in=str(rec.audio_path),
            language=args.language,
            use_itn=args.use_itn,
            ban_emo_unk=False,
            **infer_kwargs,
        )
        dt_s = now_s(args.device) - t0
        prep_s = float(meta.get("load_data", 0.0)) + float(meta.get("extract_feat", 0.0))
        e2e_ms = dt_s * 1000.0
        infer_ms = max(dt_s - prep_s, 0.0) * 1000.0
        text = rich_transcription_postprocess(res[0]["text"])
        return e2e_ms, infer_ms, text

    with torch.no_grad(), amp_ctx:
        for i in range(args.warmup):
            run_once(records[i % len(records)])

        if args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(args.device)

        all_e2e_ms: List[float] = []
        all_infer_ms: List[float] = []
        transcripts: Dict[str, str] = {}
        for _ in range(args.repeats):
            for rec in records:
                e2e_ms, infer_ms, text = run_once(rec)
                all_e2e_ms.append(e2e_ms)
                all_infer_ms.append(infer_ms)
                transcripts[rec.id] = text

    payload = assemble_payload(
        args,
        records,
        all_e2e_ms,
        all_infer_ms,
        dtype=args.dtype,
        peak_vram_mb=get_peak_vram_mb(args.device),
        extra={
            "backend": "pytorch",
            "amp": args.dtype if args.dtype != "fp32" else None,
            "torch_version": torch.__version__,
        },
    )
    return payload, transcripts


def ctc_greedy_decode_numpy(logits: np.ndarray, length: int, blank_id: int = 0) -> List[int]:
    ids = np.argmax(logits[:length], axis=-1)
    if ids.size == 0:
        return []
    keep = np.empty(ids.shape, dtype=bool)
    keep[0] = True
    keep[1:] = ids[1:] != ids[:-1]
    collapsed = ids[keep]
    return collapsed[collapsed != blank_id].tolist()


def resolve_onnx_dir(args: argparse.Namespace) -> Path:
    if args.onnx_dir is not None:
        return args.onnx_dir
    from modelscope import snapshot_download

    files = ["config.yaml", "am.mvn", "*.onnx", "*.bpe.model"]
    path = Path(snapshot_download(args.onnx_model_id, allow_patterns=files))
    if not all((path / n).is_file() for n in ("config.yaml", "am.mvn")):
        path = Path(snapshot_download(args.onnx_model_id))
    return path


def resolve_onnx_file(onnx_dir: Path) -> Path:
    """Official iic/SenseVoiceSmall-onnx ships model_quant.onnx; prefer model.onnx if present."""
    for name in ("model.onnx", "model_quant.onnx"):
        candidate = onnx_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No ONNX graph (model.onnx / model_quant.onnx) under {onnx_dir}")


def export_fp32_onnx(model_id: str, out_dir: Path) -> Path:
    """Export FP32 ONNX from the official PyTorch release (upstream export.py flow).

    The published iic/SenseVoiceSmall-onnx repo only ships the INT8 graph
    (model_quant.onnx); its MatMulInteger nodes have no CUDA EP kernel and fall
    back to CPU. An FP32 graph exported from the official iic/SenseVoiceSmall
    weights lets CUDAExecutionProvider run the whole encoder on GPU.
    """
    import inspect
    import shutil

    import torch
    from model import SenseVoiceSmall

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    model, kwargs = SenseVoiceSmall.from_pretrained(model=model_id, device="cpu")
    src_dir = Path(kwargs.get("model_path") or Path(kwargs["init_param"]).parent)
    for name in ("config.yaml", "am.mvn", "chn_jpn_yue_eng_ko_spectok.bpe.model"):
        if (src_dir / name).is_file():
            shutil.copy2(src_dir / name, out_dir / name)
    if onnx_path.is_file():
        return onnx_path

    rebuilt = model.export(type="onnx", quantize=False)
    kwargs.pop("model", None)
    export_mod = rebuilt.export(**kwargs)
    export_mod.eval()
    dummy = export_mod.export_dummy_inputs()
    export_kwargs = dict(
        opset_version=14,
        input_names=export_mod.export_input_names(),
        output_names=export_mod.export_output_names(),
        dynamic_axes=export_mod.export_dynamic_axes(),
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(export_mod, dummy, str(onnx_path), **export_kwargs)
    return onnx_path


def select_onnx_dir(args: argparse.Namespace) -> Tuple[Path, str]:
    """Pick the ONNX graph dir: explicit --onnx-dir, official FP32 if published, else local FP32 export."""
    if args.onnx_dir is not None:
        return args.onnx_dir, "explicit --onnx-dir"
    official = resolve_onnx_dir(args)
    if (official / "model.onnx").is_file():
        return official, f"official {args.onnx_model_id} (model.onnx)"
    fp32_dir = args.fp32_onnx_dir or (ROOT.parent / "outputs_onnx_win")
    if not (fp32_dir / "model.onnx").is_file():
        export_fp32_onnx(args.model_id, fp32_dir)
    return fp32_dir, f"FP32 exported from official {args.model_id} (upstream export.py flow)"


def resolve_bpe(onnx_dir: Path, model_id: str) -> Path:
    bpe = onnx_dir / "chn_jpn_yue_eng_ko_spectok.bpe.model"
    if bpe.is_file():
        return bpe
    from modelscope import snapshot_download

    snap = Path(snapshot_download(model_id, allow_patterns=["chn_jpn_yue_eng_ko_spectok.bpe.model"]))
    return snap / bpe.name


def map_ort_io(session) -> Tuple[Dict[str, str], Dict[str, str]]:
    ins = [i.name for i in session.get_inputs()]
    outs = [o.name for o in session.get_outputs()]

    def pick(names: List[str], keys: Tuple[str, ...]) -> str:
        for key in keys:
            for name in names:
                if name.lower() == key:
                    return name
        for key in keys:
            for name in names:
                if key in name.lower():
                    return name
        raise KeyError(f"None of {keys} found in {names}")

    in_map = {
        "speech": pick(ins, ("speech", "feats", "input")),
        "lengths": pick(ins, ("speech_lengths", "feats_len", "lengths")),
        "language": pick(ins, ("language", "lang")),
        "textnorm": pick(ins, ("textnorm", "text_norm", "norm")),
    }
    out_map = {
        "logits": pick(outs, ("ctc_logits", "logits")),
        "lens": pick(outs, ("encoder_out_lens", "output_lengths")),
    }
    return in_map, out_map


def run_ort(args: argparse.Namespace, records: List[SampleRecord]) -> Tuple[Dict, Dict[str, str]]:
    setup_cuda_dll_path()
    import librosa
    import onnxruntime as ort
    import sentencepiece as spm
    from utils.frontend import WavFrontend
    from utils.infer_utils import read_yaml

    onnx_dir, onnx_source = select_onnx_dir(args)
    onnx_path = resolve_onnx_file(onnx_dir)
    config = read_yaml(onnx_dir / "config.yaml")
    config["frontend_conf"]["cmvn_file"] = str(onnx_dir / "am.mvn")
    frontend = WavFrontend(**config["frontend_conf"])
    sp = spm.SentencePieceProcessor()
    sp.load(str(resolve_bpe(onnx_dir, args.model_id)))

    baseline_used_mb = gpu_used_mb()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.intra_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
    )
    providers = session.get_providers()
    if args.device.startswith("cuda") and providers[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDAExecutionProvider is not active: providers={providers}")
    in_map, out_map = map_ort_io(session)

    sample_rate = frontend.opts.frame_opts.samp_freq
    lang_arr = np.asarray([LID_MAP[args.language]], dtype=np.int32)
    norm_arr = np.asarray([TEXTNORM_MAP["withitn" if args.use_itn else "woitn"]], dtype=np.int32)
    peak_used_mb = baseline_used_mb

    def run_once(rec: SampleRecord) -> Tuple[float, float, str]:
        nonlocal peak_used_mb
        t_e2e = now_s(args.device)
        wav, _ = librosa.load(str(rec.audio_path), sr=sample_rate)
        speech, _ = frontend.fbank(wav)
        feats, feat_len = frontend.lfr_cmvn(speech)
        feats = feats[None, :, :].astype(np.float32, copy=False)
        feats_len = np.asarray([feat_len], dtype=np.int32)

        t_inf = now_s(args.device)
        logits, enc_lens = session.run(
            [out_map["logits"], out_map["lens"]],
            {
                in_map["speech"]: feats,
                in_map["lengths"]: feats_len,
                in_map["language"]: lang_arr,
                in_map["textnorm"]: norm_arr,
            },
        )
        token_ids = ctc_greedy_decode_numpy(logits[0], int(np.asarray(enc_lens).reshape(-1)[0]), blank_id=0)
        raw_text = sp.decode(token_ids)
        t_end = now_s(args.device)

        used = gpu_used_mb()
        if used is not None:
            peak_used_mb = max(peak_used_mb, used)
        return (t_end - t_e2e) * 1000.0, (t_end - t_inf) * 1000.0, TAG_RE.sub("", raw_text).strip()

    for i in range(args.warmup):
        run_once(records[i % len(records)])

    all_e2e_ms: List[float] = []
    all_infer_ms: List[float] = []
    transcripts: Dict[str, str] = {}
    for _ in range(args.repeats):
        for rec in records:
            e2e_ms, infer_ms, text = run_once(rec)
            all_e2e_ms.append(e2e_ms)
            all_infer_ms.append(infer_ms)
            transcripts[rec.id] = text

    peak_vram_mb = None
    if peak_used_mb is not None and baseline_used_mb is not None:
        peak_vram_mb = round(max(peak_used_mb - baseline_used_mb, 0.0), 2)

    payload = assemble_payload(
        args,
        records,
        all_e2e_ms,
        all_infer_ms,
        dtype="int8" if onnx_path.name == "model_quant.onnx" else "fp32",
        peak_vram_mb=peak_vram_mb,
        extra={
            "backend": "onnxruntime",
            "providers": providers,
            "onnx_file": onnx_path.name,
            "onnx_source": onnx_source,
            "graph_opt": "all",
            "numpy_ctc": True,
            "vram_method": "cudaMemGetInfo delta (torch.cuda.mem_get_info)",
            "vram_baseline_mb": round(baseline_used_mb, 2) if baseline_used_mb is not None else None,
            "onnxruntime_version": ort.__version__,
        },
    )
    return payload, transcripts


def main() -> None:
    args = parse_args()
    records = load_manifest(args.manifest)
    payload, transcripts = run_pt(args, records) if args.backend == "pt" else run_ort(args, records)
    save_bench_result(args.output, payload)
    if args.hyp_dir is not None:
        save_transcripts(args.hyp_dir, transcripts)
    print(
        f"[{args.config_name}] rtf={payload['rtf']} infer_s={payload['infer_time_s']} "
        f"e2e_s={payload['e2e_time_s']} peak_vram_mb={payload['peak_vram_mb']}"
    )


if __name__ == "__main__":
    main()
