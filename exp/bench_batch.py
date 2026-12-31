#!/usr/bin/env python3
"""Batched GPU inference benchmark: random-order vs length-bucketed batches.

Runs ONNX Runtime CUDA EP on the official iic/SenseVoiceSmall-onnx release,
grouping the shared 200-utterance manifest into batches of 1/4/8/16 either in
random order or sorted by duration (length bucketing). Records throughput
(audio-sec/s, utt/s) and extra.valid_frame_ratio (valid / padded frames).
"""

import argparse
import random
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp.bench_gpu import (
    LID_MAP,
    TAG_RE,
    TEXTNORM_MAP,
    ctc_greedy_decode_numpy,
    gpu_used_mb,
    map_ort_io,
    resolve_bpe,
    resolve_onnx_file,
    select_onnx_dir,
    setup_cuda_dll_path,
)
from exp.common import (
    SampleRecord,
    get_peak_rss_mb,
    load_manifest,
    now_s,
    save_bench_result,
    save_transcripts,
    summarize_latencies,
)


def make_batches(
    records: List[SampleRecord], order: str, batch_size: int, seed: int = 42
) -> List[List[int]]:
    """Return batches of manifest indices in `order` ("random" or "bucket")."""
    n = len(records)
    if order == "random":
        perm = list(range(n))
        random.Random(seed).shuffle(perm)
    elif order == "bucket":
        perm = sorted(range(n), key=lambda i: (records[i].duration_s, records[i].id))
    else:
        raise ValueError(f"Unknown batch order: {order}")
    return [perm[i:i + batch_size] for i in range(0, n, batch_size)]


def restore_order(batches: List[List[int]], outputs: List[List], n: int) -> List:
    """Map per-batch outputs back to manifest order (original index -> output)."""
    restored: List = [None] * n
    for batch, outs in zip(batches, outputs):
        if len(batch) != len(outs):
            raise ValueError(f"Batch of {len(batch)} produced {len(outs)} outputs")
        for idx, out in zip(batch, outs):
            restored[idx] = out
    if any(v is None for v in restored):
        raise ValueError("Missing outputs after order restoration")
    return restored


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", choices=("random", "bucket"), required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-id", default="iic/SenseVoiceSmall")
    parser.add_argument("--onnx-model-id", default="iic/SenseVoiceSmall-onnx")
    parser.add_argument("--onnx-dir", type=Path, default=None)
    parser.add_argument("--fp32-onnx-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--language", choices=tuple(LID_MAP.keys()), default="zh")
    parser.add_argument("--use-itn", action="store_true", default=True)
    parser.add_argument("--intra-threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--machine", default="win-b")
    parser.add_argument("--config-name", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hyp-dir", type=Path)
    args = parser.parse_args()
    if args.config_name is None:
        args.config_name = f"batch-{args.order}_bs{args.batch_size}"
    return args


def main() -> None:
    args = parse_args()
    setup_cuda_dll_path()
    import librosa
    import onnxruntime as ort
    import sentencepiece as spm
    from utils.frontend import WavFrontend
    from utils.infer_utils import read_yaml

    records = load_manifest(args.manifest)
    batches = make_batches(records, args.order, args.batch_size, args.seed)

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
    lang_id = LID_MAP[args.language]
    norm_id = TEXTNORM_MAP["withitn" if args.use_itn else "woitn"]
    peak_used_mb = baseline_used_mb

    def run_batch(idxs: List[int]):
        nonlocal peak_used_mb
        t_e2e = now_s(args.device)
        feats_list = []
        lens = []
        for i in idxs:
            wav, _ = librosa.load(str(records[i].audio_path), sr=sample_rate)
            speech, _ = frontend.fbank(wav)
            feats, feat_len = frontend.lfr_cmvn(speech)
            feats_list.append(np.asarray(feats, dtype=np.float32))
            lens.append(int(feat_len))

        bsz = len(feats_list)
        tmax = max(f.shape[0] for f in feats_list)
        dim = feats_list[0].shape[1]
        padded = np.zeros((bsz, tmax, dim), dtype=np.float32)
        for j, f in enumerate(feats_list):
            padded[j, : f.shape[0], :] = f
        lengths_arr = np.asarray(lens, dtype=np.int32)
        language_arr = np.full((bsz,), lang_id, dtype=np.int32)
        textnorm_arr = np.full((bsz,), norm_id, dtype=np.int32)

        t_inf = now_s(args.device)
        logits, enc_lens = session.run(
            [out_map["logits"], out_map["lens"]],
            {
                in_map["speech"]: padded,
                in_map["lengths"]: lengths_arr,
                in_map["language"]: language_arr,
                in_map["textnorm"]: textnorm_arr,
            },
        )
        enc_lens = np.asarray(enc_lens).reshape(-1)
        texts = []
        for j in range(bsz):
            token_ids = ctc_greedy_decode_numpy(logits[j], int(enc_lens[j]), blank_id=0)
            texts.append(TAG_RE.sub("", sp.decode(token_ids)).strip())
        t_end = now_s(args.device)

        used = gpu_used_mb()
        if used is not None:
            peak_used_mb = max(peak_used_mb, used)
        stats = {"valid_frames": sum(lens), "padded_frames": bsz * tmax}
        return (t_end - t_e2e) * 1000.0, (t_end - t_inf) * 1000.0, texts, stats

    for i in range(args.warmup):
        run_batch(batches[i % len(batches)])

    all_e2e_ms: List[float] = []
    all_infer_ms: List[float] = []
    valid_frames = padded_frames = 0
    restored_texts: List[str] = []
    for rep in range(args.repeats):
        batch_outputs = []
        for batch in batches:
            e2e_ms, infer_ms, texts, stats = run_batch(batch)
            all_e2e_ms.append(e2e_ms)
            all_infer_ms.append(infer_ms)
            batch_outputs.append(texts)
            if rep == 0:
                valid_frames += stats["valid_frames"]
                padded_frames += stats["padded_frames"]
        restored_texts = restore_order(batches, batch_outputs, len(records))

    transcripts: Dict[str, str] = {rec.id: text for rec, text in zip(records, restored_texts)}

    total_audio_s = sum(r.duration_s for r in records)
    e2e_time_s = sum(all_e2e_ms) / 1000.0 / args.repeats
    infer_time_s = sum(all_infer_ms) / 1000.0 / args.repeats
    valid_ratio = valid_frames / padded_frames if padded_frames else 0.0
    peak_vram_mb = None
    if peak_used_mb is not None and baseline_used_mb is not None:
        peak_vram_mb = round(max(peak_used_mb - baseline_used_mb, 0.0), 2)

    payload = {
        "machine": args.machine,
        "config": args.config_name,
        "device": args.device,
        "dtype": "fp32",
        "threads": None,
        "batch_size": args.batch_size,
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
        "peak_vram_mb": peak_vram_mb,
        "cer": None,
        "extra": {
            "backend": "onnxruntime",
            "providers": providers,
            "onnx_file": onnx_path.name,
            "onnx_source": onnx_source,
            "graph_opt": "all",
            "numpy_ctc": True,
            "order": args.order,
            "seed": args.seed if args.order == "random" else None,
            "batch_count": len(batches),
            "latency_scope": "per_batch",
            "valid_frame_ratio": round(valid_ratio, 5),
            "padding_frame_ratio": round(1.0 - valid_ratio, 5),
            "valid_frames": valid_frames,
            "padded_frames": padded_frames,
            "utt_per_s": round(len(records) / infer_time_s, 3) if infer_time_s > 0 else None,
            "per_utt_latency_ms_mean": round(infer_time_s * 1000.0 / len(records), 3),
            "vram_method": "cudaMemGetInfo delta (torch.cuda.mem_get_info)",
        },
    }
    save_bench_result(args.output, payload)
    if args.hyp_dir is not None:
        save_transcripts(args.hyp_dir, transcripts)
    print(
        f"[{args.config_name}] rtf={payload['rtf']} infer_s={payload['infer_time_s']} "
        f"utt/s={payload['extra']['utt_per_s']} valid={valid_ratio:.3f}"
    )


if __name__ == "__main__":
    main()
