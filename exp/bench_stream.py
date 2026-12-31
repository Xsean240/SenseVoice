#!/usr/bin/env python3
"""Streaming chunked inference benchmark: fixed-window / VAD chunking, serial vs bounded-queue pipeline.

Each audio stream is cut into chunks; the Fbank frontend runs on CPU and the
ORT CUDA backend on GPU. Two execution modes are compared:
  - serial:   for each chunk, extract features then run backend inference;
  - pipeline: a producer thread extracts chunk features and pushes them into a
              bounded queue while the consumer thread runs backend inference,
              overlapping frontend and backend.
Records per-chunk latency, per-stream latency and time-to-first-output
(extra.ttft_ms). Supports the 200-utterance AISHELL-1 short manifest and a
long-audio manifest built deterministically by concatenating short utterances.
"""

import argparse
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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

SAMPLE_RATE = 16000


def frame_energy_db(wav: np.ndarray, sample_rate: int, frame_ms: float = 25.0, hop_ms: float = 10.0) -> np.ndarray:
    """Frame-wise RMS energy in dB (deterministic, no dither)."""
    frame = max(int(round(sample_rate * frame_ms / 1000.0)), 1)
    hop = max(int(round(sample_rate * hop_ms / 1000.0)), 1)
    if wav.size == 0:
        return np.zeros((0,), dtype=np.float32)
    if wav.size < frame:
        return np.array([10.0 * np.log10(float(np.mean(wav.astype(np.float64) ** 2)) + 1e-12)], dtype=np.float32)
    n = 1 + (wav.size - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = wav[idx].astype(np.float64)
    energy = np.mean(frames ** 2, axis=1)
    return (10.0 * np.log10(energy + 1e-12)).astype(np.float32)


def fixed_window_chunks(
    wav: np.ndarray,
    sample_rate: int,
    window_s: float,
    hop_s: Optional[float] = None,
    min_tail_s: float = 0.0,
) -> List[Tuple[int, int]]:
    """Return [start, end) sample ranges covering `wav` in fixed windows."""
    if wav.size == 0:
        return []
    win = max(int(round(window_s * sample_rate)), 1)
    hop = win if hop_s is None else max(int(round(hop_s * sample_rate)), 1)
    ranges: List[Tuple[int, int]] = []
    if hop >= win:
        for start in range(0, wav.size, hop):
            end = min(start + win, wav.size)
            if ranges and min_tail_s > 0 and (end - start) < min_tail_s * sample_rate:
                ranges[-1] = (ranges[-1][0], end)
            else:
                ranges.append((start, end))
        return ranges
    start = 0
    while start < wav.size:
        end = min(start + win, wav.size)
        ranges.append((start, end))
        if end >= wav.size:
            break
        start += hop
    return ranges


def vad_chunks(
    wav: np.ndarray,
    sample_rate: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    threshold_db: float = -35.0,
    min_silence_s: float = 0.2,
    max_chunk_s: float = 5.0,
    min_chunk_s: float = 0.5,
) -> List[Tuple[int, int]]:
    """Energy-VAD chunking: cut inside silence runs, bound chunk length.

    Chunks are contiguous and cover the whole waveform; adjacent chunks may be
    merged when shorter than min_chunk_s and the merged length stays <= max_chunk_s.
    """
    if wav.size == 0:
        return []
    hop = max(int(round(sample_rate * hop_ms / 1000.0)), 1)
    max_len = max(int(round(max_chunk_s * sample_rate)), 1)
    min_len = max(int(round(min_chunk_s * sample_rate)), 1)
    min_sil_frames = max(int(round(min_silence_s * 1000.0 / hop_ms)), 1)

    db = frame_energy_db(wav, sample_rate, frame_ms, hop_ms)
    cuts: List[int] = []
    silent_run = 0
    for i, value in enumerate(db):
        if value <= threshold_db:
            silent_run += 1
        else:
            if silent_run >= min_sil_frames:
                mid_frame = i - silent_run // 2
                cut = min(mid_frame * hop, wav.size)
                if cut > 0 and (not cuts or cut > cuts[-1]):
                    cuts.append(cut)
            silent_run = 0

    bounds = [0] + cuts + [wav.size]
    raw = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    if not raw:
        return [(0, wav.size)]

    chunks: List[Tuple[int, int]] = []
    cur = [raw[0][0], raw[0][1]]
    for a, b in raw[1:]:
        if (cur[1] - cur[0]) < min_len and (b - cur[0]) <= max_len:
            cur[1] = b
        else:
            chunks.append((cur[0], cur[1]))
            cur = [a, b]
    chunks.append((cur[0], cur[1]))

    split: List[Tuple[int, int]] = []
    for a, b in chunks:
        while b - a > max_len:
            split.append((a, a + max_len))
            a += max_len
        if b > a:
            split.append((a, b))

    if len(split) >= 2 and (split[-1][1] - split[-1][0]) < min_len and (split[-1][1] - split[-2][0]) <= max_len:
        split[-2] = (split[-2][0], split[-1][1])
        split.pop()
    return split


def make_chunk_fn(args: argparse.Namespace) -> Callable[[np.ndarray, int], List[Tuple[int, int]]]:
    if args.chunking == "fixed":
        return lambda wav, sr: fixed_window_chunks(
            wav, sr, args.window_s, args.hop_s, args.min_tail_s
        )
    return lambda wav, sr: vad_chunks(
        wav,
        sr,
        frame_ms=args.vad_frame_ms,
        hop_ms=args.vad_hop_ms,
        threshold_db=args.vad_threshold_db,
        min_silence_s=args.min_silence_s,
        max_chunk_s=args.max_chunk_s,
        min_chunk_s=args.min_chunk_s,
    )


def build_long_audio(
    manifest_path: Path,
    out_dir: Path,
    n_streams: int = 10,
    target_s: float = 60.0,
    gap_s: float = 0.3,
) -> Path:
    """Concatenate consecutive manifest utterances into deterministic long streams."""
    import soundfile as sf

    records = load_manifest(manifest_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_out = out_dir / "manifest.jsonl"
    rows: List[Dict] = []
    cursor = 0
    for k in range(n_streams):
        if cursor >= len(records):
            break
        parts: List[np.ndarray] = []
        refs: List[str] = []
        dur = 0.0
        sr = SAMPLE_RATE
        gap_added = False
        while cursor < len(records) and dur < target_s:
            rec = records[cursor]
            data, file_sr = sf.read(str(rec.audio_path), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            if file_sr != SAMPLE_RATE:
                raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {file_sr} for {rec.audio_path}")
            if parts and gap_s > 0:
                gap = np.zeros(int(round(gap_s * SAMPLE_RATE)), dtype=np.float32)
                parts.append(gap)
                dur += gap.size / SAMPLE_RATE
                gap_added = True
            parts.append(data.astype(np.float32))
            refs.append(rec.ref_text)
            dur += data.shape[0] / file_sr
            cursor += 1
        wav = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        sid = f"LONG{k:02d}"
        wav_path = out_dir / f"{sid}.wav"
        sf.write(str(wav_path), wav, sr, subtype="PCM_16")
        rows.append({
            "id": sid,
            "audio_path": wav_path.name,
            "duration_s": round(wav.size / sr, 4),
            "ref_text": "".join(refs),
        })
    with manifest_out.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(__import__("json").dumps(row, ensure_ascii=False) + "\n")
    return manifest_out


def load_wav(path: Path) -> np.ndarray:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {sr} for {path}")
    return data.astype(np.float32)


def extract_chunk_feats(frontend, wav_chunk: np.ndarray) -> Tuple[np.ndarray, int]:
    speech, _ = frontend.fbank(wav_chunk)
    feats, feat_len = frontend.lfr_cmvn(speech)
    return np.asarray(feats, dtype=np.float32), int(feat_len)


def make_infer_fn(session, in_map, out_map, sp, language_id: int, textnorm_id: int):
    language_arr = np.asarray([language_id], dtype=np.int32)
    textnorm_arr = np.asarray([textnorm_id], dtype=np.int32)

    def infer(feats: np.ndarray, feat_len: int) -> str:
        logits, enc_lens = session.run(
            [out_map["logits"], out_map["lens"]],
            {
                in_map["speech"]: feats[None, :, :],
                in_map["lengths"]: np.asarray([feat_len], dtype=np.int32),
                in_map["language"]: language_arr,
                in_map["textnorm"]: textnorm_arr,
            },
        )
        n = int(np.asarray(enc_lens).reshape(-1)[0])
        token_ids = ctc_greedy_decode_numpy(logits[0], n, blank_id=0)
        return TAG_RE.sub("", sp.decode(token_ids)).strip()

    return infer


def stream_serial(
    chunks: List[Tuple[int, int]],
    wav: np.ndarray,
    frontend,
    infer_fn,
    device: str,
) -> Tuple[List[str], Dict[str, List[float]]]:
    t_stream = now_s(device)
    texts: List[str] = []
    chunk_lat: List[float] = []
    front_lat: List[float] = []
    infer_lat: List[float] = []
    ttft: Optional[float] = None
    for a, b in chunks:
        t0 = now_s(device)
        feats, feat_len = extract_chunk_feats(frontend, wav[a:b])
        t_fd = time.perf_counter()
        text = infer_fn(feats, feat_len)
        t_end = now_s(device)
        chunk_lat.append((t_end - t0) * 1000.0)
        front_lat.append((t_fd - t0) * 1000.0)
        infer_lat.append((t_end - t_fd) * 1000.0)
        texts.append(text)
        if ttft is None:
            ttft = (t_end - t_stream) * 1000.0
    stream_ms = (now_s(device) - t_stream) * 1000.0
    return texts, {
        "chunk_latency_ms": chunk_lat,
        "frontend_ms": front_lat,
        "infer_ms": infer_lat,
        "ttft_ms": [ttft if ttft is not None else 0.0],
        "stream_ms": [stream_ms],
    }


def stream_pipeline(
    chunks: List[Tuple[int, int]],
    wav: np.ndarray,
    frontend,
    infer_fn,
    device: str,
    queue_size: int,
) -> Tuple[List[str], Dict[str, List[float]]]:
    q: "queue.Queue" = queue.Queue(maxsize=max(queue_size, 1))
    sentinel = object()
    errors: List[BaseException] = []

    def producer() -> None:
        try:
            for a, b in chunks:
                t0 = time.perf_counter()
                feats, feat_len = extract_chunk_feats(frontend, wav[a:b])
                t_fd = time.perf_counter()
                q.put((feats, feat_len, t0, t_fd))
        except BaseException as exc:  # pragma: no cover - surfaced in main thread
            errors.append(exc)
        finally:
            q.put(sentinel)

    t_stream = now_s(device)
    worker = threading.Thread(target=producer, name="fbank-producer")
    worker.start()
    texts: List[str] = []
    chunk_lat: List[float] = []
    front_lat: List[float] = []
    infer_lat: List[float] = []
    ttft: Optional[float] = None
    while True:
        item = q.get()
        if item is sentinel:
            break
        feats, feat_len, t0, t_fd = item
        t_inf0 = now_s(device)
        text = infer_fn(feats, feat_len)
        t_end = now_s(device)
        chunk_lat.append((t_end - t0) * 1000.0)
        front_lat.append((t_fd - t0) * 1000.0)
        infer_lat.append((t_end - t_inf0) * 1000.0)
        texts.append(text)
        if ttft is None:
            ttft = (t_end - t_stream) * 1000.0
    worker.join()
    if errors:
        raise errors[0]
    stream_ms = (now_s(device) - t_stream) * 1000.0
    return texts, {
        "chunk_latency_ms": chunk_lat,
        "frontend_ms": front_lat,
        "infer_ms": infer_lat,
        "ttft_ms": [ttft if ttft is not None else 0.0],
        "stream_ms": [stream_ms],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", choices=("short", "long"), default="short",
                        help="short: stream the manifest utts; long: stream concatenated long audio")
    parser.add_argument("--long-manifest", type=Path, default=None,
                        help="Long-audio manifest path (default: <manifest dir>/long/manifest.jsonl)")
    parser.add_argument("--long-streams", type=int, default=10)
    parser.add_argument("--long-target-s", type=float, default=60.0)
    parser.add_argument("--long-gap-s", type=float, default=0.3)
    parser.add_argument("--rebuild-long", action="store_true")
    parser.add_argument("--chunking", choices=("fixed", "vad"), required=True)
    parser.add_argument("--mode", choices=("serial", "pipeline"), required=True)
    parser.add_argument("--window-s", type=float, default=2.0, help="fixed-window chunk length")
    parser.add_argument("--hop-s", type=float, default=None, help="fixed-window hop (default: window-s)")
    parser.add_argument("--min-tail-s", type=float, default=0.0,
                        help="merge fixed-window tail shorter than this into the previous chunk")
    parser.add_argument("--vad-frame-ms", type=float, default=25.0)
    parser.add_argument("--vad-hop-ms", type=float, default=10.0)
    parser.add_argument("--vad-threshold-db", type=float, default=-35.0)
    parser.add_argument("--min-silence-s", type=float, default=0.2)
    parser.add_argument("--max-chunk-s", type=float, default=5.0)
    parser.add_argument("--min-chunk-s", type=float, default=0.5)
    parser.add_argument("--queue-size", type=int, default=4)
    parser.add_argument("--model-id", default="iic/SenseVoiceSmall")
    parser.add_argument("--onnx-model-id", default="iic/SenseVoiceSmall-onnx")
    parser.add_argument("--onnx-dir", type=Path, default=None)
    parser.add_argument("--fp32-onnx-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--language", choices=tuple(LID_MAP.keys()), default="zh")
    parser.add_argument("--use-itn", action="store_true", default=True)
    parser.add_argument("--intra-threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5, help="number of warmup streams")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--machine", default="win-b")
    parser.add_argument("--config-name", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hyp-dir", type=Path)
    args = parser.parse_args()
    if args.config_name is None:
        args.config_name = f"stream-{args.source}-{args.mode}-{args.chunking}"
    return args


def main() -> None:
    args = parse_args()
    setup_cuda_dll_path()
    import onnxruntime as ort
    import sentencepiece as spm
    from utils.frontend import WavFrontend
    from utils.infer_utils import read_yaml

    source_manifest = args.manifest
    if args.source == "long":
        long_manifest = args.long_manifest or (args.manifest.parent / "long" / "manifest.jsonl")
        if args.rebuild_long or not long_manifest.is_file():
            long_manifest = build_long_audio(
                args.manifest,
                long_manifest.parent,
                n_streams=args.long_streams,
                target_s=args.long_target_s,
                gap_s=args.long_gap_s,
            )
        source_manifest = long_manifest

    records = load_manifest(source_manifest)
    wavs = [load_wav(r.audio_path) for r in records]
    chunk_fn = make_chunk_fn(args)
    stream_chunks = [chunk_fn(wav, SAMPLE_RATE) for wav in wavs]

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
    infer_fn = make_infer_fn(
        session,
        in_map,
        out_map,
        sp,
        LID_MAP[args.language],
        TEXTNORM_MAP["withitn" if args.use_itn else "woitn"],
    )
    peak_used_mb = baseline_used_mb

    def run_stream(idx: int) -> Tuple[str, Dict[str, List[float]]]:
        nonlocal peak_used_mb
        if args.mode == "pipeline":
            texts, stats = stream_pipeline(
                stream_chunks[idx], wavs[idx], frontend, infer_fn, args.device, args.queue_size
            )
        else:
            texts, stats = stream_serial(stream_chunks[idx], wavs[idx], frontend, infer_fn, args.device)
        used = gpu_used_mb()
        if used is not None:
            peak_used_mb = max(peak_used_mb, used)
        return "".join(texts), stats

    for i in range(args.warmup):
        run_stream(i % len(records))

    transcripts: Dict[str, str] = {}
    agg: Dict[str, List[float]] = {
        "chunk_latency_ms": [],
        "frontend_ms": [],
        "infer_ms": [],
        "ttft_ms": [],
        "stream_ms": [],
    }
    for _ in range(args.repeats):
        for idx, rec in enumerate(records):
            text, stats = run_stream(idx)
            transcripts[rec.id] = text
            for key in agg:
                agg[key].extend(stats[key])

    n_streams = len(records)
    total_audio_s = sum(wav.size / SAMPLE_RATE for wav in wavs)
    total_chunks = sum(len(c) for c in stream_chunks)
    e2e_time_s = sum(agg["stream_ms"]) / 1000.0 / args.repeats
    infer_time_s = sum(agg["infer_ms"]) / 1000.0 / args.repeats
    front_time_s = sum(agg["frontend_ms"]) / 1000.0 / args.repeats
    peak_vram_mb = None
    if peak_used_mb is not None and baseline_used_mb is not None:
        peak_vram_mb = round(max(peak_used_mb - baseline_used_mb, 0.0), 2)

    payload = {
        "machine": args.machine,
        "config": args.config_name,
        "device": args.device,
        "dtype": "fp32",
        "threads": None,
        "batch_size": 1,
        "warmup_runs": args.warmup,
        "repeat_runs": args.repeats,
        "n_utterances": n_streams,
        "total_audio_s": round(total_audio_s, 3),
        "e2e_time_s": round(e2e_time_s, 4),
        "infer_time_s": round(infer_time_s, 4),
        "rtf": round(infer_time_s / total_audio_s, 5) if total_audio_s > 0 else None,
        "latency_ms": summarize_latencies(agg["chunk_latency_ms"]),
        "e2e_latency_ms": summarize_latencies(agg["stream_ms"]),
        "throughput_audio_s_per_s": round(total_audio_s / e2e_time_s, 3) if e2e_time_s > 0 else None,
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
            "source": args.source,
            "long_audio": args.source == "long",
            "chunking": args.chunking,
            "mode": args.mode,
            "pipeline": args.mode == "pipeline",
            "window_s": args.window_s if args.chunking == "fixed" else None,
            "hop_s": (args.hop_s if args.hop_s is not None else args.window_s) if args.chunking == "fixed" else None,
            "vad_threshold_db": args.vad_threshold_db if args.chunking == "vad" else None,
            "min_silence_s": args.min_silence_s if args.chunking == "vad" else None,
            "max_chunk_s": args.max_chunk_s if args.chunking == "vad" else None,
            "min_chunk_s": args.min_chunk_s if args.chunking == "vad" else None,
            "queue_size": args.queue_size if args.mode == "pipeline" else None,
            "audio_preloaded": True,
            "num_chunks": total_chunks,
            "chunks_per_stream": round(total_chunks / n_streams, 3) if n_streams else None,
            "chunk_duration_s_mean": round(
                sum((b - a) / SAMPLE_RATE for c in stream_chunks for a, b in c) / total_chunks, 4
            ) if total_chunks else None,
            "ttft_ms": summarize_latencies(agg["ttft_ms"]),
            "chunk_frontend_ms": summarize_latencies(agg["frontend_ms"]),
            "chunk_infer_ms": summarize_latencies(agg["infer_ms"]),
            "frontend_time_s": round(front_time_s, 4),
            "frontend_share": round(front_time_s / e2e_time_s, 4) if e2e_time_s > 0 else None,
            "latency_scope": "latency_ms=per_chunk(frontend+queue+backend); e2e_latency_ms=per_stream",
            "throughput_time_s": "e2e_wall",
            "utt_per_s": round(n_streams / e2e_time_s, 3) if e2e_time_s > 0 else None,
            "valid_frame_ratio": None,
            "vram_method": "cudaMemGetInfo delta (torch.cuda.mem_get_info)",
        },
    }
    save_bench_result(args.output, payload)
    if args.hyp_dir is not None:
        save_transcripts(args.hyp_dir, transcripts)
    print(
        f"[{args.config_name}] rtf={payload['rtf']} e2e_s={payload['e2e_time_s']} "
        f"chunks={total_chunks} ttft_mean={payload['extra']['ttft_ms']['mean']}ms "
        f"chunk_p50={payload['latency_ms']['p50']}ms"
    )


if __name__ == "__main__":
    main()
