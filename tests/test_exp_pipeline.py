"""Regression unit tests for Member B's evaluation pipeline pieces.

Covers: batch bucketing order restoration (bench_batch), streaming chunk
boundaries (bench_stream), micro-CER computation (eval_cer) and the frozen
evaluation JSON contract (common).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp.bench_batch import make_batches, restore_order
from exp.bench_stream import fixed_window_chunks, vad_chunks
from exp.common import SampleRecord, save_bench_result, save_transcripts, summarize_latencies
from exp.eval_cer import compute_micro_cer

REQUIRED_TOP = [
    "machine",
    "config",
    "device",
    "dtype",
    "threads",
    "batch_size",
    "warmup_runs",
    "repeat_runs",
    "n_utterances",
    "total_audio_s",
    "e2e_time_s",
    "infer_time_s",
    "rtf",
    "latency_ms",
    "e2e_latency_ms",
    "throughput_audio_s_per_s",
    "peak_rss_mb",
    "peak_vram_mb",
    "cer",
    "extra",
]
REQUIRED_LATENCY_KEYS = ("mean", "p50", "p95")


def _records():
    durations = [5.0, 1.0, 3.0, 2.0, 4.0, 1.5, 6.0, 0.8]
    return [
        SampleRecord(id=f"u{i:02d}", audio_path=Path(f"{i}.wav"), duration_s=d, ref_text="")
        for i, d in enumerate(durations)
    ]


def _tone(seconds: float, sr: int = 16000, amp: float = 0.3, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(round(sr * seconds)), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Batch ordering / bucketing
# --------------------------------------------------------------------------- #

def test_random_batches_are_deterministic_permutation():
    recs = _records()
    first = make_batches(recs, "random", 4, seed=42)
    second = make_batches(recs, "random", 4, seed=42)
    assert first == second
    flat = [i for batch in first for i in batch]
    assert sorted(flat) == list(range(len(recs)))
    assert all(len(b) <= 4 for b in first)


def test_random_batches_respect_seed():
    recs = _records()
    a = make_batches(recs, "random", 4, seed=1)
    b = make_batches(recs, "random", 4, seed=2)
    assert a != b


def test_bucket_batches_sorted_by_duration_then_id():
    recs = _records()
    batches = make_batches(recs, "bucket", 4)
    flat = [i for batch in batches for i in batch]
    assert sorted(flat) == list(range(len(recs)))
    keys = [(recs[i].duration_s, recs[i].id) for i in flat]
    assert keys == sorted(keys)
    assert flat[:4] == [7, 1, 5, 3]


def test_restore_order_roundtrip():
    recs = _records()
    for order in ("random", "bucket"):
        for bs in (1, 3, 4, 16):
            batches = make_batches(recs, order, bs)
            outputs = [[f"out-{i}" for i in batch] for batch in batches]
            restored = restore_order(batches, outputs, len(recs))
            assert restored == [f"out-{i}" for i in range(len(recs))]


def test_restore_order_rejects_length_mismatch():
    with pytest.raises(ValueError):
        restore_order([[0, 1]], [["only-one"]], 2)


def test_restore_order_rejects_missing_outputs():
    batches = make_batches(_records(), "bucket", 4)
    outputs = [["x"] * len(b) for b in batches]
    outputs = outputs[:-1] + [outputs[-1][:-1]]
    with pytest.raises(ValueError):
        restore_order(batches, outputs, len(_records()))


# --------------------------------------------------------------------------- #
# Streaming chunk boundaries
# --------------------------------------------------------------------------- #

SR = 16000


def test_fixed_window_exact_multiple():
    wav = np.ones(SR * 4, dtype=np.float32)
    assert fixed_window_chunks(wav, SR, 2.0) == [(0, 2 * SR), (2 * SR, 4 * SR)]


def test_fixed_window_tail_and_min_tail_merge():
    wav = np.ones(SR * 5, dtype=np.float32)
    assert fixed_window_chunks(wav, SR, 2.0) == [(0, 2 * SR), (2 * SR, 4 * SR), (4 * SR, 5 * SR)]
    assert fixed_window_chunks(wav, SR, 2.0, min_tail_s=1.5) == [(0, 2 * SR), (2 * SR, 5 * SR)]


def test_fixed_window_short_and_empty_audio():
    assert fixed_window_chunks(np.zeros(0, dtype=np.float32), SR, 2.0) == []
    wav = np.zeros(SR // 2, dtype=np.float32)
    assert fixed_window_chunks(wav, SR, 2.0) == [(0, wav.size)]


def test_fixed_window_contiguous_non_overlapping_by_default():
    wav = np.zeros(SR * 7 + 123, dtype=np.float32)
    chunks = fixed_window_chunks(wav, SR, 2.0)
    assert chunks[0][0] == 0 and chunks[-1][1] == wav.size
    for (a1, b1), (a2, b2) in zip(chunks, chunks[1:]):
        assert b1 == a2
        assert b2 > a2


def test_fixed_window_overlap_hops():
    wav = np.zeros(SR * 3, dtype=np.float32)
    chunks = fixed_window_chunks(wav, SR, 2.0, hop_s=1.0)
    assert chunks[0] == (0, 2 * SR)
    assert chunks[-1][1] == wav.size
    for (a1, b1), (a2, b2) in zip(chunks, chunks[1:]):
        assert a2 == a1 + SR
        assert a2 < b1


def test_vad_chunks_splits_at_silence_midpoint():
    wav = np.concatenate([_tone(1.0), np.zeros(SR // 2, dtype=np.float32), _tone(1.0)])
    chunks = vad_chunks(wav, SR, threshold_db=-35.0, min_silence_s=0.2, max_chunk_s=5.0, min_chunk_s=0.5)
    assert len(chunks) == 2
    assert chunks[0][0] == 0 and chunks[1][1] == wav.size
    cut = chunks[0][1]
    assert chunks[1][0] == cut
    assert SR < cut < SR + SR // 2
    assert abs(cut - int(1.25 * SR)) <= SR // 10
    assert all((b - a) > 0 for a, b in chunks)


def test_vad_chunks_no_silence_long_audio_split_by_max_chunk():
    wav = _tone(12.0)
    chunks = vad_chunks(wav, SR, max_chunk_s=5.0, min_chunk_s=0.5)
    assert chunks == [(0, 5 * SR), (5 * SR, 10 * SR), (10 * SR, 12 * SR)]
    assert all(b - a <= 5 * SR for a, b in chunks)


def test_vad_chunks_short_tail_kept_contiguous():
    wav = _tone(5.2)
    chunks = vad_chunks(wav, SR, max_chunk_s=5.0, min_chunk_s=0.5)
    assert chunks == [(0, 5 * SR), (5 * SR, wav.size)]
    for (a1, b1), (a2, b2) in zip(chunks, chunks[1:]):
        assert b1 == a2


def test_vad_chunks_merges_short_tail_with_previous():
    wav = np.concatenate([_tone(4.0), np.zeros(int(0.3 * SR), dtype=np.float32), _tone(0.2)])
    chunks = vad_chunks(wav, SR, threshold_db=-35.0, min_silence_s=0.2, max_chunk_s=5.0, min_chunk_s=0.5)
    assert chunks == [(0, wav.size)]


def test_vad_chunks_empty_audio():
    assert vad_chunks(np.zeros(0, dtype=np.float32), SR) == []


def test_vad_chunks_shorter_than_one_frame():
    wav = _tone(0.01)
    chunks = vad_chunks(wav, SR)
    assert chunks == [(0, wav.size)]


def test_chunks_cover_waveform_without_overlap():
    rng = np.random.default_rng(0)
    wav = np.concatenate([
        _tone(0.8), np.zeros(int(0.4 * SR), dtype=np.float32),
        rng.normal(0, 0.05, SR).astype(np.float32), np.zeros(int(0.3 * SR), dtype=np.float32),
        _tone(3.0),
    ])
    for chunks in (
        vad_chunks(wav, SR, max_chunk_s=2.0, min_chunk_s=0.5),
        fixed_window_chunks(wav, SR, 1.5),
    ):
        assert chunks[0][0] == 0 and chunks[-1][1] == wav.size
        for (a1, b1), (a2, b2) in zip(chunks, chunks[1:]):
            assert b1 == a2
        assert all(b > a for a, b in chunks)


# --------------------------------------------------------------------------- #
# Micro-CER
# --------------------------------------------------------------------------- #

def test_compute_micro_cer_exact_match(tmp_path):
    refs = {"a": "你好，世界！"}
    (tmp_path / "a.txt").write_text("你好世界", encoding="utf-8")
    result = compute_micro_cer(refs, tmp_path)
    assert result["files"] == 1
    assert result["characters"] == 4
    assert result["errors"] == 0
    assert result["cer"] == 0.0
    assert result["missing"] == []


def test_compute_micro_cer_substitutions_and_missing(tmp_path):
    refs = {"a": "你好世界", "b": "今天天气很好", "c": "缺失样本"}
    (tmp_path / "a.txt").write_text("你好世界", encoding="utf-8")
    (tmp_path / "b.txt").write_text("今天天气不错", encoding="utf-8")
    result = compute_micro_cer(refs, tmp_path)
    assert result["files"] == 2
    assert result["characters"] == len("你好世界") + len("今天天气很好")
    assert result["errors"] == 2
    assert result["cer"] == pytest.approx(2 / 10)
    assert result["missing"] == ["c"]


def test_compute_micro_cer_empty_hypothesis(tmp_path):
    refs = {"a": "你好世界", "b": "测试"}
    (tmp_path / "a.txt").write_text("", encoding="utf-8")
    (tmp_path / "b.txt").write_text("测试", encoding="utf-8")
    result = compute_micro_cer(refs, tmp_path)
    assert result["errors"] == 4
    assert result["cer"] == pytest.approx(4 / 6)


def test_compute_micro_cer_strips_rich_tags_and_case(tmp_path):
    refs = {"a": "HELLO WORLD"}
    (tmp_path / "a.txt").write_text("<|zh|><|NEUTRAL|>hello world", encoding="utf-8")
    result = compute_micro_cer(refs, tmp_path)
    assert result["errors"] == 0


def test_compute_micro_cer_requires_transcripts(tmp_path):
    with pytest.raises(ValueError):
        compute_micro_cer({"a": "x"}, tmp_path)


# --------------------------------------------------------------------------- #
# Frozen JSON contract
# --------------------------------------------------------------------------- #

def _minimal_payload():
    return {
        "machine": "win-b",
        "config": "unit-test",
        "device": "cuda:0",
        "dtype": "fp32",
        "threads": None,
        "batch_size": 1,
        "warmup_runs": 5,
        "repeat_runs": 3,
        "n_utterances": 200,
        "total_audio_s": 1020.286,
        "e2e_time_s": 8.8,
        "infer_time_s": 6.6,
        "rtf": 0.0065,
        "latency_ms": summarize_latencies([10.0, 20.0, 30.0]),
        "e2e_latency_ms": summarize_latencies([12.0, 22.0, 32.0]),
        "throughput_audio_s_per_s": 150.0,
        "peak_rss_mb": 1000.0,
        "peak_vram_mb": 1046.0,
        "cer": 0.0519,
        "extra": {"backend": "onnxruntime", "valid_frame_ratio": 1.0, "ttft_ms": None},
    }


def _assert_contract(data):
    for key in REQUIRED_TOP:
        assert key in data, f"missing key: {key}"
    for key in REQUIRED_LATENCY_KEYS:
        assert key in data["latency_ms"], f"missing latency key: {key}"
        assert key in data["e2e_latency_ms"], f"missing e2e latency key: {key}"
    assert isinstance(data["extra"], dict)
    assert isinstance(data["n_utterances"], int)
    assert data["latency_ms"]["mean"] <= data["latency_ms"]["p95"]


def test_save_bench_result_roundtrip_contract(tmp_path):
    out = save_bench_result(tmp_path / "win-b_unit.json", _minimal_payload())
    data = json.loads(out.read_text(encoding="utf-8"))
    _assert_contract(data)
    assert "timestamp" in data


def test_save_transcripts_writes_one_file_per_id(tmp_path):
    hyp_dir = tmp_path / "hyps"
    save_transcripts(hyp_dir, {"a": " 你好 ", "b": "世界"})
    assert (hyp_dir / "a.txt").read_text(encoding="utf-8") == "你好\n"
    assert (hyp_dir / "b.txt").read_text(encoding="utf-8") == "世界\n"


def test_summarize_latencies_ordering():
    stats = summarize_latencies([30.0, 10.0, 20.0])
    assert stats == {"mean": 20.0, "p50": 20.0, "p95": pytest.approx(29.0)}


def test_winb_logs_follow_contract():
    """Every win-b log in the sibling docs repo satisfies the frozen contract."""
    logs_dir = ROOT.parent / "coa-speech-docs" / "logs"
    logs = sorted(logs_dir.glob("win-b_*.json")) if logs_dir.is_dir() else []
    if not logs:
        pytest.skip("coa-speech-docs logs not available next to the repo")
    for path in logs:
        data = json.loads(path.read_text(encoding="utf-8"))
        _assert_contract(data)
        assert data["machine"] == "win-b", path.name
        assert data["cer"] is not None, f"{path.name}: cer must be backfilled"
        assert "timestamp" in data
        extra = data["extra"]
        if data["config"].startswith("batch-"):
            assert extra.get("valid_frame_ratio") is not None, path.name
        if data["config"].startswith("stream-"):
            assert extra.get("ttft_ms") is not None, path.name
