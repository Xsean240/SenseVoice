"""Shared timing, manifest, and result I/O helpers for SenseVoice benchmarks."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional


@dataclass
class SampleRecord:
    id: str
    audio_path: Path
    duration_s: float
    ref_text: str = ""


def load_yaml_config(path: Path) -> Dict[str, Any]:
    import yaml

    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_manifest(manifest_path: Path) -> List[SampleRecord]:
    manifest_path = Path(manifest_path)
    base_dir = manifest_path.parent
    records: List[SampleRecord] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            item = json.loads(line)
            audio = Path(item["audio_path"])
            if not audio.is_absolute():
                audio = (base_dir / audio).resolve()
            records.append(
                SampleRecord(
                    id=str(item["id"]),
                    audio_path=audio,
                    duration_s=float(item["duration_s"]),
                    ref_text=str(item.get("ref_text", "")),
                )
            )
    if not records:
        raise ValueError(f"Empty manifest: {manifest_path}")
    return records


def sync_device(device: str) -> None:
    if not device.startswith("cuda"):
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize(device)


def now_s(device: str = "cpu") -> float:
    sync_device(device)
    return time.perf_counter()


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = k - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def summarize_latencies(latencies_ms: List[float]) -> Dict[str, float]:
    if not latencies_ms:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    ordered = sorted(latencies_ms)
    mean_val = sum(ordered) / len(ordered)
    return {
        "mean": round(mean_val, 3),
        "p50": round(_percentile(ordered, 50.0), 3),
        "p95": round(_percentile(ordered, 95.0), 3),
    }


def get_peak_rss_mb() -> float:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(usage / 1024.0, 2)
    except ImportError:
        pass
    try:
        import psutil

        mem = psutil.Process().memory_info()
        peak = getattr(mem, "peak_wset", mem.rss)
        return round(peak / (1024.0 * 1024.0), 2)
    except ImportError:
        return -1.0


def get_peak_vram_mb(device: str) -> Optional[float]:
    if not device.startswith("cuda"):
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)


def save_transcripts(hyp_dir: Path, transcripts: Dict[str, str]) -> None:
    hyp_dir = Path(hyp_dir)
    hyp_dir.mkdir(parents=True, exist_ok=True)
    for sample_id, text in transcripts.items():
        (hyp_dir / f"{sample_id}.txt").write_text(text.strip() + "\n", encoding="utf-8")


def save_bench_result(output_path: Path, payload: Dict[str, Any]) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    output_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_path
