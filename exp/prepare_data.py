#!/usr/bin/env python3
"""Build the deterministic 200-utterance AISHELL-1 (SLR33) test manifest.

Implements the locked sampling rule in coa-speech-docs notes/workflow-and-handoff.md §4.1:
  1. test wavs with non-empty reference text and 1.0 <= duration_s <= 10.0
  2. sort candidate ids by ASCII ascending order
  3. idx = [int(i * len(items) / 200) for i in range(200)]
  4. write UTF-8 manifest.jsonl with id / audio_path / duration_s / ref_text

Only the transcript and the selected wavs are downloaded from the HuggingFace mirror;
audio files stay under `--data-dir` (outside Git).
"""

import argparse
import hashlib
import json
from pathlib import Path

DEFAULT_REPO = "shenyunhang/AISHELL-1"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "local_data" / "aishell1"
TRANSCRIPT_REL = "data_aishell/transcript/aishell_transcript_v0.8.txt"
TEST_PREFIX = "data_aishell/wav/test/"

# AISHELL-1 test wavs are 16 kHz, 16-bit mono PCM with a standard 44-byte header.
WAV_HEADER_BYTES = 44
BYTES_PER_SECOND = 16000 * 2


def parse_transcript(path: Path) -> dict:
    refs = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                refs[parts[0]] = parts[1].replace(" ", "")
    return refs


def estimate_duration_s(size_bytes: int) -> float:
    return (size_bytes - WAV_HEADER_BYTES) / BYTES_PER_SECOND


def measured_duration_s(path: Path) -> float:
    import soundfile as sf

    info = sf.info(str(path))
    return info.frames / info.samplerate


def list_test_wavs(repo_id: str) -> dict:
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(repo_id, files_metadata=True)
    wavs = {}
    for sibling in info.siblings:
        name = sibling.rfilename
        if name.startswith(TEST_PREFIX) and name.endswith(".wav"):
            size = sibling.lfs.size if sibling.lfs is not None else sibling.size
            wavs[Path(name).stem] = (name, size)
    return wavs


def download_file(repo_id: str, rel_path: str, data_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=rel_path, local_dir=str(data_dir)))


def download_many(repo_id: str, rel_paths, data_dir: Path, workers: int = 8) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    unique = list(dict.fromkeys(rel_paths))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        paths = list(pool.map(lambda rel: download_file(repo_id, rel, data_dir), unique))
    return dict(zip(unique, paths))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO, help="HuggingFace dataset mirror")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Local dataset root (outside Git)")
    parser.add_argument("--output", type=Path, default=None, help="manifest.jsonl path")
    parser.add_argument("--num", type=int, default=200)
    parser.add_argument("--min-duration", type=float, default=1.0)
    parser.add_argument("--max-duration", type=float, default=10.0)
    parser.add_argument("--boundary-margin", type=float, default=0.05,
                        help="Verify real audio duration for items within this many seconds of a limit")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent download workers")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    output = args.output or (data_dir / "data_aishell" / "manifest.jsonl")

    transcript_path = download_file(args.repo, TRANSCRIPT_REL, data_dir)
    refs = parse_transcript(transcript_path)
    wavs = list_test_wavs(args.repo)
    print(f"transcript entries: {len(refs)} | test wavs: {len(wavs)}")

    est = {}
    for sid, (rel, size) in wavs.items():
        if refs.get(sid):
            est[sid] = estimate_duration_s(size)

    def duration_of(sid: str) -> float:
        return est[sid]

    # Verify the WAV size formula on files closest to the thresholds before filtering.
    boundary = [
        sid for sid, d in est.items()
        if abs(d - args.min_duration) <= args.boundary_margin or abs(d - args.max_duration) <= args.boundary_margin
    ]
    boundary_paths = download_many(args.repo, [wavs[sid][0] for sid in sorted(boundary)], data_dir, args.workers)
    for sid in sorted(boundary):
        local = boundary_paths[wavs[sid][0]]
        measured = measured_duration_s(local)
        if abs(measured - est[sid]) > 1e-3:
            print(f"boundary duration corrected: {sid} est={est[sid]:.4f} measured={measured:.4f}")
        est[sid] = measured
    print(f"boundary check files: {len(boundary)}")

    items = sorted(sid for sid, d in est.items() if args.min_duration <= d <= args.max_duration)
    print(f"candidates (non-empty ref, {args.min_duration} <= d <= {args.max_duration}): {len(items)}")

    idx = [int(i * len(items) / args.num) for i in range(args.num)]
    selected = [items[i] for i in idx]

    selected_paths = download_many(args.repo, [wavs[sid][0] for sid in selected], data_dir, args.workers)

    rows = []
    for sid in selected:
        rel, _ = wavs[sid]
        local = selected_paths[rel]
        measured = measured_duration_s(local)
        if abs(measured - est[sid]) > 1e-3:
            print(f"duration corrected after download: {sid} est={est[sid]:.4f} measured={measured:.4f}")
            est[sid] = measured
        rows.append({
            "id": sid,
            "audio_path": rel[len("data_aishell/"):],
            "duration_s": round(est[sid], 4),
            "ref_text": refs[sid],
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    total = sum(r["duration_s"] for r in rows)
    chars = sum(len(r["ref_text"]) for r in rows)
    sha = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"wrote {output} ({len(rows)} utterances)")
    print(f"total_audio_s={total:.3f} mean={total / len(rows):.3f} "
          f"min={min(r['duration_s'] for r in rows):.3f} max={max(r['duration_s'] for r in rows):.3f}")
    print(f"total_ref_chars={chars}")
    print(f"manifest_sha256={sha}")


if __name__ == "__main__":
    main()
