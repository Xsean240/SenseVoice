#!/usr/bin/env python3
"""Micro-CER evaluation and evaluation-JSON backfill (aligned with compute_cer.py).

Reuses the normalization and edit-distance implementation of
runtime/llama.cpp/benchmarks/compute_cer.py so every configuration is scored
with the same rule: micro-CER = sum(edit distance) / sum(reference chars).

Usage:
  python exp/eval_cer.py --manifest manifest.jsonl --hyp-dir outputs_hyps/ort-fp32 \
      --update-json ../coa-speech-docs/logs/win-b_gpu-pt-fp32.json
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_COMPUTE_CER = (
    Path(__file__).resolve().parent.parent / "runtime" / "llama.cpp" / "benchmarks" / "compute_cer.py"
)


def _load_compute_cer():
    spec = importlib.util.spec_from_file_location("sensevoice_compute_cer", _COMPUTE_CER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_compute_cer = _load_compute_cer()
normalize_zh = _compute_cer.normalize_zh
edist = _compute_cer.edist


def load_refs(manifest_path: Path) -> dict:
    refs = {}
    with Path(manifest_path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            refs[str(item["id"])] = str(item.get("ref_text", ""))
    if not refs:
        raise ValueError(f"Empty manifest: {manifest_path}")
    return refs


def compute_micro_cer(refs: dict, hyp_dir: Path) -> dict:
    hyp_dir = Path(hyp_dir)
    if not hyp_dir.is_dir():
        raise FileNotFoundError(f"Hypothesis directory not found: {hyp_dir}")
    errors = characters = files = 0
    missing = []
    for sample_id, ref_text in refs.items():
        hyp_file = hyp_dir / f"{sample_id}.txt"
        if not hyp_file.is_file():
            missing.append(sample_id)
            continue
        ref = normalize_zh(ref_text)
        hyp = normalize_zh(hyp_file.read_text(encoding="utf-8"))
        errors += edist(ref, hyp)
        characters += len(ref)
        files += 1
    if files == 0:
        raise ValueError(f"No matching transcripts in {hyp_dir}")
    if characters == 0:
        raise ValueError("Matched transcripts have no reference characters after normalization")
    return {
        "files": files,
        "errors": errors,
        "characters": characters,
        "cer": errors / characters,
        "missing": missing,
    }


def update_json_cer(json_paths, cer: float) -> None:
    for json_path in json_paths:
        path = Path(json_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["cer"] = round(cer, 4)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"updated {path} cer={data['cer']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path, help="manifest.jsonl with id and ref_text")
    parser.add_argument("--hyp-dir", required=True, type=Path, help="Directory of <id>.txt transcripts")
    parser.add_argument("--update-json", nargs="+", type=Path, default=[],
                        help="Evaluation JSON file(s) whose 'cer' field is backfilled in place")
    args = parser.parse_args()

    refs = load_refs(args.manifest)
    result = compute_micro_cer(refs, args.hyp_dir)
    print(f"files={result['files']}  errors={result['errors']}  characters={result['characters']}  "
          f"micro-CER={result['cer'] * 100:.2f}%")
    if result["missing"]:
        examples = ", ".join(f"{sid}.txt" for sid in result["missing"][:3])
        print(f"Warning: missing {len(result['missing'])} of {len(refs)} transcripts, including {examples}",
              file=sys.stderr)
        if args.update_json:
            print("Refusing to backfill JSON with partial transcripts.", file=sys.stderr)
            return 1
    if args.update_json:
        update_json_cer(args.update_json, result["cer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
