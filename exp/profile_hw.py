"""Measure host memory bandwidth and ONNX graph FLOPs/bytes for Roofline analysis."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import onnx


DTYPE_BYTES = {
    onnx.TensorProto.FLOAT: 4,
    onnx.TensorProto.FLOAT16: 2,
    onnx.TensorProto.BFLOAT16: 2,
    onnx.TensorProto.DOUBLE: 8,
    onnx.TensorProto.INT8: 1,
    onnx.TensorProto.UINT8: 1,
    onnx.TensorProto.INT16: 2,
    onnx.TensorProto.UINT16: 2,
    onnx.TensorProto.INT32: 4,
    onnx.TensorProto.INT64: 8,
}


def measure_mem_bandwidth_gbs(array_mb: int = 128, repeats: int = 8) -> Dict[str, float]:
    """STREAM-style copy and triad throughput on arrays exceeding LLC capacity."""
    n = (array_mb * 1024 * 1024) // 4
    a = np.ones(n, dtype=np.float32)
    b = np.full(n, 2.0, dtype=np.float32)
    c = np.empty(n, dtype=np.float32)
    scalar = np.float32(3.0)

    # Warmup page faults
    np.copyto(c, a)
    np.add(a, b, out=c)

    copy_times: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        np.copyto(c, a)
        copy_times.append(time.perf_counter() - t0)

    triad_times: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        np.multiply(b, scalar, out=c)
        np.add(a, c, out=c)
        triad_times.append(time.perf_counter() - t0)

    bytes_arr = n * 4
    best_copy = min(copy_times)
    best_triad = min(triad_times)
    return {
        "array_mb": array_mb,
        "copy_gb_s": round((2 * bytes_arr) / best_copy / 1e9, 2),
        "triad_gb_s": round((3 * bytes_arr) / best_triad / 1e9, 2),
    }


def detect_cpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count() or 1,
        "model_name": platform.processor(),
        "simd_flags": [],
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        text = cpuinfo.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            if line.startswith("model name") and ":" in line:
                info["model_name"] = line.split(":", 1)[1].strip()
            if line.startswith("flags") and ":" in line:
                flags = set(line.split(":", 1)[1].split())
                info["simd_flags"] = [f for f in ("avx2", "fma", "avx512f", "avx512_vnni", "avx_vnni") if f in flags]
                break
    return info


def _tensor_nbytes(tensor: onnx.TensorProto) -> int:
    elem = 1
    for d in tensor.dims:
        elem *= max(int(d), 1)
    return elem * DTYPE_BYTES.get(tensor.data_type, 4)


def analyze_onnx_graph(onnx_path: Path, seq_len: int = 67) -> Dict[str, Any]:
    """Estimate static weight bytes and linear/conv FLOPs for a given LFR frame length."""
    model = onnx.load(str(onnx_path), load_external_data=False)
    inits: Dict[str, Tuple[Tuple[int, ...], int]] = {}
    total_weight_bytes = 0
    for init in model.graph.initializer:
        nb = _tensor_nbytes(init)
        total_weight_bytes += nb
        inits[init.name] = (tuple(int(d) for d in init.dims), nb)

    op_counts: Dict[str, int] = {}
    linear_flops = 0
    conv_flops = 0
    for node in model.graph.node:
        op = node.op_type
        op_counts[op] = op_counts.get(op, 0) + 1
        if op in ("MatMul", "Gemm", "MatMulInteger"):
            for inp in node.input[1:]:
                if inp in inits and len(inits[inp][0]) == 2:
                    d0, d1 = inits[inp][0]
                    linear_flops += 2 * seq_len * d0 * d1
                    break
        elif op in ("Conv", "ConvInteger"):
            if len(node.input) >= 2 and node.input[1] in inits:
                dims = inits[node.input[1]][0]
                if len(dims) >= 3:
                    prod = 1
                    for d in dims:
                        prod *= d
                    conv_flops += 2 * seq_len * prod

    total_flops = linear_flops + conv_flops
    ai = total_flops / total_weight_bytes if total_weight_bytes > 0 else 0.0
    return {
        "onnx_file": onnx_path.name,
        "file_size_mib": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "seq_len_frames": seq_len,
        "weight_bytes": total_weight_bytes,
        "weight_mib": round(total_weight_bytes / (1024 * 1024), 2),
        "linear_gflops": round(linear_flops / 1e9, 4),
        "conv_gflops": round(conv_flops / 1e9, 4),
        "total_gflops": round(total_flops / 1e9, 4),
        "arithmetic_intensity_flop_per_byte": round(ai, 2),
        "key_ops": {k: op_counts[k] for k in ("MatMul", "MatMulInteger", "DynamicQuantizeLinear", "Gemm", "Conv") if k in op_counts},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-dir", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=67, help="Representative LFR frame length (~4s audio)")
    parser.add_argument("--array-mb", type=int, default=128, help="Array size in MiB for memory bandwidth probe")
    parser.add_argument("--machine", default="fedora-thinkpad")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    graphs = {}
    for label, fname in (("fp32", "model.onnx"), ("int8", "model_quant.onnx")):
        p = args.onnx_dir / fname
        if p.is_file():
            graphs[label] = analyze_onnx_graph(p, seq_len=args.seq_len)

    payload = {
        "machine": args.machine,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cpu": detect_cpu_info(),
        "memory_bandwidth": measure_mem_bandwidth_gbs(array_mb=args.array_mb),
        "graphs": graphs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
