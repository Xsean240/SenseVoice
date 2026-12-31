#!/usr/bin/env bash
set -euo pipefail

# One-click reproduction for Fedora ThinkPad CPU benchmarks (Member A).
if [ "${1:-}" = "--smoke" ]; then
  ONNX_DIR="${2:-./outputs_onnx}"
  OUT_DIR="${3:-./outputs_smoke_repro}"
  PYTHON="${PYTHON:-python}"
  NPROC_AVAIL="$(nproc)"
  BASE_THREADS=4
  if [ "${NPROC_AVAIL}" -lt "${BASE_THREADS}" ]; then
    BASE_THREADS="${NPROC_AVAIL}"
  fi
  CPU_SET="0-$((BASE_THREADS - 1))"
  mkdir -p "${ONNX_DIR}" "${OUT_DIR}"

  echo "=== [smoke] 1. Export/Verify FP32 & INT8 ONNX ==="
  "${PYTHON}" exp/export_onnx.py --output-dir "${ONNX_DIR}"

  echo "=== [smoke] 2. Hardware & Roofline Profile ==="
  "${PYTHON}" exp/profile_hw.py \
    --onnx-dir "${ONNX_DIR}" --machine fedora-thinkpad \
    --output "${OUT_DIR}/fedora-thinkpad_roofline_smoke.json"

  SMOKE_DIR="$("${PYTHON}" -c "from modelscope.hub.snapshot_download import snapshot_download; print(snapshot_download('iic/SenseVoiceSmall'))")"

  echo "=== [smoke] 3. PyTorch FP32 Baseline (t=${BASE_THREADS}) ==="
  taskset -c "${CPU_SET}" "${PYTHON}" exp/bench_baseline.py \
    --smoke --device cpu --threads "${BASE_THREADS}" \
    --warmup 2 --repeats 1 --machine fedora-thinkpad \
    --config-name "baseline-smoke" \
    --output "${OUT_DIR}/fedora-thinkpad_baseline_smoke.json" \
    --hyp-dir "${OUT_DIR}/hyp_baseline"

  echo "=== [smoke] 4. ORT FP32 & INT8 (t=${BASE_THREADS}) ==="
  taskset -c "${CPU_SET}" "${PYTHON}" exp/bench_ort.py \
    --onnx-dir "${ONNX_DIR}" --smoke-dir "${SMOKE_DIR}" \
    --threads "${BASE_THREADS}" --warmup 2 --repeats 1 \
    --machine fedora-thinkpad --config-name "ort-fp32-smoke" \
    --output "${OUT_DIR}/fedora-thinkpad_ort-fp32_smoke.json" \
    --hyp-dir "${OUT_DIR}/hyp_ort-fp32"

  taskset -c "${CPU_SET}" "${PYTHON}" exp/bench_ort.py \
    --onnx-dir "${ONNX_DIR}" --quantize --smoke-dir "${SMOKE_DIR}" \
    --threads "${BASE_THREADS}" --warmup 2 --repeats 1 \
    --machine fedora-thinkpad --config-name "ort-int8-smoke" \
    --output "${OUT_DIR}/fedora-thinkpad_ort-int8_smoke.json" \
    --hyp-dir "${OUT_DIR}/hyp_ort-int8"

  echo "Smoke reproduction done. Outputs written to ${OUT_DIR}"
  exit 0
fi

MANIFEST="${1:?Usage: $0 [--smoke | <manifest.jsonl> [onnx_dir] [logs_dir] [--with-perf]]}"
ONNX_DIR="${2:-./outputs_onnx}"
LOGS_DIR="${3:-../coa-speech-docs/logs}"
WITH_PERF="${4:-}"

PYTHON="${PYTHON:-python}"
HYP_ROOT="./outputs_hyps"
NPROC_AVAIL="$(nproc)"
BASE_THREADS=4
if [ "${NPROC_AVAIL}" -lt "${BASE_THREADS}" ]; then
  BASE_THREADS="${NPROC_AVAIL}"
fi

mkdir -p "${ONNX_DIR}" "${LOGS_DIR}" "${HYP_ROOT}"

echo "=== 1. Export FP32 & INT8 ONNX ==="
"${PYTHON}" exp/export_onnx.py --output-dir "${ONNX_DIR}"

echo "=== 2. Hardware & Roofline Profile ==="
"${PYTHON}" exp/profile_hw.py \
  --onnx-dir "${ONNX_DIR}" --machine fedora-thinkpad \
  --output "${LOGS_DIR}/fedora-thinkpad_roofline.json"

echo "=== 3. PyTorch FP32 Baseline (t=${BASE_THREADS}) ==="
taskset -c "0-$((BASE_THREADS - 1))" "${PYTHON}" exp/bench_baseline.py \
  --manifest "${MANIFEST}" --device cpu --threads "${BASE_THREADS}" \
  --warmup 5 --repeats 3 --machine fedora-thinkpad \
  --config-name "baseline" \
  --output "${LOGS_DIR}/fedora-thinkpad_baseline.json" \
  --hyp-dir "${HYP_ROOT}/baseline"

echo "=== 4. ORT FP32 No-Arena Ablation (t=${BASE_THREADS}) ==="
taskset -c "0-$((BASE_THREADS - 1))" "${PYTHON}" exp/bench_ort.py \
  --onnx-dir "${ONNX_DIR}" --manifest "${MANIFEST}" \
  --threads "${BASE_THREADS}" --no-cpu-mem-arena \
  --warmup 5 --repeats 3 --machine fedora-thinkpad \
  --config-name "ort-fp32-noarena" \
  --output "${LOGS_DIR}/fedora-thinkpad_ort-fp32-noarena.json"

echo "=== 5. ORT FP32 & INT8 Thread Scaling ==="
for T in 1 2 4 8; do
  if [ "${T}" -gt "${NPROC_AVAIL}" ]; then
    continue
  fi
  CPU_SET="0-$((T - 1))"
  HYP_FP32=()
  HYP_INT8=()
  if [ "${T}" -eq "${BASE_THREADS}" ]; then
    HYP_FP32=(--hyp-dir "${HYP_ROOT}/ort-fp32")
    HYP_INT8=(--hyp-dir "${HYP_ROOT}/ort-int8")
  fi

  taskset -c "${CPU_SET}" "${PYTHON}" exp/bench_ort.py \
    --onnx-dir "${ONNX_DIR}" --manifest "${MANIFEST}" \
    --threads "${T}" --warmup 5 --repeats 3 \
    --machine fedora-thinkpad --config-name "ort-fp32-t${T}" \
    --output "${LOGS_DIR}/fedora-thinkpad_ort-fp32-t${T}.json" "${HYP_FP32[@]}"

  taskset -c "${CPU_SET}" "${PYTHON}" exp/bench_ort.py \
    --onnx-dir "${ONNX_DIR}" --quantize --manifest "${MANIFEST}" \
    --threads "${T}" --warmup 5 --repeats 3 \
    --machine fedora-thinkpad --config-name "ort-int8-t${T}" \
    --output "${LOGS_DIR}/fedora-thinkpad_ort-int8-t${T}.json" "${HYP_INT8[@]}"
done

if [ "${WITH_PERF}" = "--with-perf" ]; then
  echo "=== 6. Linux perf stat Counters ==="
  bash scripts/run_perf_fedora.sh "${MANIFEST}" "${ONNX_DIR}" "${LOGS_DIR}" "${BASE_THREADS}"
fi

echo "Done. Logs written to ${LOGS_DIR}"
