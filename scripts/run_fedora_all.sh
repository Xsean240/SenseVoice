#!/usr/bin/env bash
set -euo pipefail

# One-click reproduction for Fedora ThinkPad CPU benchmarks (Member A).
MANIFEST="${1:?Usage: $0 <manifest.jsonl> [onnx_dir] [logs_dir] [--with-perf]}"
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
