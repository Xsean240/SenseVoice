#!/usr/bin/env bash
set -euo pipefail

# Collect Linux perf hardware counters for SenseVoice CPU configurations on Fedora.
MANIFEST="${1:?Usage: $0 <manifest.jsonl> <onnx_dir> <logs_dir> [threads]}"
ONNX_DIR="${2:?Usage: $0 <manifest.jsonl> <onnx_dir> <logs_dir> [threads]}"
LOGS_DIR="${3:?Usage: $0 <manifest.jsonl> <onnx_dir> <logs_dir> [threads]}"
THREADS="${4:-4}"

PYTHON="${PYTHON:-python}"
MAX_CPU=$((THREADS - 1))
CPU_SET="0-${MAX_CPU}"
EVENTS="cycles,instructions,cache-references,cache-misses,LLC-loads,LLC-load-misses"

mkdir -p "${LOGS_DIR}" outputs_perf

run_perf() {
  local name="$1"
  shift
  local out_txt="${LOGS_DIR}/perf_fedora_${name}.txt"
  echo "[perf] ${name} (cpus=${CPU_SET})"
  perf stat -e "${EVENTS}" -o "${out_txt}" -- taskset -c "${CPU_SET}" "$@"
}

run_perf "baseline" \
  "${PYTHON}" exp/bench_baseline.py \
    --manifest "${MANIFEST}" --device cpu --threads "${THREADS}" \
    --warmup 2 --repeats 1 --machine fedora-thinkpad \
    --config-name "perf-baseline" --output "outputs_perf/baseline.json"

run_perf "ort-fp32-noarena" \
  "${PYTHON}" exp/bench_ort.py \
    --onnx-dir "${ONNX_DIR}" --manifest "${MANIFEST}" \
    --threads "${THREADS}" --no-cpu-mem-arena \
    --warmup 2 --repeats 1 --machine fedora-thinkpad \
    --config-name "perf-ort-fp32-noarena" --output "outputs_perf/ort_fp32_noarena.json"

run_perf "ort-fp32" \
  "${PYTHON}" exp/bench_ort.py \
    --onnx-dir "${ONNX_DIR}" --manifest "${MANIFEST}" \
    --threads "${THREADS}" \
    --warmup 2 --repeats 1 --machine fedora-thinkpad \
    --config-name "perf-ort-fp32" --output "outputs_perf/ort_fp32.json"

run_perf "ort-int8" \
  "${PYTHON}" exp/bench_ort.py \
    --onnx-dir "${ONNX_DIR}" --quantize --manifest "${MANIFEST}" \
    --threads "${THREADS}" \
    --warmup 2 --repeats 1 --machine fedora-thinkpad \
    --config-name "perf-ort-int8" --output "outputs_perf/ort_int8.json"

echo "Saved perf summaries to ${LOGS_DIR}/perf_fedora_*.txt"
