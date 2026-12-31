# SenseVoice-Small 短音频推理加速实验

本目录包含计算机组成与体系结构课程项目（题目：语音小模型）的评测与优化代码，基于上游仓库 [QwenAudio/SenseVoice](https://github.com/QwenAudio/SenseVoice) 展开。

分工细则、确定性抽样规则、原始日志与报告见资料仓库：<https://github.com/Xsean240/coa-speech-docs>。

## 实验目标与优化配置

在相同的确定性 200 条短音频清单（AISHELL-1 `SLR33` `test` 集）与统一计时口径下，按平台解耦并行评测延迟、吞吐、内存占用与准确率（CER）：

| 配置编号 | 运行后端与优化项 | 负责平台与分工 |
| :--- | :--- | :--- |
| `baseline` | PyTorch FP32 单条串行推理 | Fedora ThinkPad CPU（成员 A） |
| `ort-fp32` | ONNX Runtime 图优化 + CPU Memory Arena + 线程/绑核扩展 + 纯 NumPy CTC | Fedora ThinkPad CPU（成员 A） |
| `ort-int8` | ONNX Runtime INT8 量化推理 | Fedora ThinkPad CPU（成员 A） |
| `gpu-opt` | PyTorch FP32/FP16 与 ONNX Runtime CUDA 对比 | Windows B NVIDIA GPU（成员 B） |
| `batch-bucket` | 短音频随机批处理 vs 按时长排序分桶（Length Bucketing） | Windows B NVIDIA GPU（成员 B） |
| `stream-pipe` | 固定窗流式分块 + 前端特征提取/后端推理队列流水线 | Windows B NVIDIA GPU（成员 B） |

## 目录规划

```text
exp/
├── README.md                 # 实验入口与复现说明
├── requirements-exp.txt      # 评测与优化附加依赖
├── configs/
│   └── bench_default.yaml    # 统一评测参数（预热、重复次数、batch 与线程梯度）
├── common.py                 # 冻结的统一计时、清单加载与 JSON 输出接口（成员 A）
├── bench_baseline.py         # CPU/GPU PyTorch 基线脚本（成员 A）
├── export_onnx.py            # ONNX 导出与 INT8 量化脚本（成员 A）
├── bench_ort.py              # ORT FP32/INT8 与线程强扩展脚本（成员 A）
├── profile_hw.py             # CPU 峰值算力/内存带宽与 Roofline 辅助脚本（成员 A）
├── prepare_data.py           # AISHELL-1 确定性 200 条抽样与 manifest 生成（成员 B）
├── eval_cer.py               # 统一 micro-CER 核算与结果回填（成员 B）
├── bench_gpu.py              # GPU PyTorch FP32/FP16 与 ORT-CUDA 对比（成员 B）
├── bench_batch.py            # 随机 batch 与长度分桶批处理评测（成员 B）
└── bench_stream.py           # 流式分块与队列流水线评测（成员 B）

scripts/
├── run_perf_fedora.sh        # Fedora perf stat 硬件计数采集（成员 A）
├── run_fedora_all.sh         # Fedora CPU 全流程一键复现（成员 A）
└── run_win_all.ps1           # Windows B GPU/批处理/流式一键复现（成员 B）

tests/
└── test_exp_pipeline.py      # 分桶还原、NumPy CTC、流式边界与 CER 单元测试（成员 B）
```

## 环境准备

先安装仓库根目录 `requirements.txt`（NVIDIA GPU 机器请先安装对应 CUDA 版本的 `torch` 与 `torchaudio`），再安装附加依赖：

```bash
pip install -r requirements.txt
pip install -r exp/requirements-exp.txt
```

- 纯 CPU 机器（Fedora ThinkPad）先安装 CPU 版 `torch`/`torchaudio`，再安装其余依赖与 `onnxruntime`（避免 `requirements.txt` 将 `torch` 覆盖为 CUDA 版，装完确认 `torch.__version__` 仍带 `+cpu`）。
- NVIDIA GPU 机器（Windows B）请将 `onnxruntime` 替换为与本机 CUDA 匹配的 `onnxruntime-gpu`；若 Windows 用户名含中文，请将 `MODELSCOPE_CACHE` 指向纯英文目录。

## Fedora 一键复现（成员 A）

在 `SenseVoice/` 目录下执行（`PYTHON` 指向纯 CPU 虚拟环境中的解释器）：

```bash
# 1. 端到端冒烟复现（导出/核验 ONNX -> Roofline 探针 -> baseline / ort-fp32 / ort-int8）
PYTHON=/path/to/.venv/bin/python bash scripts/run_fedora_all.sh --smoke

# 2. 全量 200 条 AISHELL-1 评测 + Linux perf 硬件计数
PYTHON=/path/to/.venv/bin/python bash scripts/run_fedora_all.sh \
  /path/to/aishell1/data_aishell/manifest.jsonl \
  ./outputs_onnx ../coa-speech-docs/logs --with-perf

# 3. 使用内置脚本核算微平均 CER
/path/to/.venv/bin/python runtime/llama.cpp/benchmarks/compute_cer.py \
  --refs /path/to/refs_compute_cer.json --hyp_dir ./outputs_hyps/ort-int8
```

## 协作与分支约定

- 两位成员模块完全互斥，所有课程开发与日志通过各自功能分支 + 组内 Pull Request 合并至本 Fork 的 `main`。
- 本项目不向上游 `QwenAudio/SenseVoice` 提交 PR，所有实验改动均保留在本 Fork 仓库中。
