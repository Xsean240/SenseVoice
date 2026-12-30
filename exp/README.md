# SenseVoice-Small 短音频推理加速实验

本目录包含计算机组成与体系结构课程项目（题目：语音小模型）的评测与优化代码，基于上游仓库 [QwenAudio/SenseVoice](https://github.com/QwenAudio/SenseVoice) 展开。

调研笔记、讨论记录、数据许可清单、原始日志与报告见资料仓库：<https://github.com/Xsean240/coa-speech-docs>。

## 实验目标与优化配置

在统一测试集与计时口径下，围绕短音频识别比较延迟、吞吐、内存占用与准确率（CER）：

| 配置编号 | 运行后端与优化项 | 适用平台 |
| :--- | :--- | :--- |
| `baseline` | PyTorch FP32 单条串行推理 | Fedora CPU / Windows GPU |
| `ort-fp32` | ONNX Runtime 图优化 + CPU Memory Arena + 线程/绑核调优 | Fedora CPU |
| `ort-int8` | ONNX Runtime INT8 量化 + 纯 NumPy CTC 解码 | Fedora CPU |
| `batch-bucket` | 短音频批处理 + 按时长排序分桶（减少 padding 计算） | Fedora CPU / Windows GPU |
| `stream-pipe` | 固定窗/VAD 流式分块 + 前端特征提取与推理流水线重叠 | Fedora CPU / Windows GPU |
| `gpu-opt` | PyTorch FP16 与 ONNX Runtime CUDA 推理对比 | Windows NVIDIA GPU |

## 目录规划

```text
exp/
├── README.md                 # 实验入口与复现说明
├── requirements-exp.txt      # 评测与优化附加依赖
├── configs/
│   └── bench_default.yaml    # 统一评测口径参数（预热、重复次数、batch 与线程梯度）
└── (后续按分支提交 bench / export / streaming / profiling 脚本)
```

## 环境准备

先按仓库根目录 `requirements.txt` 安装基础依赖（NVIDIA GPU 机器请先安装对应 CUDA 版本的 `torch` 与 `torchaudio`），再安装实验附加依赖：

```bash
pip install -r requirements.txt
pip install -r exp/requirements-exp.txt
```

- 纯 CPU 机器（如 Fedora ThinkPad）默认安装 `onnxruntime`。
- NVIDIA GPU 机器（Windows 笔记本）请将 `onnxruntime` 替换为与本机 CUDA/cuDNN 匹配的 `onnxruntime-gpu`。

## 协作与分支约定

- 课程实验改动通过功能分支 + Pull Request 合并至本 Fork 的 `main`。
- 拟向上游提交的通用修复或改进从 `upstream/main` 单独拉取干净分支，不混入 `exp/` 目录内容。
