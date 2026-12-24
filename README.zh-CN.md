<div align="center">

![CircuitRead — Towards Efficient and Universal Circuit Schematic Understanding](figures/circuitread-ink.png)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-CircuitRead-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/yingchu83/CircuitRead)
[![ModelScope](https://img.shields.io/badge/ModelScope-CircuitRead-624AFF)](https://www.modelscope.cn/models/yingchu/CircuitRead)
[![Benchmark](https://img.shields.io/badge/CircuitRead--Bench-84.80%20%231-2563eb)](https://github.com/ZhangJ83/circuit-read-bench#circuitread-bench-mini-50-排行榜)
[![Model Card](https://img.shields.io/badge/Model-Card-7145b5)](MODEL_CARD.md)
[![Code license Apache 2.0](https://img.shields.io/badge/License-Apache--2.0-238636)](LICENSE)

[English](README.md) · [技术细节](#技术细节) · [Mini Bench](#mini-bench) · [输出格式](#输出格式) · [快速开始](#快速开始) · [导出格式](docs/EXPORTS.md)

</div>

<p align="center">
  <img src="figures/circuitread-fivevolt.gif" width="100%" alt="FiveVolt schematic, CircuitRead reconstruction and full scrolling recognition report">
</p>

<p align="center">
  <img src="figures/circuitread-exports.gif" width="100%" alt="FiveVolt network tracing, SPICE connectivity draft and corresponding bill of materials">
</p>

## 简介

**CircuitRead** 是一款电路原理图识别工具，能够将原理图图像转换为机器可读的结构化数据。它可以识别元器件、读取参数并追踪引脚之间的连接，支持在原图上查看电气网络、核对物料清单及导出 SPICE 网表草稿。

## 技术细节

<p align="center">
  <img src="figures/circuitread-architecture.png" width="100%" alt="CircuitRead Architecture">
</p>

**架构设计与预训练。** 我们在 **PaddleOCR-VL-1.8** 视觉主干上设计了**电路拓扑分支**，将引脚、导线、连接点与交叉点直接建模为图特征，通过门控跨模态融合接入读图解码器，并与 3,080 万参数 10 通道实例偏移 U-Net 及通用神经—符号求解器协同工作。预训练在 NVIDIA A10 上分三阶段使用 24 万条数据（累计约 20 A10 卡时）：3 万条学习局部几何与拓扑（单张 A10 约 1 小时）、5 万条对齐图文特征（单张 A10 约 3.9 小时）、16 万条进行全参数领域继续预训练（含 121,834 条真实工程派生与 38,166 条合成样本，双张 A10 约 7.4 小时）。

**后训练。** 在预训练权重基础上，我们在 NVIDIA H100 80GB 上完成了多阶段 BF16 全参数后训练（累计约 16 H100 卡时），覆盖多仓库真实原理图与多风格增强（彩色、灰度、暗色、色相旋转、旋转裁图与 JPEG 压缩）。我们将 3,080 万参数 10 通道 U-Net 升级至 1536 px 高分辨率并强化导线交叉直通区分；对全部 9.14 亿读图参数引入紧凑的元件优先电路表示，结合面向电气连通性的可验证奖励强化学习（全参数在线 GRPO），并进一步扩展至 4.0 MP 稀疏高分辨率视觉编码以提升小字参数与密集引脚识别。

**推理与重建。** 3,080 万参数的 U-Net 在 1536 px 下定位元件符号、导线、连接点、交叉与引脚端点；9.14 亿参数读图模型以 4.0 MP 稀疏视觉编码处理整页原理图，配合匿名引脚物理簇对齐与坐标吸附，输出保留原图坐标的完整电路拓扑图。

## Mini Bench

**CircuitRead-Bench Mini 50 排行榜**（覆盖 8 大工程领域，共 50 页真实原理图，5,000 次 Bootstrap 重采样，seed=42）：

| 模型 | 推理设置 / 强度 | Harness 框架 | 结构有效 | 综合得分（95% CI） | 去几何 | 耗时 | 费用 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **CircuitRead** | 4.0 MP 稀疏输入 | Dedicated Pipeline | 50/50 | **84.80 [81.56, 88.30]** | 84.84 | **2分30秒\*** | — |
| Gemini Neon | — | Gemini App | 50/50 | 82.90 [79.93, 85.58] | **89.05** | 41分46秒 | — |
| Qwen-4.0-Max | 极高 | Qoder CN | 50/50 | 77.90 [74.77, 80.80] | 86.17 | 1小时23分 | 约 ¥35.31 |
| Gemini Helium | — | Gemini App | 50/50 | 77.03 [72.88, 80.66] | 84.89 | < 20分钟 | — |
| DeepSeek-V4.1-Flash-1214 | Max | DeepSeek Harness | 48/50 | 70.35 [66.59, 73.85] | 78.11 | 51分30秒 | ¥5.27 |
| GLM-5.4 | 最高 | ZCode Desktop | 35/50 | 49.17 [38.79, 59.30] | 54.21 | 2小时29分 | 约 ¥75.93 |
| Tencent Hunyuan Hy4 Flash | High | WorkBuddy | 46/50 | 38.71 [34.03, 43.71] | 42.92 | 26分18秒 | 15.19 代币 |

**八项细分指标**（Micro-F1 %，粗体标出列内最高）：

| 模型 | Refs | Values | Pins | Networks | Pairs | Names | CoordEp | CoordPairs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CircuitRead** | 98.81 | 94.62 | 97.07 | 68.40 | 71.35 | **83.23** | **94.94** | **74.10** |
| Gemini Neon | **100.00** | **99.29** | 99.53 | **83.66** | **84.05** | 59.74 | 38.89 | 16.20 |
| Qwen-4.0-Max | 99.88 | 96.56 | 99.64 | 78.04 | 78.91 | 56.73 | 6.35 | 0.72 |
| Gemini Helium | **100.00** | 97.87 | **99.80** | 72.40 | 76.23 | 57.43 | 9.41 | 3.14 |
| DeepSeek-V4.1-Flash-1214 | 97.64 | 89.40 | 95.26 | 64.63 | 65.16 | 52.38 | 0.97 | 0.03 |
| GLM-5.4 | 70.26 | 64.87 | 68.57 | 41.24 | 41.66 | 37.29 | 6.84 | 0.72 |
| Tencent Hunyuan Hy4 Flash | 78.77 | 47.59 | 74.22 | 15.27 | 20.87 | 22.18 | 1.53 | 0.06 |

\* CircuitRead 耗时 2 分 30 秒（输出 58,769 Token，均 1,175 Token/页）；通用模型耗时与费用均取自对应 Harness 或账单记录。完整 Token 分项与更多评测见[官方排行榜](https://github.com/ZhangJ83/circuit-read-bench#circuitread-bench-mini-50-排行榜)。

## 输出格式

CircuitRead 按 [CircuitRead Markdown 协议](protocol/README.md)输出包含元件、引脚坐标与电气网络的结构化电路图，支持导出交互式 HTML、JSON、SVG、CSV 物料清单与 SPICE 网表草稿（详见[导出格式说明](docs/EXPORTS.md)）。

## 快速开始

需要 Python 3.10 及以上版本。按[推理指南](inference/README.md)将权重放入 `weights/` 后运行：

```sh
python -m pip install ".[inference]"
python infer.py --image board.png --model-dir weights --out-dir results
```

批量处理 JSONL 清单时传入 `--input-jsonl manifest.jsonl --images-dir images/`；如需导出交互式 HTML、SVG、BOM 与 SPICE 草稿，请见[推理指南](inference/README.md)与[导出格式说明](docs/EXPORTS.md)。

## 赛事荣誉

本项目的早期版本在百度主办的[第十届飞桨黑客松 · PaddleOCR 全球衍生模型挑战赛](https://github.com/PaddlePaddle/PaddleOCR/issues/17858)中进入决赛，获得**决赛第 7 名（Top 10 获奖衍生模型）**。

## 许可协议

代码采用 [Apache 2.0](LICENSE) 许可。权重和数据集请参阅[模型卡](MODEL_CARD.md)及各自的许可条款。

## 引用

```bibtex
@software{circuitread2026,
  author  = {Zhang, Jianning},
  title   = {{CircuitRead}: Towards Efficient and Universal Circuit Schematic Understanding},
  year    = {2026},
  url     = {https://github.com/ZhangJ83/circuit-read}
}
```

## 联系方式

如有疑问或发现问题，请通过 [GitHub Issues](https://github.com/ZhangJ83/circuit-read/issues) 反馈，或发送邮件至 [zhangjn83@mail2.sysu.edu.cn](mailto:zhangjn83@mail2.sysu.edu.cn)。
