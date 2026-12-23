<div align="center">

![CircuitRead — Towards Efficient and Universal Circuit Schematic Understanding](figures/circuitread-ink.png)

[![CircuitRead](https://img.shields.io/badge/CircuitRead-Universal-2563eb)](#简介)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch 2.5.1+](https://img.shields.io/badge/PyTorch-2.5.1%2B-EE4C2C?logo=pytorch&logoColor=white)](inference/README.md)
[![Model Card](https://img.shields.io/badge/Model-Card-7145b5)](MODEL_CARD.md)
[![Local Gradio demo](https://img.shields.io/badge/Demo-Gradio-f97316?logo=gradio&logoColor=white)](#本地推理)
[![Code license Apache 2.0](https://img.shields.io/badge/License-Apache--2.0-238636)](LICENSE)

[English](README.md) · [技术细节](#技术细节) · [Mini Bench](#mini-bench) · [本地推理](#本地推理) · [导出格式](docs/EXPORTS.md)

</div>

<p align="center">
  <a href="demo/examples/color.webp"><img src="figures/circuitread-fivevolt.gif" width="100%" alt="FiveVolt schematic, CircuitRead reconstruction and full scrolling recognition report"></a>
</p>

<p align="center">
  <img src="figures/circuitread-exports.gif" width="100%" alt="FiveVolt network tracing, SPICE connectivity draft and corresponding bill of materials">
</p>

## 简介

**CircuitRead** 是一款电路原理图识别工具，能够将原理图图像转换为机器可读的结构化数据。它可以识别元器件、读取参数并追踪引脚之间的连接，支持在原图上查看电气网络、核对物料清单及导出 SPICE 网表草稿。

## 技术细节

**领域预训练。** 我们在 **PaddleOCR-VL-1.8** 上引入双域分解超图先验架构（DFHP），将视觉特征与电气连接关系关联起来。预训练在 NVIDIA A10 上分三阶段共使用 24 万条数据（累计约 20 A10 卡时）：3 万条学习局部几何与拓扑（单张 A10 约 1 小时）、5 万条对齐图文特征（单张 A10 约 3.9 小时）、16 万条进行全参数领域继续预训练（含 121,834 条真实工程派生与 38,166 条合成样本，双张 A10 约 7.4 小时）。

**后训练。** 在预训练权重基础上，我们使用单张 NVIDIA H100 80GB 完成了两轮 BF16 全参数后训练（纯训练累计约 11.3 小时，其中最终多仓库轮次约 4.7 小时），训练数据覆盖经 8 层零泄漏防火墙筛选的 3,430 个独立开源仓库（4,082 页真实原理图）及合成回放。方法上结合了 30 万张多风格真实文字裁图（彩色、灰度、暗色、90°/270° 旋转、JPEG 压缩）的全参数 SFT、45%/55% 权重插值与任务回放防遗忘，以及 3,080 万参数 10 通道实例偏移 U-Net 几何前端（导线、符号、文字、连接点、交叉、引脚端点及元件/引脚偏移向量）。

**推理与重建。** 3,080 万参数的 U-Net 定位元件符号、导线、连接点、交叉与引脚端点。通用神经—符号求解器结合 9.14 亿参数读图模型的输出，自动归一化画布极性与色相，区分导线交叉与实际相连，并通过同名网络标签关联分离的线段，生成保留原图坐标的电路拓扑图。

## Mini Bench

**CircuitRead-Bench 验证集结果。** 在 20 页真实原理图验证集上评测（5,000 次配对 Bootstrap 重采样，seed=42；0 页格式失败）。

| 模型 | 评测方式 | JSON 合法率 | 综合得分（95% 置信区间） |
| :--- | :--- | ---: | ---: |
| **CircuitRead** | Dedicated Pipeline | 100% | **86.29 [78.72, 91.53]** |
| DeepSeek-V4.1-Flash | DeepSeek Harness | 100% | 60.42 [47.19, 72.68] |
| Tencent Hunyuan Hy4 Flash | WorkBuddy AI | 100% | 36.69 [18.63, 50.85] |

我们曾使用该验证集调优 CircuitRead。各系统的推理设置不同，表中分数应与独立测试集结果分开解读。[查看完整指标与排行榜](docs/LEADERBOARD.md) · [官方榜单](https://github.com/ZhangJ83/circuit-read-bench/blob/fcc26dbce95b4f626c77f0cfc233736a84827557/README.md#验证集排行榜)。

在 27 页[独立封印测试集](docs/BENCHMARKS.md)上（0 错，RTX 4060 单页 33.0 s），CircuitRead 综合得分 **56.76**（元件位号 **82.95%**、引脚电气连接 **37.74%**、坐标连接 **65.62%**）；在 50 个未见真实仓库上综合得分 **61.26**，在外部未见图及 `+120°` 色相旋转测试中均为 **76.70**。尚无整页完全正确的结果。

## 输出格式

[CircuitRead Markdown 协议](protocol/README.md)记录元件、引脚坐标、电气网络和待复核项。配套的 Python 解析器可将报告转换为电路图结构。在 [FiveVolt 示例](demo/examples/color.webp)中，模型将 `U1.3`、`C3.1`、`R1.1` 和 `J2.1` 归入同一网络 `#wire-15`。

## 本地推理

使用 Python 3.10 或更高版本，在仓库根目录运行以下命令。

**无需权重即可查看示例。** 演示页面提供彩色、灰度和反色原理图的预存识别结果。

```sh
python -m pip install -r demo/requirements.txt
python demo/app.py
```

**识别自己的原理图。** 仓库提供权重校验信息，权重需另行获取。识别模型包含可执行的 Python 代码，请按[推理指南](inference/README.md)将可信来源的模型文件放入 `weights/`。

```sh
python -m pip install ".[inference]"
python huggingface/verify_weights.py weights --only CircuitRead-1.6-Mix --only v16_instance_unet_best.pt
circuitread board.png --geom-routes all --batch 4 --svg --bom --spice --out results
```

打开 `results/board.html` 即可查看连接。上述命令还会导出 Markdown、JSON、连接网表、SVG、CSV 物料清单和 SPICE 网表草稿。仿真前请[核对引脚顺序和器件模型](docs/EXPORTS.md)。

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

如有疑问或发现问题，请通过 [GitHub Issues](https://github.com/ZhangJ83/circuit-read/issues) 反馈。
