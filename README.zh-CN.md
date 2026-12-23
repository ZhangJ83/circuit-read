<div align="center">

![CircuitRead — Towards Efficient and Universal Circuit Schematic Understanding](figures/circuitread-ink.png)

[![Release 1.0](https://img.shields.io/badge/Release-1.0-2563eb)](#简介)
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

**CircuitRead 1.0** 是一款电路原理图识别工具，能够将原理图图像转换为机器可读的结构化数据。它可以识别元器件、读取参数并追踪引脚之间的连接，支持在原图上查看电气网络、核对物料清单及导出 SPICE 网表草稿。

## 技术细节

**领域预训练。** 我们在 **PaddleOCR-VL-1.8** 上引入双域分解超图先验架构（DFHP），将视觉特征与电气连接关系关联起来。三个阶段依次使用 3 万、5 万和 16 万条样本，分别学习局部几何与拓扑、对齐图文特征，并进行全参数领域继续预训练。

**后训练。** 我们混合真实工程与合成样本，对识别模型的全部 9.14 亿个参数进行微调，重点训练元件标注识别、引脚归属和连通判断，再通过权重插值与任务回放保留通用文字识别能力。

**推理与重建。** 3,080 万参数的 U-Net 负责定位元件符号、导线、连接点和引脚端点。求解器结合文字识别结果，区分导线交叉与实际相连的情况，并通过同名网络标签关联分离的线段，生成保留原图坐标的电路拓扑图。

## Mini Bench

**CircuitRead-Bench 验证集结果。** CircuitRead v16.0 采用 `fusion12` 通用求解器与基于 3,430 个独立真实仓库（4,082 页）训练的 `v16_instance_unet_best.pt` / `CircuitRead-1.6-Mix`（前代基线在[排行榜](https://github.com/ZhangJ83/circuit-read-bench/blob/fcc26dbce95b4f626c77f0cfc233736a84827557/README.md#验证集排行榜)中记为 **CircuitRead v15.5**）。

| 模型 | 评测方式 | JSON 合法率 | 综合得分（95% 置信区间） |
| :--- | :--- | ---: | ---: |
| **CircuitRead v16.0** | Dedicated Pipeline | 100% | **86.29**（v16-11b: `86.18 [78.55, 91.48]`） |
| CircuitRead v15.5 | Dedicated Pipeline | 100% | 85.62 [77.63, 90.97] |
| DeepSeek-V4.1-Flash | DeepSeek Harness | 100% | 60.42 [47.19, 72.68] |
| Tencent Hunyuan Hy4 Flash | WorkBuddy AI | 100% | 36.69 [18.63, 50.85] |

我们曾使用该验证集调优 CircuitRead。各系统的推理设置不同，表中分数应与独立测试集结果分开解读。[查看完整指标与排行榜](docs/LEADERBOARD.md) · [官方榜单](https://github.com/ZhangJ83/circuit-read-bench/blob/fcc26dbce95b4f626c77f0cfc233736a84827557/README.md#验证集排行榜)。

在 27 页[独立封印测试集](docs/BENCHMARKS.md)上，CircuitRead v16.0 综合得分达 **56.76**（0 错、33.0 s/页），元件位号、引脚电气连接与坐标连接的 Micro-F1 分别为 **82.95%**、**37.74%**（较 v15.5 22.89% 命中近翻倍）和 **65.62%**（较 48.61% +17.01 pt）；在 50 个未见真实仓库上达 **61.26**（+18.45），外部未见集及 +120° 色相旋转均为 **76.70**，尚无整页完全正确的结果。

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
  title   = {{CircuitRead} 1.0: Towards Efficient and Universal Circuit Schematic Understanding},
  version = {1.0},
  year    = {2026},
  url     = {https://github.com/ZhangJ83/circuit-read}
}
```

## 联系方式

如有疑问或发现问题，请通过 [GitHub Issues](https://github.com/ZhangJ83/circuit-read/issues) 反馈。
