# tiny-mm-jepa

> 一个轻量、可复现的 **JEPA + SADL 基础原理验证与学习原型**（PyTorch，原生支持 Apple Silicon MPS / CUDA / CPU）。

[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3B82F6.svg)](#快速复现)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](#快速复现)

---

## 写在前面（先说清楚定位）

最近听说浙江大学 **孙俊涵同学（`@DavidSunok47`）** 在 JEPA 方向的新进展，非常期待！不过他最新的《真正的智能》目前尚未开源，等得手痒便先自己动手，对照他**之前已经正式发表并开源的防表征坍塌工作 SADL**（[zju3dv/SADL](https://github.com/zju3dv/SADL) / [arXiv:2611.21596](https://arxiv.org/abs/2611.21596)），用 PyTorch 从零手写复现了一版 `SADL` 与 `SIGReg`，并搭了个玩具级三模态物理环境，做了三个基础机制的实测验证：

1. **防表征坍塌（SADL）**：在带 `BatchNorm` 投影头、激进学习率的端到端 JEPA 中，仅约束投影输出 $Z$ 是否真的会出现“隐藏均值坍塌”？加上零额外参数的 SADL 能否救活？
2. **多模态互学（Cross-Modal JEPA）**：在无像素重建、无 Token 重建、无 EMA 目标编码器的设定下，视觉 / 文本 / 雷达三种互补模态在隐空间互相预测，能否彼此提升表征质量？
3. **小规模 Scaling 稳定性**：在 `495k → 2.16M → 5.91M` 参数量扩展时，SADL 能否保持高秩、零坍塌？

> **坦诚声明**
> - 本项目只是一个 **32×32 合成场景下的小型学习验证原型**，**并非**作者尚未公开的新论文《真正的智能》的实现，离真实世界大规模多模态智能也还差得很远。
> - SADL 与 SIGReg 的核心算法思想与数学公式全部归功于原作者团队（详见 [NOTICE.md](NOTICE.md)），本项目仅做独立复现、MPS 适配与跨模态小实验记录。欢迎提 Issue / PR 批评指正！

---

## 我们复现了什么 vs. 自己搭了什么

| 模块 | 来源说明 | 对应文件 |
|---|---|---|
| **SADL 供需几何防坍塌 & SIGReg** | 对照 [zju3dv/SADL](https://github.com/zju3dv/SADL) 官方源码从零用 PyTorch 复现（SPD 对数行列式改用等价 Cholesky 形式以原生支持 Mac MPS） | [`src/mm_jepa/regularizers.py`](src/mm_jepa/regularizers.py) |
| **三模态物理小世界数据集** | 自建合成验证环境：视觉（随机背景噪声+遮挡）+ 文本（同义词+双语序+掩码）+ 4 通道空间-运动学雷达 | [`src/mm_jepa/data.py`](src/mm_jepa/data.py) |
| **三模态编码器 & 统一条件预测器** | Conv-Stem ViT + Text Transformer + 1D Radar Transformer + `BNProjector` + 共享 AdaLN-Zero 条件预测器 | [`src/mm_jepa/encoders.py`](src/mm_jepa/encoders.py), [`predictor.py`](src/mm_jepa/predictor.py), [`model.py`](src/mm_jepa/model.py) |
| **几何诊断、线性探针 & SVG 绘图** | 有效秩、中心化能量占比、冻结编码器探针、隐空间跨模态检索、零 `matplotlib` 依赖 SVG 图表 | [`src/mm_jepa/metrics.py`](src/mm_jepa/metrics.py), [`visualize.py`](src/mm_jepa/visualize.py) |
| **数学单元测试 & 一键实验脚本** | 验证 SADL 单侧性、停梯度、隐藏均值坍塌检测、尺度不变性，以及全部 3 组对比实验 | [`tests/test_sadl_and_model.py`](tests/test_sadl_and_model.py), [`scripts/`](scripts/) |

---

## 核心公式速览

在带 `BatchNorm` 投影头的 JEPA 中，编码器输出 $H$ 即使发生“共享均值占主导、样本差异极小”的坍塌，`BatchNorm` 也会静默减去均值并把微小噪声拉回单位方差，使仅作用于投影端 $Z$ 的正则化器失效。SADL 从脱离梯度的 $Z$ 计算**需求容量** $q$，度量编码器 $H$ 的**供给容量** $k$，仅在供不应求（$k < q$）时直接约束编码器 $H$：

$$q_{\mathrm{reg}} = \operatorname{clip}\!\left(1 - \frac{\mathcal{D}(Z)}{\mathcal{D}(0)},\, 0,\, 1\right), \quad q_{\mathrm{exc}} = C_{\mathrm{exc}}(\mathrm{sg}(Z)), \quad q = \sqrt{q_{\mathrm{reg}}\, q_{\mathrm{exc}}}$$

$$k_{\mathrm{exc}} = C_{\mathrm{exc}}(H), \quad k_{\mathrm{tr}} = C_{\mathrm{tr}}(H, \mathrm{sg}(Z)), \quad k = \min(k_{\mathrm{exc}}, k_{\mathrm{tr}})$$

$$\mathcal{S}(H, \mathrm{sg}(Z)) = \big[\log(q + \epsilon) - \log(k + \epsilon)\big]_+^2, \qquad \mathcal{L}_{\text{reg}} = \lambda_D\,\mathcal{D}(Z) + \lambda_S\,\mathcal{S}(H, \mathrm{sg}(Z))$$

---

## 实测验证结果（Apple Silicon MPS）

### 实验 1：表征坍塌 vs. SADL（激进学习率 `lr=4.5e-3`，无 warmup）

| 配置 | 编码器有效秩 `Rank(H)` | 中心化能量占比 `Var/E(H)` | 供给容量 `k` | 平均余弦 `Cos(H)` | 视觉冻结探针均值 | 坐标回归 `Pos R²` |
|---|---:|---:|---:|---:|---:|---:|
| `vanilla`（无正则） | 3.1 | 0.438 | 0.051 | 0.560 | 39.4% | 0.00 |
| `sigreg_only`（仅投影端 SIGReg） | 13.6 | **0.107** | 0.103 | **0.893** | 47.8% | 0.02 |
| **`sigreg_sadl`（SIGReg + SADL）** | **49.7 (3.65×)** | **0.991 (9.3×)** | **0.742 (7.2×)** | **0.010** | 49.7% | **0.15 (7.5×)** |
| **`vicreg_sadl`（VICReg + SADL）** | **38.9** | **0.964** | **0.574** | **0.038** | **51.4%** | **0.18 (9.0×)** |

> 在 `sigreg_only` 下，投影端 $Z$ 看似健康（`q=0.594`），但编码器 $H$ 有 **89.3% 能量塌缩到了共享均值上**（样本平均余弦高达 `0.893`）；加入零额外参数的 SADL 后立刻恢复高秩。

![Collapse Dynamics](outputs/collapse_dynamics.svg)

### 实验 2：跨模态互学对比（冻结原始视觉编码器 $H_V$ 线性探针，均开启 SADL）

| 训练范式 | Shape | Color | Rel-LR | Quadrant | Motion | **Mean Probe** | **Pos R²** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vision_only`（纯视觉时序 JEPA） | 35.4% | 97.0% | 69.7% | 73.3% | 23.6% | 59.8% | 0.48 |
| **`multimodal`（视觉↔文本↔雷达互学）** | **41.5% (+6.1%)** | **99.2% (+2.2%)** | **96.9% (+27.2%)** | **89.5% (+16.2%)** | **25.5% (+1.9%)** | **70.5% (+10.7%)** | **0.94 (1.96×)** |

> **实测踩坑复盘**：最初未给传感器加模态内时序预测，传感器直接将输入高斯噪声编码进 60 维隐空间以满足 `SIGReg`（跨模态 `latent R² = -0.018`），反而向视觉注入噪声梯度；补齐各模态的模态内去噪预测（视觉/雷达做 $t+a \to t+1$，文本做同义改写双视角）后，6 个跨模态方向全部打通，视觉坐标 $R^2$ 翻倍至 `0.94`，文本编码器也学出了 `Pos R² = 0.40`。

### 实验 3：小规模 Scaling 稳定性（`495k → 2.16M → 5.91M`）

| 规模 | 参数量 | `Rank(H_V)` | `Var/E(H_V)` | 视觉探针均值 | `Pos R²` | `V→Sensor R@5` | `V→Text R@5` | 世界预测 `V_t+a→V_{t+1} R@5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `small` | 495k | 50.2 / 64 | 0.989 | 69.2% | 0.92 | 57.2% | 8.8% | 97.3% |
| `medium` | 2.16M | 99.9 / 128 | 0.993 | 70.5% | 0.94 | 31.6% | 27.1% | 96.9% |
| `large` | 5.91M | **143.0 / 192** | **0.995** | **72.0%** | **0.95** | 56.1% | 20.7% | **97.1%** |

![Multimodal and Scaling](outputs/multimodal_and_scaling.svg)

---

## 快速复现

```bash
git clone https://github.com/mingyangbj/tiny-mm-jepa.git
cd tiny-mm-jepa
pip install -r requirements.txt

# 1. 运行 6 项 SADL 数学性质与模型单元测试（约 2 秒）
python3 tests/test_sadl_and_model.py

# 2. 训练单个多模态 JEPA + SADL 模型（约 1~2 分钟，自动使用 MPS / CUDA / CPU）
python3 scripts/train.py --scale medium --epochs 18 --batch-size 64

# 3. 复现全部 3 组对比实验并重新生成 JSON + SVG 图表（约 10 分钟）
python3 scripts/run_experiments.py --epochs-collapse 12 --epochs-main 18
```

---

## 目录结构

```text
tiny-mm-jepa/
├── LICENSE                        # MIT License
├── NOTICE.md                      # 对 zju3dv/SADL 与 JEPA 原作者的致谢与声明
├── README.md
├── pyproject.toml
├── requirements.txt
├── src/mm_jepa/
│   ├── regularizers.py            # SIGReg、VICRegDemand、SADLRegularizer
│   ├── data.py                    # 三模态 2D 物理场景合成数据集
│   ├── encoders.py                # Vision / Text / Sensor 编码器与 BNProjector
│   ├── predictor.py               # 统一 AdaLN-Zero 条件隐空间预测器
│   ├── model.py                   # MultimodalJEPA 主模型
│   ├── metrics.py                 # 有效秩、中心化能量、线性探针与隐空间检索
│   └── visualize.py               # 纯 Python SVG 图表生成器
├── scripts/
│   ├── train.py                   # 单配置训练与评估 CLI
│   ├── run_experiments.py         # 三组消融与 Scaling 实验一键脚本
│   └── make_demo_video.py         # 实测演示短视频渲染脚本
├── tests/
│   └── test_sadl_and_model.py     # SADL 数学性质与前向/反向测试
└── outputs/
    ├── experiment_results.json    # 实测完整指标
    ├── collapse_dynamics.svg      # 坍塌对比曲线图
    ├── multimodal_and_scaling.svg # 跨模态互学与 Scaling 对比图
    └── video_script.md            # 演示视频分镜与口播稿
```

## 参考与致谢

- Junhan Sun et al., [*SADL: On the Demand-Supply Geometry of Representation Collapse*](https://arxiv.org/abs/2611.21596), [github.com/zju3dv/SADL](https://github.com/zju3dv/SADL)
- Yann LeCun, *A Path Towards Autonomous Machine Intelligence* (2022)
