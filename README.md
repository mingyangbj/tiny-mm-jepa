# tiny-mm-jepa

一个轻量、可复现的 **多模态 JEPA + SADL 基本原理验证原型**。

最近看到浙江大学孙俊涵同学（`@DavidSunok47`）关于 JEPA 的讨论很受启发。趁新论文尚未开源，先对照他**已经正式发表并开源的 SADL 防表征坍塌代码**（[zju3dv/SADL](https://github.com/zju3dv/SADL) / [arXiv:2611.21596](https://arxiv.org/abs/2611.21596)），用 PyTorch 从零复现了 SADL 与 SIGReg，并搭了一个玩具级三模态物理环境，对以下三个基础问题做了实测验证：

1. **防表征坍塌**：在带 `BatchNorm` 投影头、激进学习率的端到端 JEPA 中，仅靠投影端 `SIGReg` 是否真的会出现“隐藏均值坍塌”？加入零额外参数的 **SADL** 能否救活？
2. **多模态互学**：在无像素重建、无 Token 重建、无 EMA 目标编码器的纯隐空间预测下，视觉 / 文本 / 传感器三种互补模态能否彼此提升表征质量？
3. **小规模 Scaling**：在 `500k → 2.2M → 5.9M` 参数量扩展过程中，SADL 能否保持稳定不坍塌？

> **诚实说明**：本项目只是一个面向学习与原理验证的小规模合成实验（32×32 合成场景，最大 5.9M 参数），**并非**作者尚未公开的新论文《真正的智能》的实现，离真实世界大规模多模态智能也还差得很远。欢迎批评指正与技术交流，一切核心防坍塌思想归功于原作者团队（详见 [NOTICE.md](NOTICE.md)）。

---

## 核心复现与原型设计

### 1. 对照 `zju3dv/SADL` 复现的供需几何正则化

在带 `BatchNorm` 投影头的 JEPA 中，编码器输出 $H$ 容易退化为“共享均值占主导 + 极小样本波动”——`BatchNorm` 会静默减掉均值、把极小噪声拉回单位方差，使得仅约束投影输出 $Z$ 的 `SIGReg` / `VICReg` 误以为表征健康。

SADL 从 $Z$ 读取脱离梯度的**需求容量** $q$，度量编码器 $H$ 的**供给容量** $k$，仅在供不应求（$k < q$）时对编码器 $H$ 施加单侧约束：

$$q_{\mathrm{reg}} = \operatorname{clip}\!\left(1 - \frac{\mathcal{D}(Z)}{\mathcal{D}(0)},\, 0,\, 1\right), \quad q_{\mathrm{exc}} = C_{\mathrm{exc}}(\mathrm{sg}(Z)), \quad q = \sqrt{q_{\mathrm{reg}}\, q_{\mathrm{exc}}}$$

$$k_{\mathrm{exc}} = C_{\mathrm{exc}}(H), \quad k_{\mathrm{tr}} = C_{\mathrm{tr}}(H, \mathrm{sg}(Z)), \quad k = \min(k_{\mathrm{exc}}, k_{\mathrm{tr}})$$

$$\mathcal{S}(H, \mathrm{sg}(Z)) = \big[\log(q + \epsilon) - \log(k + \epsilon)\big]_+^2, \qquad \mathcal{L}_{\text{reg}} = \lambda_D\,\mathcal{D}(Z) + \lambda_S\,\mathcal{S}(H, \mathrm{sg}(Z))$$

- `src/mm_jepa/regularizers.py` 完整实现了 `SADLRegularizer`、`SIGReg` 与 `VICRegDemand`，并将 SPD 对数行列式改为数学等价的 Cholesky 形式，可在 Apple Silicon MPS、CUDA 和 CPU 上原生无回退运行。

### 2. 三模态互学 JEPA 实验环境

- **视觉（Vision）**：`3×32×32` 双物体 2D 物理场景，含随机背景条纹/噪声/局部遮挡，带动作 $a_t$ 驱动的 $t \to t+1$ 物理演化；
- **文本（Text）**：同义词替换 + 双语序模板 + 10% 随机掩码的双视角场景描述（不含精确坐标）；
- **传感器（Sensor）**：4 通道 1D 空间-运动学雷达阵列（含高斯噪声与 $t \to t+1$ 演化，不含颜色与形状）。

各模态先通过**模态内去噪预测**剥离各自私有噪声，再由统一的 **AdaLN-Zero 条件预测器** 执行全部 6 个有向跨模态隐空间预测（`V↔T↔A`）。

---

## 实测验证结果（Apple Silicon MPS）

### 实验 1：表征坍塌 vs. SADL（激进学习率 `lr=4.5e-3`，无 warmup）

| 配置 | 编码器有效秩 `Rank(H)` | 中心化能量占比 `Var/E(H)` | 供给容量 `k` | 平均余弦 `Cos(H)` | 视觉探针均值 | `Pos R²` |
|---|---:|---:|---:|---:|---:|---:|
| `vanilla`（无正则） | 3.1 | 0.438 | 0.051 | 0.560 | 39.4% | 0.00 |
| `sigreg_only`（仅投影端 SIGReg） | 13.6 | **0.107** | 0.103 | **0.893** | 47.8% | 0.02 |
| **`sigreg_sadl`（SIGReg + SADL）** | **49.7 (3.65×)** | **0.991 (9.3×)** | **0.742 (7.2×)** | **0.010** | 49.7% | **0.15 (7.5×)** |
| **`vicreg_sadl`（VICReg + SADL）** | **38.9** | **0.964** | **0.574** | **0.038** | **51.4%** | **0.18 (9.0×)** |

> 现象非常直观：`sigreg_only` 下投影端 $Z$ 看似正常（`q=0.594`），编码器 $H$ 却有 **89.3% 的能量塌缩到了共享均值上**（样本平均余弦高达 `0.893`）；加上零额外参数的 SADL 后立刻恢复高秩。

![Collapse Dynamics](outputs/collapse_dynamics.svg)

### 实验 2：跨模态互学对比（冻结视觉编码器 $H_V$ 线性探针，均开启 SIGReg + SADL）

| 训练范式 | Shape | Color | Rel-LR | Quadrant | Motion | **Mean Probe** | **Pos R²** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vision_only`（纯视觉时序 JEPA） | 35.4% | 97.0% | 69.7% | 73.3% | 23.6% | 59.8% | 0.48 |
| **`multimodal`（视觉↔文本↔传感器互学）** | **41.5% (+6.1%)** | **99.2% (+2.2%)** | **96.9% (+27.2%)** | **89.5% (+16.2%)** | **25.5% (+1.9%)** | **70.5% (+10.7%)** | **0.94 (1.96×)** |

> 实测踩坑心得：早期版本没给传感器加模态内时序预测，传感器直接把输入高斯噪声塞进了隐空间以满足 `SIGReg`（跨模态 `latent R² = -0.018`），反而拖累视觉；补上各模态自己的去噪/时序预测后，全部 6 个跨模态方向立刻对齐，视觉的连续坐标 $R^2$ 从 `0.48` 跃升至 `0.94`。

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
# 1. 运行 6 项 SADL 数学性质与模型单元测试
python3 tests/test_sadl_and_model.py

# 2. 训练单个多模态 JEPA + SADL 模型（自动使用 MPS / CUDA / CPU）
python3 scripts/train.py --scale medium --epochs 18 --batch-size 64

# 3. 复现全部 3 组对比实验并生成图表
python3 scripts/run_experiments.py --epochs-collapse 12 --epochs-main 18
```

## 项目结构

```text
.
├── LICENSE                        # MIT License
├── NOTICE.md                      # 对 zju3dv/SADL 与 JEPA 原作者的致谢与声明
├── pyproject.toml
├── src/mm_jepa/
│   ├── regularizers.py            # SIGReg、VICRegDemand、SADLRegularizer
│   ├── data.py                    # 三模态 2D 物理场景数据集
│   ├── encoders.py                # Vision / Text / Sensor 编码器与 BNProjector
│   ├── predictor.py               # 统一 AdaLN-Zero 条件隐空间预测器
│   ├── model.py                   # MultimodalJEPA 主模型
│   ├── metrics.py                 # 有效秩、中心化能量、线性探针与隐空间检索
│   └── visualize.py               # 纯 Python SVG 图表生成
├── scripts/
│   ├── train.py                   # 单配置训练入口
│   ├── run_experiments.py         # 三组对比实验一键脚本
│   └── make_demo_video.py         # 实测演示短视频生成脚本（Pillow + FFmpeg）
├── tests/
│   └── test_sadl_and_model.py     # SADL 数学性质与前向/反向测试
└── outputs/
    ├── experiment_results.json    # 实测完整指标
    ├── collapse_dynamics.svg      # 坍塌对比图
    └── multimodal_and_scaling.svg # 跨模态互学与 Scaling 对比图
```

## 参考与致谢

- Junhan Sun et al., [*SADL: On the Demand-Supply Geometry of Representation Collapse*](https://arxiv.org/abs/2611.21596), [github.com/zju3dv/SADL](https://github.com/zju3dv/SADL)
- Yann LeCun, *A Path Towards Autonomous Machine Intelligence* (2022)
