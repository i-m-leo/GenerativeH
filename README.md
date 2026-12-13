# 动手学教程（Dive into GenerativeH）

> [!NOTE]
> **100% AI 自动开发说明**：本项目完全由 AI 从零人类代码自动开发完成（仓库中没有任何一行人类手写代码），基于开发者的领域知识、现有学术论文与开源项目构建，主要目的是验证神经网络架构想法与提升模型效率。
>
> 本项目并非严肃的科研项目，而是一个兴趣驱动的实验性项目，旨在进行技术探索并促进开源计算软件的发展，非常欢迎大家参与贡献与讨论。尽管如此，开发组仍在持续进行严格测试以保障软件可靠性，相关 benchmark 也在逐步推进中。

本项目是一套兴趣驱动的课程项目，如果你想从零系统了解等变神经网络与第一性原理哈密顿量预测，推荐阅读仓库 [`notebooks/tutorials/`](notebooks/tutorials/README.md) 下的 **6 章主线预执行交互式教程 + 3 篇进阶深潜 DLC**（只需基础神经网络与矩阵乘法知识，配有极简图解与实测代码）：

- **第 1 章**：数值原子轨道基（NAO，`2s2p1d`）与 Kohn-Sham 哈密顿量、图神经网络消息传递与周期晶体多重图
- **第 2 章**：群论直觉、$SO(3)$ 与 $O(3)$ 镜面反演、球谐函数与 **3D Tetris 手性对映体实测**
- **第 3 章**：局部 $O(2)$ 标架降维、$J$-基吸收单次实矩阵乘法、零填充 `IrrepTuple`、等变 LayerNorm 与非线性激活
- **第 4 章**：经典 Transformer / QKV 自注意力、从 `GAT` 到 `GATv2` / 局部 $O(2)$ 动态图注意力、FFN（`SwiGLU` / 双流等变 FFN）原理、双流 `ELCTBlock` 与 Wigner-Eckart 输出头
- **第 5 章**：自旋轨道耦合（SOC）、Kramers 与磁性时间反演，以及 **3D Tetris 8 项哈密顿量全对称性实测**
- **第 6 章（源码导读扩展）**：对照下方模型架构图 `(a)`–`(e)` 五个子面板，逐框拆解 `src/generative_h/` 真实源码与中间张量流向
- **进阶扩展专题（[`notebooks/tutorials/dlc/`](notebooks/tutorials/dlc/)）**：
  - **DLC 1**：详解数值原子轨道（NAO 球贝塞尔限制、双 $\zeta$ 呼吸与极化基、Slater-Koster vs 多体自洽势、Hellmann-Feynman 自动微分）
  - **DLC 2**：群论与等变表示论知识大全（李代数 $\mathfrak{so}(3)$、Schur 引理群平均、子群限制 $O(3)\downarrow O(2)$ $J$-基证明、旋量 $SU(2)$ 与 Kramers 定理）
  - **DLC 3**：Transformer 与几何 GNN 必要数学知识（Softmax 雅可比谱分析、SwiGLU 双线性展开与 Pre-LN 梯度定理、图拉普拉斯过平滑、几何 WL 层级与 $C^2$ 截断包络）

## GenerativeH

[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=github-actions&logoColor=white)](.github/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![JAX + Equinox](https://img.shields.io/badge/JAX-Equinox_%2B_e3nn--jax-9C27B0)](https://github.com/patrick-kidger/equinox)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](pyproject.toml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/i-m-leo/GenerativeH/blob/main/notebooks/GenerativeH_Colab_GPU_Train.ipynb)


## 模型架构

![GenerativeH Architecture](fig/generative_h_architecture.png)



## 仓库目录结构

```text
GenerativeH/
├── pyproject.toml                         # PEP 621 现代打包、依赖、Ruff 与 Pytest 配置
├── .github/workflows/ci.yml               # GitHub Actions 自动化代码检查与单元测试流水线
├── fig/
│   ├── generative_h_architecture.png      # GenerativeH 网络架构总览图
│   ├── bg_flagship_10bands_summary.png    # 旗舰模型 10 结构哈密顿量 / 能带误差汇总
│   ├── bg_flagship_10bands_grid.png       # 旗舰模型 10 结构 DFT vs. GenerativeH 能带对比拼图
│   ├── bg_baseline_vs_flagship.png        # 基线 vs. 旗舰零样本扭角外推对比
│   └── bg_unsupervised_dft_showcase.png   # 无监督可微 DFT 自洽收敛与零样本扭角莫尔能带展示
├── data/graphene_abacus_16/               # 真实 ABACUS v3.10.1 周期性单层石墨烯 16 构型基准数据集 (2s2p1d)
├── docs/
│   ├── architecture.md                    # 数学原理、局部坐标 O(2) 推导、SOC 接口与语言框架选型对比
│   └── abacus_and_dft_ecosystem.md        # ABACUS 实球谐约定、Bloch 能带求解与开源原子基 DFT 软件横向评估
├── notebooks/
│   ├── GenerativeH_Colab_GPU_Train.ipynb  # Google Colab 一键 GPU 训练与石墨烯狄拉克锥能带绘图 Notebook
│   └── tutorials/                         # 6 章《动手学 GenerativeH》主线教程 + 3 篇进阶 DLC 专题
├── examples/
│   └── train_graphene_abacus.py           # 端到端命令行训练与能带验证脚本
├── src/generative_h/
│   ├── symmetry.py                        # 物理实球谐对齐、多项式 Wigner-D、ABACUS 基组变换与 SOC 旋量算子
│   ├── graph.py                           # 周期晶体多重图、共轭晶格边 (-R, j, i) 配对与 JAX 静态桶填充
│   ├── so2_ops.py                         # 键对齐局部标架、满 O(3) 宇称 O2Linear 与全局通道混合层
│   ├── norm.py                            # EquiformerV3 跨阶次合并等变归一化 EquivariantMergeLayerNorm
│   ├── activation.py                      # 平滑多项式截断包络、Bessel 径向基与 strict / SwiGLU-S² 双激活
│   ├── elct.py                            # 局部坐标多头平滑截断注意力 + O(|E|) 边更新模块
│   ├── heads.py                           # Wigner-Eckart CG 轨道张量重构、精确厄米化与复数 SOC 输出头
│   ├── model.py                           # GenerativeHModel 顶层 Equinox 模型与 GenerativeHConfig
│   ├── train.py                           # 单次 JIT 编译 Optax AdamW 训练引擎与 L=0 迹解析初始化
│   ├── cli.py                             # 命令行训练、评估与能带可视化入口
│   ├── io/abacus.py                       # ABACUS CSR/log 原生解析器与 DeepH HDF5 双向读写
│   └── physics/band.py                    # 周期 Bloch 傅里叶变换、可微 Cholesky 广义本征求解与双面板出图
└── tests/                                 # 核心物理对称性与工程契约单元测试套件
```

## 快速开始

### 1. 本地或 GPU 服务器安装

```bash
git clone https://github.com/i-m-leo/GenerativeH.git
cd GenerativeH

# CPU 开发与测试环境
pip install -e ".[dev]"

# NVIDIA CUDA 12 GPU 环境（Linux 服务器 / WSL2）
pip install -U "jax[cuda12]"
pip install -e ".[dev]"
```

### 2. 运行代码规范检查与物理对称性单元测试

```bash
ruff check src tests examples
pytest
```

### 3. 在 Google Colab 调用免费 / Pro GPU 训练

可直接点击下方按钮或访问链接，一键在 Google Colab（T4 / L4 / A100 GPU）中打开并运行训练 Notebook：

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/i-m-leo/GenerativeH/blob/main/notebooks/GenerativeH_Colab_GPU_Train.ipynb)

<https://colab.research.google.com/github/i-m-leo/GenerativeH/blob/main/notebooks/GenerativeH_Colab_GPU_Train.ipynb>

或者直接在 [Google Colab](https://colab.research.google.com/) 中上传 `notebooks/GenerativeH_Colab_GPU_Train.ipynb`，将运行时切换为 **GPU** 后按顺序执行单元格，完成首次 XLA 编译后即可快速完成周期性石墨烯（`2s2p1d` 13 轨道/原子）训练与 $\Gamma - M - K - \Gamma$ 狄拉克锥能带验证。

### 4. 命令行端到端训练与能带出图

```bash
# 默认使用 float64 双精度训练（严密保护高对称 k 点能带简并，如石墨烯 K 点狄拉克锥）
generative-h-train \
  --dataset-dir data/graphene_abacus_16 \
  --dtype float64 \
  --activation-mode strict \
  --epochs 400 \
  --output-dir outputs/graphene_strict

# 切换为 EquiformerV3 球面网格激活模式 SwiGLU-S² 进行对比实验
generative-h-train \
  --dataset-dir data/graphene_abacus_16 \
  --dtype float64 \
  --activation-mode s2 \
  --epochs 400 \
  --output-dir outputs/graphene_s2
```

## 致谢与核心参考文献

- **EquiformerV3**: Y.-L. Liao et al., *EquiformerV3: Scaling Up Equivariant Networks for Atomic Systems*, [arXiv:2604.09130](https://arxiv.org/abs/2604.09130) ([GitHub](https://github.com/atomicarchitects/equiformer_v3)).
- **Local $O(2)$ Frames**: Z. Xu and W. Xie, *Through the Looking-Glass: Efficient Parity-Complete Learning via Local $O(2)$ Frames*, [arXiv:2608.16592](https://arxiv.org/abs/2608.16592).
- **DeepH-2**: Y. Wang, H. Li, Z. Tang, H. Tao, Y. Wang, Z. Yuan, Z. Chen, W. Duan, and Y. Xu, *DeepH-2: Enhancing deep-learning electronic structure via an equivariant local-coordinate transformer* (*Universal Hamiltonian learning with rotational and basis equivariance*), [arXiv:2401.17015](https://arxiv.org/abs/2401.17015) (2024).
- **DeepH-E3**: X. Gong, H. Li, N. Zou, R. Xu, W. Duan, and Y. Xu, *General framework for E(3)-equivariant neural network representation of density functional theory Hamiltonian*, *Nat. Commun.* **14**, 2848 (2023), [DOI: 10.1038/s41467-023-38468-8](https://doi.org/10.1038/s41467-023-38468-8), [arXiv:2210.13955](https://arxiv.org/abs/2210.13955) ([GitHub](https://github.com/Xiaoxun-Gong/DeepH-E3)).
- **xDeepH**: H. Li, Z. Tang, X. Gong, N. Zou, W. Duan, and Y. Xu, *Deep-learning electronic-structure calculation of magnetic superstructures*, *Nat. Comput. Sci.* **3**, 321–327 (2023), [DOI: 10.1038/s43588-023-00424-3](https://doi.org/10.1038/s43588-023-00424-3), [arXiv:2211.10604](https://arxiv.org/abs/2211.10604) ([GitHub](https://github.com/mzjb/xDeepH)).
- **ABACUS**:
  - M. Chen, G.-C. Guo, and L. He, *Systematically improvable optimized atomic basis sets for ab initio calculations*, *J. Phys.: Condens. Matter* **22**, 445501 (2010), [DOI: 10.1088/0953-8984/22/44/445501](https://doi.org/10.1088/0953-8984/22/44/445501).
  - P. Li, X. Liu, M. Chen, P. Lin, X. Ren, L. Lin, C. Yang, and L. He, *Large-scale ab initio simulations based on systematically improvable atomic basis*, *Comput. Mater. Sci.* **112**, 503–517 (2016), [DOI: 10.1016/j.commatsci.2015.07.004](https://doi.org/10.1016/j.commatsci.2015.07.004) ([GitHub](https://github.com/deepmodeling/abacus-develop)).

## 测试

双层石墨烯与零样本扭角双层石墨烯（TBG）基准测试。数据集来自 Zenodo（[DOI: 10.5281/zenodo.7553640](https://doi.org/10.5281/zenodo.7553640)，OpenMX `C6.0-s2p2d1` 基组）：模型**只在非扭角双层石墨烯上训练**（180 训练 / 60 验证 / 60 测试），再零样本外推到 9 个从未见过的扭角超胞（28–1,084 原子）。所有训练均为 `float64`，单卡 NVIDIA H100 80GB。

| 模型 | 配置 | 参数量 / 训练用时 | 测试集 (60) H MAE | `bg_20_5` 前沿 8 能带 MAE | 零样本 `t-4-3`（148 原子） | 零样本 `t-7-6`（508 原子） | 零样本 `t-10-9`（1,084 原子） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 基线¹ | Uniform `c=36`，3 层，300 epoch | 13.9M / 1h56m | 0.2572 meV | 2.83 meV | 0.2766 meV（能带 1.62 meV） | 0.2608 meV | 0.2594 meV（能带 1.70 meV） |
| 高配¹ | Uniform `c=64`，4 层，600 epoch | 58.4M / ~8h | **0.0665 meV** | 1.10 meV | **0.1173 meV**（能带 1.25 meV） | **0.0888 meV** | —（单卡显存不足） |
| **旗舰** | 可变通道 `(128,64,32,16,8)`，6 层，600 epoch | 34.4M / **4h03m** | 0.0674 meV | **0.64 meV** | 0.1356 meV（能带 **1.15 meV**） | 0.1134 meV | **0.1117 meV**（能带 **1.02 meV**） |

> [!NOTE]
> ¹ 基线与高配是 GenerativeH 1.0 的结果（统一通道宽度、带零填充的稠密张量布局）。当前版本已大幅优化：可变通道 eSCN（`--channels-by-l`）配合真正无零填充的逐阶 `IrrepTuple` 内核后，单 epoch 训练提速约 3 倍，1,084 原子超胞单卡推理不再爆显存（稳态单次前向约 0.5 s）。

**旗舰模型 10 个结构的哈密顿量与能带误差汇总：**

![Flagship 10-structure summary](fig/bg_flagship_10bands_summary.png)

**旗舰模型 10 个结构的 DFT vs. GenerativeH 能带对比：**

![Flagship 10-structure band comparison](fig/bg_flagship_10bands_grid.png)

**零样本扭角外推：基线 vs. 旗舰（哈密顿量 MAE 随超胞原子数变化）：**

![Baseline vs. Flagship](fig/bg_baseline_vs_flagship.png)

### 非监督学习案例：无标签可微 Kohn-Sham DFT 自洽训练（双层 / 扭转双层石墨烯）

完全不依赖任何预计算 DFT 哈密顿量标签（`.h5`），仅输入 180 个 64 原子非扭角双层石墨烯 MD 几何构型，通过纯 JAX 块级实时（OTF）数值原子轨道可微 Kohn-Sham DFT 引擎（ABACUS `C 2s2p1d` + ONCV PBE，`140 Ry`，`3×3×1` k 网格，`float64 / complex128`）从零自洽训练 40 epoch（可变通道 `(64,32,16,8,4)`、4 层，单卡 NVIDIA H100 用时 **1h48m**、峰值显存 **10.1 GB**），并在同基组完全收敛 SCF 参考下评估 60 个独立测试构型与 6 个零样本扭角莫尔超胞（28–508 原子）：

| 评估集 / 对比方法 | H MAE（meV） | 单步 SCF 残差（meV） | 前沿 8 能带 MAE（meV） | 总能误差 `\|ΔE\|`（meV/atom） | 电子密度相对 L2 | 零样本构型说明 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| 测试集 (60) 原子叠加基线 $H_{\mathrm{KS}}[\rho^{(0)}]$ | 9.149 | 15.269 | 28.524 | 65.366 | 2.492% | 64 原子非扭角 MD |
| **测试集 (60) 无监督模型 (`v6`, ep 40)** | **0.751** | **0.979** | **3.114** | **1.826** | **0.107%** | 64 原子非扭角 MD（0 鬼态） |
| **零样本 `t-4-3`（148 原子，$\theta=9.43^\circ$）** | **0.439** | **0.512** | **1.140**（基线 10.74） | **0.766** | **0.042%** | 纯几何零样本外推（0 鬼态） |
| **零样本 `t-7-6`（508 原子，$\theta=5.09^\circ$）** | **0.428** | **0.479** | **1.044**（基线 9.84） | **0.750** | **0.040%** | 纯几何零样本外推（0 鬼态） |

**左：180 构型无监督 SCF 残差收敛曲线（ep 40 降至 `0.893 meV`）；中、右：零样本扭角双层石墨烯 `twisted_t-4-3`（148 原子）与 `twisted_t-7-6`（508 原子）莫尔能带对比：**

![Unsupervised DFT SCF convergence and zero-shot twisted bilayer graphene bands](fig/bg_unsupervised_dft_showcase.png)

## 自动微分声子动力学与移动 NAO 基电声耦合（`feat/phonon-epc`）

面向**全元素周期表（`Z = 1..118`）**、多元素异构基组、非线性芯修正（`NLCC`）与自旋轨道耦合（`SOC`），提供从**可微 Kohn-Sham DFT** 或**训练好的 `GenerativeHModel` 机器学习哈密顿量**直接计算力常数矩阵、声子谱及 EPW 级电声耦合（无需 Wannier90 局域化）的完整闭环：

- **纯 JAX 二阶光滑（$C^2$）坐标自动微分引擎（`generative_h.dft.ad_forces`）**：
  - 任意角动量（$s,p,d,f,g,\dots$）无奇点正则实心球谐函数 $\mathcal{R}_{lm}(\mathbf{r}) = r^l Y_{lm}(\hat{\mathbf{r}})$ 与约化径向三次样条，原点 $\mathbf{r}=\mathbf{0}$ 处梯度与 Hessian 精确无 `NaN`；仅需 3 次向量化 `jax.jvp` 即可获得全图重叠对梯度 $\partial S / \partial \mathbf{d}$。
  - **三种力常数与 $\partial H / \partial \mathbf{R}$ 求解模式**（均利用平移对称性仅对中心原胞 $3 N_{\mathrm{prim}}$ 个自由度做前向 JVP）：
    1. `dft_ad`：**无矩阵（Matrix-Free）解析 JAX-DFPT**（JVP + GMRES 求解介电线性响应 $(I - \mathcal{J}_H \mathcal{F}_{\mathrm{Fock}})\dot{H}^* = \partial_{\mathbf{R}}\mathcal{F}_{\mathrm{Fock}}\dot{\mathbf{R}}$ 与精确 Hellmann-Feynman + Pulay 力导数）；
    2. `ml_variational`：**免 SCF 机器学习变分 Kohn-Sham 力常数**（将 $H_\theta(\mathbf{R})$ 代入可微 Kohn-Sham 泛函并含 Harris-Foulkes 残差修正做前向/反向自动微分）；
    3. `ml_hybrid`：**无实空间网格超胞 JVP 提取 $\partial H_\theta / \partial \mathbf{R}$**，可与外部基础机器学习势（MLIP）或 Phonopy `FORCE_CONSTANTS` 无缝耦合。
- **超胞晶格动力学与量子热力学（`generative_h.physics.phonon`）**：
  - Wigner-Seitz 最小像多重度权重、声学求和规则（ASR）、3D Gonze-Charlier 与 2D Sohier 极性材料 LO-TO 非解析偶极修正（NAC）、解析声子群速度 $\mathbf{v}_{\mathbf{q}\nu}$、**声子角动量 / 手性** $\mathbf{s}_{\mathbf{q}\nu}$、原子参与率（APR）、元素分波态密度（PDOS）、零点能 $E_{\mathrm{ZPE}}$、谐振自由能/热容 $C_V(T)$、各向异性 Debye-Waller 热位移张量及 Phonopy `FORCE_CONSTANTS` 双向导入导出。
- **移动非正交原子轨道（Moving-NAO）电声耦合与输运/超导（`generative_h.physics.epc`）**：
  - 完整包含非对称 bra/ket **Pulay 重叠导数项**（$+\varepsilon_{n\mathbf{k}} P_\kappa \mathbf{D}^{(S)}(\mathbf{k}) - \varepsilon_{m,\mathbf{k}+\mathbf{q}} \mathbf{D}^{(S)}(\mathbf{k}+\mathbf{q}) P_\kappa$）、EPW 对称键中点三中心 Wigner-Seitz 展开（严格保持全布里渊区 $g^*_{mn\nu}(\mathbf{k},\mathbf{q}) = g_{nm\nu}(\mathbf{k}+\mathbf{q},-\mathbf{q})$）以及 3D Verdi-Giustino / 2D Sohier 长程极性 Fröhlich 电声耦合。
  - 支持声子线宽 $\Gamma_{\mathbf{q}\nu}$、Eliashberg 谱函数 $\alpha^2 F(\omega)$、电声耦合常数 $\lambda$、McMillan-Allen-Dynes 超导临界温度 $T_c(\mu^*)$（含同位素效应）、动态 Fan-Migdal 电子自能 $\Sigma_{n\mathbf{k}}(\omega, T)$ 与准粒子权重 $Z_{n\mathbf{k}}$，以及非正交重叠速度修正下的 **SERTA / MRTA 玻尔兹曼本征载流子迁移率 $\mu_{\alpha\beta}(T)$**。

```bash
python examples/run_phonon_and_epc.py --mode dft_ad --supercell 2 2 1 --output-dir outputs/phonon_epc_demo
```
