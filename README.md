# GenerativeH

[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=github-actions&logoColor=white)](.github/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![JAX + Equinox](https://img.shields.io/badge/JAX-Equinox_%2B_e3nn--jax-9C27B0)](https://github.com/patrick-kidger/equinox)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](pyproject.toml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/i-m-leo/GenerativeH/blob/main/notebooks/GenerativeH_Colab_GPU_Train.ipynb)

> [!NOTE]
> **100% AI 自动开发说明**：本项目完全由 AI 从零人类代码自动开发完成（仓库中没有任何一行人类手写代码），基于开发者的领域知识、现有学术论文与开源项目构建，主要目的是验证神经网络架构想法与提升模型效率。

**GenerativeH**（*Generative Construction of First-Principles Hamiltonians*）是一个面向**三维周期性晶体体系**的现代化开源机器学习密度泛函理论（DFT）哈密顿量框架。项目融合了 [**EquiformerV3**](https://github.com/atomicarchitects/equiformer_v3)（`arXiv:2604.09130`）的局部坐标 $SO(2)$ 降维算子、跨阶次合并归一化（Merged LayerNorm）、平滑多项式截断注意力及球面网格激活技术，与 [**DeepH-2**](https://arxiv.org/abs/2401.17015) 的节点-边双流局部坐标等变 Transformer（ELCT）及 [**DeepH-E3**](https://github.com/Xiaoxun-Gong/DeepH-E3) 的 Wigner-Eckart 轨道张量重构架构。

## 核心特性

1. **严格的满群 $O(3) = SO(3) \times \{I, -I\}$ 局部坐标 $O(2)$ 等变性**：
   - 通过引入键轴稳定子群 $O(2) = SO(2) \rtimes \{I, M_{y'}\}$ 下的镜面约化宇称 $\sigma = p(-1)^l \in \{+1, -1\}$，将 $SO(2)$ 实部对角权重路由至保宇称通道（$\sigma \to \sigma$）、虚部反对称权重路由至翻宇称通道（$\sigma \to -\sigma$）。
   - 在保持 $O(L_{\max}^2)$ 局部坐标线性复杂度的同时，自然生成 $p\text{-}p, p\text{-}d, d\text{-}d$ 轨道块必需的赝矢量与赝张量不可约表示（`0o, 1e, 2o, 3e, 4o`），实现双精度 `< 1e-12` 的三维任意旋转与空间反演机器精度等变性。
2. **无万向节死锁的多项式 Clebsch-Gordan Wigner-$D$ 递推**：
   - 摒弃欧拉角 `arctan2/arccos` 分解，直接由 $D^{(1)}(R)$ 经等距 Clebsch-Gordan 张量多项式递推生成任意高阶 Wigner-$D$ 矩阵，无极点梯度奇异性且大幅缩短 XLA/JIT 编译耗时。
3. **双模式可切换等变激活函数（`strict` 与 `s2`）**：
   - `activation_mode="strict"`（默认）：基于高阶不变量内积门控的代数严格等变 SwiGLU，严密保护高对称 $\mathbf{k}$ 点能带简并（如石墨烯 $K$ 点狄拉克锥零带隙简并）。
   - `activation_mode="s2"`：EquiformerV3 风格球面高斯求积网格 `SwiGLU-S²`（采用偶数方位角中心对称网格 $\mathcal{G} = -\mathcal{G}$，严格保持空间反演宇称）。
4. **预留完整的自旋轨道耦合（SOC）与时间反演对称性接口**：
   - 内置 `TimeReversalIrreps` $(l, p, t)$ 与 $SU(2) \times O(3) \times \{I, \mathcal{T}\}$ 旋量分解算子 `SpinorSOCConverter`，支持复数 $2N_{\text{orb}} \times 2N_{\text{orb}}$ SOC 哈密顿量重构及时间反演不变性 $\mathcal{T} H \mathcal{T}^{-1} = H$。
5. **原生 ABACUS 3.10LTS 与 DeepH HDF5 接口 + GPU `float32/float64` 混合精度**：
   - 原生解析 [**ABACUS**](https://github.com/deepmodeling/abacus-develop) `running_scf.log` 与 `data-HR/SR-sparse_SPIN*.csr`（自动完成奇偶磁量子数重排、`(-1)^m` Condon-Shortley 相位对齐及 Ry $\to$ eV 转换）。
   - 支持在 NVIDIA T4 / L4 / RTX / A100 GPU 上使用 `--dtype float32` 高速训练，并在 Bloch 广义本征方程 $H(\mathbf{k}) v_{n\mathbf{k}} = \varepsilon_{n\mathbf{k}} S(\mathbf{k}) v_{n\mathbf{k}}$ 求解阶段自动提升至 `complex128` 双精度。

## 仓库目录结构

```text
GenerativeH/
├── pyproject.toml                         # PEP 621 现代打包、依赖、Ruff 与 Pytest 配置
├── .github/workflows/ci.yml               # GitHub Actions 自动化代码检查与单元测试流水线
├── data/graphene_abacus_16/               # 真实 ABACUS v3.10.1 周期性单层石墨烯 16 构型基准数据集 (2s2p1d)
├── docs/
│   ├── architecture.md                    # 数学原理、局部坐标 O(2) 推导、SOC 接口与语言框架选型对比
│   └── abacus_and_dft_ecosystem.md        # ABACUS 实球谐约定、Bloch 能带求解与开源原子基 DFT 软件横向评估
├── notebooks/
│   └── GenerativeH_Colab_GPU_Train.ipynb  # Google Colab 一键 GPU 训练与石墨烯狄拉克锥能带绘图 Notebook
├── examples/
│   └── train_graphene_abacus.py           # 端到端命令行训练与能带验证脚本
├── src/generative_h/
│   ├── symmetry.py                        # 物理实球谐对齐、多项式 Wigner-D、ABACUS 基组变换与 SOC 旋量算子
│   ├── graph.py                           # 周期晶体多重图、共轭晶格边 (-R, j, i) 配对与 JAX 静态桶填充
│   ├── so2_ops.py                         # 键对齐局部标架、满 O(3) 宇称 O2Linear 与全局通道混合层
│   ├── norm.py                            # EquiformerV3 跨阶次合并等变归一化 EquivariantMergeLayerNorm
│   ├── activation.py                      # 平滑多项式截断包络、Bessel 径向基与 strict / SwiGLU-S² 双激活
│   ├── elct.py                            # DeepH-2 节点多头平滑截断注意力 + O(|E|) 局部坐标边更新模块
│   ├── heads.py                           # Wigner-Eckart CG 轨道张量重构、精确厄米化与复数 SOC 输出头
│   ├── model.py                           # GenerativeHModel 顶层 Equinox 模型与 GenerativeHConfig
│   ├── train.py                           # 单次 JIT 编译 Optax AdamW 训练引擎与 L=0 迹解析初始化
│   ├── cli.py                             # 命令行训练、评估与能带可视化入口
│   ├── io/abacus.py                       # ABACUS CSR/log 原生解析器与 DeepH HDF5 双向读写
│   └── physics/band.py                    # 周期 Bloch 傅里叶变换、可微 Cholesky 广义本征求解与双面板出图
└── tests/                                 # 10 项核心物理对称性与工程契约单元测试套件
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
# GPU 推荐使用 float32 训练（能带对角化自动提升至 complex128）
generative-h-train \
  --dataset-dir data/graphene_abacus_16 \
  --dtype float32 \
  --activation-mode strict \
  --epochs 400 \
  --output-dir outputs/graphene_strict

# 切换为 EquiformerV3 球面网格激活模式 SwiGLU-S² 进行对比实验
generative-h-train \
  --dataset-dir data/graphene_abacus_16 \
  --dtype float32 \
  --activation-mode s2 \
  --epochs 400 \
  --output-dir outputs/graphene_s2
```

## 致谢与核心参考文献

- **EquiformerV3**: Y.-L. Liao et al., *EquiformerV3: Scaling Up Equivariant Networks for Atomic Systems* ([arXiv:2604.09130](https://arxiv.org/abs/2604.09130), [GitHub](https://github.com/atomicarchitects/equiformer_v3))
- **DeepH-2**: Y. Wang, H. Li, Z. Tang et al., *Universal Materials Model of Deep-Learning Density Functional Theory Hamiltonian* ([arXiv:2401.17015](https://arxiv.org/abs/2401.17015))
- **DeepH-E3 / xDeepH**: X. Gong, H. Li et al., *General framework for E(3)-equivariant neural network representation of density functional theory Hamiltonian*, *Nat. Commun.* **14**, 2848 (2023) ([GitHub](https://github.com/Xiaoxun-Gong/DeepH-E3))
- **ABACUS**: M. Chen, G.-C. Guo, L. He / DeepModeling Community ([GitHub](https://github.com/deepmodeling/abacus-develop))
