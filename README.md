# GenerativeH

[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=github-actions&logoColor=white)](.github/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![JAX + Equinox](https://img.shields.io/badge/JAX-Equinox_%2B_e3nn--jax-9C27B0)](https://github.com/patrick-kidger/equinox)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](pyproject.toml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/i-m-leo/GenerativeH/blob/main/notebooks/GenerativeH_Colab_GPU_Train.ipynb)

> [!NOTE]
> **100% AI 自动开发说明**：本项目完全由 AI 从零人类代码自动开发完成（仓库中没有任何一行人类手写代码），基于开发者的领域知识、现有学术论文与开源项目构建，主要目的是验证神经网络架构想法与提升模型效率。
>
> 本项目并非严肃的科研项目，而是一个兴趣驱动的实验性项目，旨在进行技术探索并促进开源计算软件的发展，非常欢迎大家参与贡献与讨论。尽管如此，开发组仍在持续进行严格测试以保障软件可靠性，相关 benchmark 也在逐步推进中。

**GenerativeH**（*Generative Construction of First-Principles Hamiltonians*）是一个面向**三维周期性非磁、磁性与强自旋轨道耦合（SOC）晶体体系**的现代化开源机器学习密度泛函理论（DFT）哈密顿量框架。项目有机融合了以下前沿架构的核心精华：

1. **局部 $O(2) \times \mathbb{Z}_2^{\mathcal{T}}$ 满宇称标架理论（EquivariantX / mTACE，[arXiv:2608.16592](https://arxiv.org/abs/2608.16592)）与零填充可变通道 eSCN（[arXiv:2302.03655](https://arxiv.org/abs/2302.03655)）**：通过将正交反射基变换 $J = \begin{pmatrix}0 & -1 \\ 1 & 0\end{pmatrix}$ 吸收进局部 Wigner-$D$ 旋转矩阵，使局部 $O(2)$ 线性层对每个 $m > 0$ 彻底退化为**单次稠密实矩阵乘法（Single Real GEMM）**，并采用按阶次零填充的 `IrrepTuple` 支持灵活通道分配（`channels_by_l`）；结合切比雪夫磁矩径向基与正则实心球谐函数 $\mathcal{R}^{(\ell)}(\mathbf{m}_i)$，彻底消除 $\mathbf{m}_i = \mathbf{0}$ 处的梯度奇点。
2. **EquiformerV3（[arXiv:2604.09130](https://arxiv.org/abs/2604.09130)）**：跨阶次合并等变归一化（`EquivariantMergeLayerNorm`）、平滑多项式截断包络与 `strict` / `SwiGLU-S²` 双非线性激活。
3. **DeepH-2（[arXiv:2401.17015](https://arxiv.org/abs/2401.17015)）**：节点-边双流局部坐标等变 Transformer（`ELCTBlock`），并通过 `jax.lax.scan` 纵向折叠多层编译图，配合多桶 `jax.vmap` 并行微批训练大幅缩短 XLA 编译与训练耗时。
4. **DeepH-E3（[arXiv:2210.13955](https://arxiv.org/abs/2210.13955)）**：自旋 $\frac{1}{2} \otimes \frac{1}{2}^* = 0e \oplus 1e$ 旋量 Wigner-Eckart 轨道张量重构与缓存化单次 GEMM Clebsch-Gordan 合成。
5. **xDeepH（[arXiv:2211.10604](https://arxiv.org/abs/2211.10604)）**：严格区分有 SOC 锁合对称群 $G_{\text{SOC}} = O(3)_{\text{space+spin}} \times \mathbb{Z}_2^{\mathcal{T}}$ 与无 SOC 自旋空间解耦群 $G_{\text{non-SOC}} = O(3)_{\text{space}} \times SO(3)_{\text{spin}} \times \mathbb{Z}_2^{\mathcal{T}}$（含配体近邻 Weiss 转移交换场与非共线自旋手性项）。

## 模型架构

![GenerativeH Architecture](fig/generative_h_architecture.png)

## 动手学教程（Dive into GenerativeH）

仓库 [`notebooks/tutorials/`](notebooks/tutorials/README.md) 提供了 **6 章从零开始的预执行交互式学习教程**（只需基础神经网络知识，涵盖数值原子轨道基与 Kohn-Sham 哈密顿量、图神经网络与周期多重图、群论与 **3D Tetris 手性测试**、局部 $O(2)$ 标架与零填充 `IrrepTuple`、等变 LayerNorm、Transformer / GATv2 / 局部 $O(2)$ 图注意力机制、Wigner-Eckart 轨道重构、SOC 与磁性 **8 项物理对称性实测**，以及对照架构图 `(a)`–`(e)` 逐行精读真实源码的扩展章）。

## 四象限物理对称性支持矩阵

| 物理体系模式 | 配置参数 | 严格对称群 | 主干扇区数 | 输出块类型与核心特性 |
| :--- | :--- | :--- | :--- | :--- |
| **无自旋非磁体系** (`nspin=1`) | `spinful_soc=False, magnetic=False` | $O(3)_{\text{space}} \times \mathbb{Z}_2^{\mathcal{T}}$ | 2 (`0ee, 0oe`) | 实对称 $(d_i, d_j)$ 块，严格空间旋转+反演等变 |
| **非磁强 SOC 体系** (`nspin=4`) | `spinful_soc=True, magnetic=False` | $O(3)_{\text{space+spin}} \times \mathbb{Z}_2^{\mathcal{T}}$ | 2 (`t = +1`) | 复厄米 $(2d_i, 2d_j)$ 块，代数保证 $\mathcal{T}H\mathcal{T}^{-1}=H$（Kramers 简并） |
| **无 SOC 共线/非共线磁性** (`nspin=2/4`) | `spinful_soc=False, magnetic=True` | $O(3)_{\text{space}} \times SO(3)_{\text{spin}} \times \mathbb{Z}_2^{\mathcal{T}}$ | 2 (`0ee` 交换不变量) | 独立自旋旋转 $SO(3)_{\text{spin}}$ 等变；共线 $m_z$ 自动退化为实块对角 $\text{diag}(H^\uparrow, H^\downarrow)$ |
| **强 SOC 共线/非共线磁性** (`nspin=4`) | `spinful_soc=True, magnetic=True` | $O(3)_{\text{space+spin}} \times \mathbb{Z}_2^{\mathcal{T}}$ | 4 (`0ee, 0oe, 0eo, 0oo`) | 完整描述磁晶各向异性、反常霍尔与 Dzyaloshinskii-Moriya 耦合，$\mathbf{m}\to\mathbf{0}$ 光滑退化至 Kramers 极限 |

## 仓库目录结构

```text
GenerativeH/
├── pyproject.toml                         # PEP 621 现代打包、依赖、Ruff 与 Pytest 配置
├── todo.md                                # 短期、中期与长期研发路线图
├── .github/workflows/ci.yml               # GitHub Actions 自动化代码检查与单元测试流水线
├── fig/
│   └── generative_h_architecture.png      # GenerativeH 网络架构总览图
├── data/graphene_abacus_16/               # 真实 ABACUS v3.10.1 周期性单层石墨烯 16 构型基准数据集 (2s2p1d)
├── docs/
│   ├── architecture.md                    # 局部 O(2)xZ2T J-基融合推导、四象限磁性/SOC架构与框架评估
│   └── abacus_and_dft_ecosystem.md        # ABACUS (nspin=1,2,4) / OpenMX 实球谐约定与 Bloch 能带求解
├── notebooks/
│   ├── GenerativeH_Colab_GPU_Train.ipynb  # Google Colab 一键 GPU 训练与石墨烯狄拉克锥能带绘图 Notebook
│   └── tutorials/                         # 6 章《动手学 GenerativeH》预执行交互式教程与架构图源码导读
├── examples/
│   └── train_graphene_abacus.py           # 端到端命令行训练与能带验证脚本
├── src/generative_h/
│   ├── symmetry.py                        # 物理实球谐对齐、多项式 Wigner-D、ABACUS/OpenMX 变换与旋量算子
│   ├── graph.py                           # 周期晶体多重图（含原子磁矩）、共轭边配对与 JAX 静态桶填充
│   ├── magnetic.py                        # 切比雪夫磁矩径向基、正则实心球谐与无 SOC 自旋交换不变量注入器
│   ├── so2_ops.py                         # J-基吸收局部标架、零填充 IrrepTuple 可变通道 O(2)xZ2T 线性层
│   ├── norm.py                            # 2/4 扇区跨阶次合并等变归一化 EquivariantMergeLayerNorm
│   ├── activation.py                      # 满阶局部 m=0 奇偶门控、XOR 双线性宇称积与 strict / SwiGLU-S² 激活
│   ├── elct.py                            # 局部坐标多头平滑截断注意力 + O(|E|) 边更新模块
│   ├── heads.py                           # 单次 GEMM 缓存 CG 合成、异质多元素打包与四象限磁性/SOC输出头
│   ├── model.py                           # jax.lax.scan 纵向折叠 GenerativeHModel 顶层模型
│   ├── train.py                           # 分桶 jax.vmap 并行微批 Optax 训练引擎与自旋迹解析初始化
│   ├── cli.py                             # 支持 nspin=1/2/4 自动识别与迁移学习的命令行训练入口
│   ├── io/abacus.py                       # ABACUS (nspin=1,2,4) CSR/log 原生解析器与 DeepH HDF5 双向读写
│   └── physics/band.py                    # 周期 Bloch 傅里叶变换、可微 Cholesky 广义本征求解与双面板出图
└── tests/                                 # 机器精度旋转/反演/时间反演/磁性/可变通道/3D Tetris 手性单元测试套件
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

### 4. 命令行端到端训练（非磁、磁性与 SOC 体系）

```bash
# 1) 非磁周期体系（默认 batch-size=4 并行微批 + float64 严密保护高对称 k 点简并）
generative-h-train \
  --dataset-dir data/graphene_abacus_16 \
  --dtype float64 \
  --batch-size 4 \
  --activation-mode strict \
  --epochs 350 \
  --output-dir outputs/graphene_strict

# 2) 磁性或强 SOC 体系（支持 --channels-by-l 按阶次递减通道省显存，自动识别 nspin=1, 2, 4）
generative-h-train \
  --dataset-dir data/magnetic_soc_dataset \
  --channels-by-l 64,48,32,16,16,8 \
  --spinful-soc auto \
  --magnetic auto \
  --lmax-mag 2 \
  --batch-size 4 \
  --scheduler plateau \
  --onsite-loss-weight 1.0 \
  --output-dir outputs/mag_soc_run
```

## 致谢与核心参考文献

- **EquiformerV3**: Y.-L. Liao et al., *EquiformerV3: Scaling Up Equivariant Networks for Atomic Systems*, [arXiv:2604.09130](https://arxiv.org/abs/2604.09130) ([GitHub](https://github.com/atomicarchitects/equiformer_v3)).
- **Local $O(2)$ Frames (EquivariantX & mTACE)**: Z. Xu and W. Xie, *Through the Looking-Glass: Efficient Parity-Complete Learning via Local $O(2)$ Frames*, [arXiv:2608.16592](https://arxiv.org/abs/2608.16592).
- **eSCN**: S. Passaro and C. L. Zitnick, *Reducing SO(3) Convolutions to SO(2) for Efficient Equivariant GNNs*, *ICML* 2023, [arXiv:2302.03655](https://arxiv.org/abs/2302.03655).
- **DeepH-2**: Y. Wang, H. Li, Z. Tang, H. Tao, Y. Wang, Z. Yuan, Z. Chen, W. Duan, and Y. Xu, *DeepH-2: Enhancing deep-learning electronic structure via an equivariant local-coordinate transformer*, [arXiv:2401.17015](https://arxiv.org/abs/2401.17015) (2024).
- **DeepH-E3**: X. Gong, H. Li, N. Zou, R. Xu, W. Duan, and Y. Xu, *General framework for E(3)-equivariant neural network representation of density functional theory Hamiltonian*, *Nat. Commun.* **14**, 2848 (2023), [DOI: 10.1038/s41467-023-38468-8](https://doi.org/10.1038/s41467-023-38468-8), [arXiv:2210.13955](https://arxiv.org/abs/2210.13955) ([GitHub](https://github.com/Xiaoxun-Gong/DeepH-E3)).
- **xDeepH**: H. Li, Z. Tang, X. Gong, N. Zou, W. Duan, and Y. Xu, *Deep-learning electronic-structure calculation of magnetic superstructures*, *Nat. Comput. Sci.* **3**, 321–327 (2023), [DOI: 10.1038/s43588-023-00424-3](https://doi.org/10.1038/s43588-023-00424-3), [arXiv:2211.10604](https://arxiv.org/abs/2211.10604) ([GitHub](https://github.com/mzjb/xDeepH)).
- **ABACUS**:
  - M. Chen, G.-C. Guo, and L. He, *Systematically improvable optimized atomic basis sets for ab initio calculations*, *J. Phys.: Condens. Matter* **22**, 445501 (2010), [DOI: 10.1088/0953-8984/22/44/445501](https://doi.org/10.1088/0953-8984/22/44/445501).
  - P. Li, X. Liu, M. Chen, P. Lin, X. Ren, L. Lin, C. Yang, and L. He, *Large-scale ab initio simulations based on systematically improvable atomic basis*, *Comput. Mater. Sci.* **112**, 503–517 (2016), [DOI: 10.1016/j.commatsci.2015.07.004](https://doi.org/10.1016/j.commatsci.2015.07.004) ([GitHub](https://github.com/deepmodeling/abacus-develop)).
