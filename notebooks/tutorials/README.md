# 动手学 GenerativeH：从群论与图神经网络到第一性原理等变哈密顿量

本教程系列参照《动手学深度学习》（*Dive into Deep Learning*）的编写风格：**直觉与物理问题先行，拒绝生造概念黑话，每讲透一个概念立即用 15–40 行可运行的真实 JAX 代码与图表当场验证**。

只要你了解最基础的神经网络概念（全连接层 `y = Wx + b`、激活函数、梯度下降）与矩阵乘法，按顺序读完这 **6 本预执行交互式 Notebook**（所有代码块均已实测执行并内嵌高清图表与数值输出，在 GitHub 网页端可直接阅读，也可在本地 Jupyter / Google Colab 一键重跑），就能从物理基组出发彻底吃透 `GenerativeH` 的每一行架构设计。

## 六章交互式 Notebook 学习路线

| 章节文件 | 解决的核心问题与基础概念 | 动手实验与可视化验证 |
| :--- | :--- | :--- |
| **`01_graphs_periodicity_and_message_passing.ipynb`**（第 1 章：数值原子轨道、周期晶体图与消息传递） | 什么是数值原子轨道基（NAO，$\phi = f_{Z,\ell,\zeta}(r)Y_{\ell m}(\hat{\mathbf{r}})$）与 `2s2p1d` 多重基？重叠矩阵 $S_{ij}(\mathbf{R})$ 与 Kohn-Sham 哈密顿量 $H_{ij}(\mathbf{R})$ 为何分工明确且具有实空间严格局域稀疏性？为什么普通 MLP 在原子换编号和平移时失效？消息传递四步曲（Gather $\to$ Message $\to$ `segment_sum` $\to$ 残差更新）与周期多重图 `(R, i, j)` 怎么构造？ | 解剖真实 ABACUS 石墨烯 $13\times 13$ `2s2p1d` 在位/近邻哈密顿矩阵热力图及 $\|H\|_F, \|S\|_F$ 随距离衰减曲线；手写 25 行迷你 MPNN 验证置换/平移不变；可视化 $3\times 3$ 镜像晶胞周期边与静态分桶哑节点隔离 |
| **`02_groups_o3_and_3d_tetris_chirality.ipynb`**（第 2 章：群论、球谐函数与 **3D Tetris 手性测试**） | 群、表示、“不变”与“等变”是什么？纯三维旋转群 $SO(3)$ 与完整正交群 $O(3)$ 差的那面“镜子（空间反演 $-I_3$）”有多重要？球谐函数 $Y_{\ell m}$ 和无奇点多项式 Wigner-$D$ 矩阵为什么只是球面上的纯净频段？为什么需要 3 层消息传递才能拼出有向体积 $\mathbf{r}_3\cdot(\mathbf{r}_1\times\mathbf{r}_2)$？ | **3D Tetris 八种三维积木（含左右手螺旋对映体）对决**：仅用 8 个未旋转积木训练，在 **400 个随机 3D 旋转测试样本**上对比“丢弃奇宇称（卡死在 **87.50%**）”与“`GenerativeH` 满局部 $O(2)$（**100.00% 全对**）”，并解剖赝标量 `0o` 的精确 $+c / -c / 0$ 反号规律 |
| **`03_local_o2_frames_norm_and_activations.ipynb`**（第 3 章：局部 $O(2)$ 标架、零填充 `IrrepTuple`、等变 LN 与激活） | 为什么三维张量积是 $O(L_{\max}^6)$，顺着化学键对齐 $\mathbf{z}'$ 轴后降到了 $O(L_{\max}^3)$？Xu & Xie ([arXiv:2608.16592](https://arxiv.org/abs/2608.16592)) 的正交 $J$-基吸收怎么把跨宇称耦合变成**单次普通实矩阵乘法 `xm @ W`**？按阶次零填充的 `IrrepTuple` 与 `channels_by_l` 怎么省下近七成显存与算力？普通 `LayerNorm` 和 `ReLU` 为什么会掰歪三维向量，`EquivariantMergeLayerNorm` 与 `strict` / `SwiGLU-S²` 怎么修好？ | 验证局部标架 25 个球谐分量坍缩为 5 个 $m=0$ 分量及 $10^{-15}$ 标架规范无关性；验证 `IrrepTuple` 零填充可变通道旋转反演精度；画出普通 LN 掰歪圆形轨迹 vs 等变 LN 保持完美同心正圆；扫描 $0^\circ\sim 180^\circ$ 对比 `strict` ($10^{-15}$) 与 `SwiGLU-S²` 球面求积网格 |
| **`04_attention_elct_and_wigner_eckart_head.ipynb`**（第 4 章：Transformer、图注意力演进、双流 `ELCT` 与 Wigner-Eckart 输出头） | 经典 Transformer 的 QKV 缩放点积自注意力到底在算什么？为什么要除以 $\sqrt{d_k}$ 防止 Softmax 梯度饱和？多头注意力（Multi-Head）与 Pre-LN 残差高速公路各司何职？图注意力如何从静态 `GAT` 演进到 `GATv2` / `Equiformer` / `DeepH-2` 动态局部 $O(2)$ 等变注意力？为什么晶体稀疏图 Softmax 必须配合分段归约与五阶平滑包络 $u(d/R_c)$？Wigner-Eckart 输出头怎么把一维不可约特征拼回 $p \times d$ 轨道块并解出 Bloch 能带？ | 从零手写 JAX Multi-Head Self-Attention 验证 $1/\sqrt{d_k}$ 抗梯度消失效应；对比静态 `GAT` 排序坍缩 vs 动态 `GATv2` 注意力；可视化真实石墨烯 4 头注意力权重壳层衰减与 $C^2$ 平滑边界；验证 $p \otimes d = 1o \oplus 2o \oplus 3o$ 正交完备分解（误差 $10^{-16}$）并绘制 $\Gamma-M-K-\Gamma$ 狄拉克锥能带 |
| **`05_soc_magnetism_and_tetris_hamiltonian_audit.ipynb`**（第 5 章：自旋轨道耦合、磁性时间反演与 **3D Tetris 哈密顿量全对称性大考**） | 电子加上自旋 $\uparrow,\downarrow$ 后，复数 $2\times 2$ 矩阵怎么用泡利矩阵拆成实数张量？什么是 Kramers 时间反演 $\mathcal{T}$？为什么磁矩 $\mathbf{m}_i$ 照镜子不变号、时间倒流才变号（`1eo`）？怎么用切比雪夫基和正则实心球谐根除 $\mathbf{m}=\mathbf{0}$ 梯度奇点？为什么“有 SOC 磁性”和“无 SOC 磁性”必须区分锁合群 $G_{\text{SOC}}$ 与解耦群 $G_{\text{non-SOC}}$？ | 在 **3D Tetris 手性对映体 + 非共线磁性积木 + `channels_by_l` 可变通道**上对完整 `GenerativeHModel` 进行 **8 项物理对称性实测体检**：全部残差处于 **$0 \sim 3.22\times 10^{-14}\text{ eV}$** |
| **`06_architecture_diagram_to_code_walkthrough.ipynb`**（第 6 章扩展：对照模型架构图 `(a)`–`(e)` 逐行带你读真实源码） | 架构总览图 `fig/generative_h_architecture.png` 中 `(a)`–`(e)` 五个子面板里的每一个方框分别对应 `src/generative_h/` 哪个文件的哪一个类、哪几行代码？`IrrepTuple` 张量在嵌入层、局部 $O(2)$ 注意力左右分支、节点/边双流 FFN、`jax.lax.scan` 纵向堆叠以及 Wigner-Eckart 输出头里是如何一步步变形的？ | 内嵌架构原图并建立“图上方框 $\leftrightarrow$ 源码类与函数 $\leftrightarrow$ 张量精确形状”全映射表；调用 `inspect.getsource` 拆解 `(c) -> (b) -> (d) -> (a) -> (e)` 真实源码并喂入石墨烯周期图单步跟踪中间张量，最终验证手动拆解输出与 `model(graph)` 端到端结果误差严格为 **`0.00e+00 eV`** |

## 3D Tetris 对称性与手性检验实测摘要

将 **3D Tetris**（Thomas et al., [arXiv:1802.08219](https://arxiv.org/abs/1802.08219)）作为外部盲测基准检验 `GenerativeH` 代码库，得到两项核心实证结论：

1. **手性分类与赝标量激发（第 2 章实测）**：
   - 仅用 8 个未旋转标准积木训练、在 **400 个未见随机三维旋转姿态**上盲测：若屏蔽 `sector 1` 奇镜面宇称扇区（仅读真标量 `0e`），准确率被理论上限封在 **87.50%**（左右手螺旋对映体 `chiral_1` 与 `chiral_2` 内部全部两两距离和键角完全相同）；启用 `GenerativeH` 满局部 $O(2)$ 双扇区（`0e + 0o`）与 3 层消息传递（$\mathbf{r}_1 \to \mathbf{r}_1\times\mathbf{r}_2 \to \mathbf{r}_3\cdot(\mathbf{r}_1\times\mathbf{r}_2)$）后，测试准确率达到 **100.00%（400/400）**。
   - 抽出内部赝标量 `0o` 特征：右手积木与左手积木之和残差为 **`0.00e+00`**（16 位有效数字严格反号），6 种非手性积木严格为 **`0.0`**（$< 10^{-13}$），随机三维旋转下波动仅为 **`7.96e-13`**。
2. **多轨道、多自旋、磁性与可变通道哈密顿矩阵全对称性体检（第 5 章实测）**：
   - 在开启 `s+p+d` 轨道与零填充 `IrrepTuple`（`channels_by_l` 阶次递减通道）的 `GenerativeHModel` 上，全部 8 项哈密顿矩阵元级对称性残差均落在 **$0.00 \sim 3.22\times 10^{-14}\text{ eV}$**；
   - 右手积木 `chiral_1` 与左手积木 `chiral_2` 的手性敏感在位轨道耦合矩阵元 $\langle p_y | \hat{H}_{00} | d_{xz} \rangle$ 分别实测为 `+0.000545202126 eV` 与 `-0.000545202126 eV`（代数和 `0.00e+00`），证明模型预测的量子力学矩阵块本身严格携带三维镜像宇称。

## 全网络模块与学术文献出处速查表

| 代码文件 | 核心算子与架构设计 | 参考文献出处 |
| :--- | :--- | :--- |
| `src/generative_h/io/abacus.py` | NAO 数值原子轨道基稀疏矩阵 $H(\mathbf{R}), S(\mathbf{R})$ 解析与实球谐重排 | **ABACUS** (Chen et al., *J. Phys.: Condens. Matter* 2010; Li et al., *Comput. Mater. Sci.* 2016) |
| `src/generative_h/graph.py` | 周期晶体多重图 `(R, i, j)`、共轭边配对 `conj_edge_index`、静态分桶填充 | **CGCNN** (Xie & Grossman, *Phys. Rev. Lett.* 2018); **DeepH** (Li et al., *Nat. Comput. Sci.* 2022) |
| `src/generative_h/symmetry.py` | 物理实球谐对齐、无奇点多项式 Wigner-$D$ 递推、ABACUS/OpenMX 变换、`SpinorSOCConverter` | **e3nn** ([arXiv:2207.09453](https://arxiv.org/abs/2207.09453)); **DeepH-E3** ([arXiv:2210.13955](https://arxiv.org/abs/2210.13955)); **xDeepH** ([arXiv:2211.10604](https://arxiv.org/abs/2211.10604)) |
| `src/generative_h/so2_ops.py` | 键对齐局部标架、**$J$-基吸收单次实数 GEMM `O2Linear`**、零填充 `IrrepTuple` 与 `channels_by_l` | **Local $O(2)$ Frames / EquivariantX** (Xu & Xie, [arXiv:2608.16592](https://arxiv.org/abs/2608.16592)); **eSCN** (Passaro & Zitnick, [arXiv:2302.03655](https://arxiv.org/abs/2302.03655)) |
| `src/generative_h/norm.py` | `EquivariantMergeLayerNorm`（仅 `0ee` 中心化/偏置 + 阶次平衡共享均方根） | **EquiformerV3** (Liao et al., [arXiv:2604.09130](https://arxiv.org/abs/2604.09130)) |
| `src/generative_h/activation.py` | 五阶平滑包络 `PolynomialEnvelope`、`strict`（内积门控 + 局部 $m=0$ 异或耦合）与 `SwiGLU-S²` | **Local $O(2)$ Frames** (Xu & Xie, [arXiv:2608.16592](https://arxiv.org/abs/2608.16592)); **EquiformerV3** ([arXiv:2604.09130](https://arxiv.org/abs/2604.09130)) |
| `src/generative_h/elct.py` & `model.py` | 动态多头局部 $O(2)$ 图注意力、$O(|E|)$ 节点-边双流 `ELCTBlock`、`jax.lax.scan` 折叠 | **GATv2** (Brody et al., *ICLR* 2022); **DeepH-2** (Wang et al., [arXiv:2401.17015](https://arxiv.org/abs/2401.17015)); **EquiformerV3** ([arXiv:2604.09130](https://arxiv.org/abs/2604.09130)) |
| `src/generative_h/magnetic.py` & `heads.py` | 切比雪夫磁矩径向基、正则实心球谐 $\mathcal{R}^{(\ell)}(\mathbf{m}_i)$、缓存单次 GEMM CG 合成、有/无 SOC 四象限磁性头 | **mTACE** (Xu & Xie, [arXiv:2608.16592](https://arxiv.org/abs/2608.16592)); **xDeepH** ([arXiv:2211.10604](https://arxiv.org/abs/2211.10604)); **DeepH-E3** ([arXiv:2210.13955](https://arxiv.org/abs/2210.13955)) |
| `src/generative_h/physics/band.py` | 周期 Bloch 傅里叶组装与 Cholesky 白化 JAX 可微广义本征求解器 | **ABACUS** (Chen et al., *J. Phys.: Condens. Matter* 2010; Li et al., *Comput. Mater. Sci.* 2016) |

## 核心概念与架构示意图索引（`figures/`）

教程配套绘制了与主架构图视觉风格统一的 6 张高清机制原理图，内嵌于各章核心推导处：

- `figures/ch01_nao_and_periodic_multigraph.png`：数值原子轨道（NAO）紧致截断稀疏性与周期性晶体多重图折叠
- `figures/ch01_gnn_message_passing.png`：图神经网络（GNN）消息传递四步曲（Gather $\to$ Message $\to$ `segment_sum` $\to$ 残差更新）
- `figures/ch02_equivariance_and_o3_parity.png`：等变性交换图与满群 $O(3)$ 四类物理张量（`0e / 1o / 1e / 0o`）镜面宇称对照
- `figures/ch03_local_o2_frame_and_irreptuple.png`：键对齐局部 $O(2)$ 标架 $J$-基降维与真零填充 `IrrepTuple` 阶梯内存布局
- `figures/ch04_transformer_attention_and_gat.png`：经典 Pre-LN Transformer QKV 缩放点积自注意力、静态 `GAT` vs 动态 `GATv2` 与 `GenerativeH` 局部 $O(2)$ 双分支等变图注意力
- `figures/ch05_wigner_eckart_and_spin.png`：缓存单次 GEMM Wigner-Eckart 轨道块重构、Bloch 能带求解与有/无 SOC 四象限磁性对称群

## 本地或 Colab 运行方式

```bash
# 在本地克隆仓库运行交互式教程
git clone https://github.com/i-m-leo/GenerativeH.git
cd GenerativeH
pip install -e ".[dev]" jupyterlab
jupyter lab notebooks/tutorials/
```
