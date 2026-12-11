# 动手学 GenerativeH：从群论与图神经网络到第一性原理等变哈密顿量

本教程系列参照《动手学深度学习》（*Dive into Deep Learning*）的编写风格：**直觉与物理问题先行，拒绝生造概念黑话，每讲透一个概念立即用 15–40 行可运行的真实 JAX 代码与图表当场验证**。

只要你了解最基础的神经网络概念（全连接层 `y = Wx + b`、激活函数、梯度下降）与矩阵乘法，按顺序读完这 **5 本预执行交互式 Notebook**（所有代码块均已实测执行并内嵌高清图表与数值输出，在 GitHub 网页端可直接阅读，也可在本地 Jupyter / Google Colab 一键重跑），就能从零彻底吃透 `GenerativeH` 的每一行架构设计。

## 章节导航与核心知识点

| 章节文件 | 解决的核心问题与基础概念 | 动手实验与可视化验证 |
| :--- | :--- | :--- |
| **`01_graphs_periodicity_and_message_passing.ipynb`**<br>第 1 章：图神经网络、消息传递与周期晶体图 | 为什么普通 MLP 在原子换编号和平移时当场翻车？什么是图神经网络（GNN）？消息传递四步曲（收集 Gather $\to$ 算消息 Message $\to$ `segment_sum` 聚合 $\to$ 残差更新）怎么写？为什么无限延伸的晶体是带晶胞标签 $\mathbf{R}=(n_1,n_2,n_3)$ 和共轭孪生边 $\bar{e}=(j,i,-\mathbf{R})$ 的**周期多重图**？ | 手写 25 行迷你 MPNN 验证置换/平移不变；可视化真实 ABACUS 石墨烯 $3\times 3$ 镜像晶胞周期边、距离壳层直方图与静态分桶哑节点隔离 |
| **`02_groups_o3_and_3d_tetris_chirality.ipynb`**<br>第 2 章：用人话读懂群论、球谐函数与 **3D Tetris 手性测试** | 群、表示、“不变”与“等变”是什么？纯三维旋转群 $SO(3)$ 与完整正交群 $O(3)$ 差的那面“镜子（空间反演 $-I_3$）”有多重要？球谐函数 $Y_{\ell m}$ 和无奇点多项式 Wigner-$D$ 矩阵为什么只是球面上的纯净频段？为什么需要 3 层消息传递才能拼出有向体积 $\mathbf{r}_3\cdot(\mathbf{r}_1\times\mathbf{r}_2)$？ | **3D Tetris 八种三维积木（含左右手螺旋对映体）对决**：仅用 8 个未旋转积木训练，在 **400 个随机 3D 旋转测试样本**上对比“丢弃奇宇称（卡死在 **87.50%**）”与“`GenerativeH` 满局部 $O(2)$（**100.00% 全对**）”，并解剖赝标量 `0o` 的精确 $+c / -c / 0$ 反号规律 |
| **`03_local_o2_frames_norm_and_activations.ipynb`**<br>第 3 章：局部 $O(2)$ 标架降维、$J$-基融合、等变 LayerNorm 与非线性激活 | 为什么三维张量积是 $O(L_{\max}^6)$，顺着化学键对齐 $\mathbf{z}'$ 轴后却降到了 $O(L_{\max}^3)$？`arXiv:2608.16592` 的正交 $J$-基吸收是怎么把跨宇称耦合变成**单次普通实矩阵乘法 `xm @ W`** 的？按阶次递减通道 `channels_by_l` 怎么省下 70%+ 参数？普通 `LayerNorm` 和 `ReLU` 为什么会掰歪三维向量，`EquivariantMergeLayerNorm` 与 `strict` / `SwiGLU-S²` 又是怎么修好的？ | 验证局部标架 25 个球谐分量坍缩为 5 个 $m=0$ 分量及 $10^{-15}$ 标架规范无关性；验证 `channels_by_l` 旋转反演精度；画出普通 LN 掰歪圆形轨迹 vs 等变 LN 保持完美同心正圆；扫描 $0^\circ\sim 180^\circ$ 对比 `strict` ($10^{-15}$) 与 `SwiGLU-S²` 球面求积网格 |
| **`04_attention_elct_and_wigner_eckart_head.ipynb`**<br>第 4 章：注意力机制、双流 `ELCTBlock`、Wigner-Eckart 输出头与能带求解 | 注意力机制（Attention）到底在算什么？为什么晶体图注意力的 Softmax 必须乘五阶平滑截断包络 $u(d/R_c)$？为什么哈密顿量预测需要“节点流 $v_i$ + 边流 $e_{ij}$”双流交替更新？Wigner-Eckart 输出头怎么通过单次缓存 CG 矩阵乘法把一维特征拼回 $p \times d$ 轨道矩阵块并代数锁死厄米性？实空间哈密顿块怎么通过 Bloch 变换解出能带？ | 对比普通图 Softmax 在截断边界 $R_c$ 的断崖跳变 vs 平滑包络 $C^2$ 衰减；验证 $p \otimes d = 1o \oplus 2o \oplus 3o$ 正交完备分解（误差 $10^{-16}$）；对比 SciPy `eigh` 与 JAX 可微 Cholesky 广义本征求解器绘制石墨烯 $\Gamma-M-K-\Gamma$ 狄拉克锥能带；附全模块技术引文对照表 |
| **`05_soc_magnetism_and_tetris_hamiltonian_audit.ipynb`**<br>第 5 章：自旋轨道耦合（SOC）、磁性时间反演与 **3D Tetris 哈密顿量全对称性大考** | 电子加上自旋 $\uparrow,\downarrow$ 后，复数 $2\times 2$ 矩阵怎么用泡利矩阵拆成实数张量？什么是 Kramers 时间反演 $\mathcal{T}$？为什么磁矩 $\mathbf{m}_i$ 照镜子不变号、时间倒流才变号（`1eo`）？怎么用切比雪夫基和正则实心球谐根除 $\mathbf{m}=\mathbf{0}$ 梯度奇点？为什么“有 SOC 磁性”和“无 SOC 磁性”必须区分锁合群 $G_{\text{SOC}}$ 与解耦群 $G_{\text{non-SOC}}$？ | 在 **3D Tetris 手性对映体 + 非共线磁性积木 + `channels_by_l` 可变通道**上对完整 `GenerativeHModel` 进行 **8 项物理对称性实测体检**：厄米性、平移、连续旋转、左右手积木镜像哈密顿变换、Kramers $\mathcal{T}$、无 SOC 独立自旋旋转、磁性 SOC 联合反演/时间反演、共线 `nspin=2` 非对角清零与零磁矩配体 Weiss 近邻劈裂，全部残差处于 **$0 \sim 3.2\times 10^{-14}\text{ eV}$** |

## 3D Tetris 对称性与手性检验实测摘要

将 **3D Tetris**（Thomas et al., `arXiv:1802.08219`）作为外部盲测基准检验当前 `GenerativeH` 代码库，得到两项核心实证结论：

1. **手性分类与赝标量激发（第 2 章实测）**：
   - 仅用 8 个未旋转标准积木训练、在 **400 个未见随机三维旋转姿态**上盲测：若屏蔽 `sector 1` 奇镜面宇称扇区（仅读真标量 `0e`），准确率被理论上限死死封在 **87.50%**（左右手螺旋对映体 `chiral_1` 与 `chiral_2` 距离和键角完全相同，彻底混淆）；启用 `GenerativeH` 满局部 $O(2)$ 双扇区（`0e + 0o`）与 3 层消息传递（$\mathbf{r}_1 \to \mathbf{r}_1\times\mathbf{r}_2 \to \mathbf{r}_3\cdot(\mathbf{r}_1\times\mathbf{r}_2)$）后，测试准确率达到 **100.00%（400/400）**。
   - 抽出内部赝标量 `0o` 特征：右手积木与左手积木之和残差为 **`0.00e+00`**（16 位有效数字严格反号），6 种非手性积木严格为 **`0.0`**（$< 10^{-13}$），随机三维旋转下波动仅为 **`7.96e-13`**。
2. **多轨道、多自旋、磁性与可变通道哈密顿矩阵全对称性体检（第 5 章实测）**：
   - 在开启 `s+p+d` 轨道与 `channels_by_l` 阶次递减通道的 `GenerativeHModel` 上，全部 8 项哈密顿矩阵元级对称性残差均落在 **$0.00 \sim 3.22\times 10^{-14}\text{ eV}$**（远低于 $10^{-11}\text{ eV}$ 双精度阈值）；
   - 右手积木 `chiral_1` 与左手积木 `chiral_2` 的手性敏感在位轨道耦合矩阵元 $\langle p_y | \hat{H}_{00} | d_{xz} \rangle$ 分别实测为 `+0.000545202126 eV` 与 `-0.000545202126 eV`（代数和 `0.00e+00`），证明模型预测的量子力学矩阵块本身严格携带三维镜像宇称。

## 全网络模块与学术文献出处速查表

| 代码文件 | 核心算子与架构设计 | 参考文献出处 |
| :--- | :--- | :--- |
| `src/generative_h/graph.py` | 周期晶体多重图 `(R, i, j)`、共轭边配对 `conj_edge_index`、静态分桶填充 | **CGCNN** (*Phys. Rev. Lett.* 2018); **DeepH** (*Nat. Comput. Sci.* 2022) |
| `src/generative_h/symmetry.py` | 物理实球谐对齐、无奇点多项式 Wigner-$D$ 递推、ABACUS/OpenMX 变换、`SpinorSOCConverter` | **e3nn** ([arXiv:2207.09453](https://arxiv.org/abs/2207.09453)); **DeepH-E3** ([arXiv:2210.13955](https://arxiv.org/abs/2210.13955)); **xDeepH** ([arXiv:2211.10604](https://arxiv.org/abs/2211.10604)) |
| `src/generative_h/so2_ops.py` | 键对齐局部标架、**$J$-基吸收单次实数 GEMM `O2Linear`**（2/4 扇区）、**`channels_by_l` 阶次可变通道** | **Local $O(2)$ Frames / EquivariantX** ([arXiv:2608.16592](https://arxiv.org/abs/2608.16592)); **eSCN** ([arXiv:2302.03655](https://arxiv.org/abs/2302.03655)) |
| `src/generative_h/norm.py` | `EquivariantMergeLayerNorm`（仅 `0ee` 中心化/偏置 + 阶次平衡共享均方根） | **EquiformerV3** ([arXiv:2604.09130](https://arxiv.org/abs/2604.09130)) |
| `src/generative_h/activation.py` | 五阶平滑包络 `PolynomialEnvelope`、`strict`（内积门控 + 局部 $m=0$ 异或耦合）与 `SwiGLU-S²` | **Local $O(2)$ Frames** ([arXiv:2608.16592](https://arxiv.org/abs/2608.16592)); **EquiformerV3** ([arXiv:2604.09130](https://arxiv.org/abs/2604.09130)) |
| `src/generative_h/elct.py` & `model.py` | 平滑截断多头图注意力、$O(|E|)$ 节点-边双流 `ELCTBlock`、`jax.lax.scan` 折叠 | **DeepH-2** ([arXiv:2401.17015](https://arxiv.org/abs/2401.17015)); **EquiformerV3** ([arXiv:2604.09130](https://arxiv.org/abs/2604.09130)) |
| `src/generative_h/magnetic.py` & `heads.py` | 切比雪夫磁矩径向基、正则实心球谐 $\mathcal{R}^{(\ell)}(\mathbf{m}_i)$、缓存单次 GEMM CG 合成、有/无 SOC 四象限磁性头（含配体 Weiss 场） | **mTACE** ([arXiv:2608.16592](https://arxiv.org/abs/2608.16592)); **xDeepH** ([arXiv:2211.10604](https://arxiv.org/abs/2211.10604)); **DeepH-E3** ([arXiv:2210.13955](https://arxiv.org/abs/2210.13955)) |
| `src/generative_h/physics/band.py` | 周期 Bloch 傅里叶组装与 Cholesky 白化 JAX 可微广义本征求解器 | **ABACUS** (*J. Phys.: Condens. Matter* 2010; *Comput. Mater. Sci.* 2016) |

## 本地或 Colab 运行方式

```bash
# 在本地克隆仓库运行交互式教程
git clone -b feat/o2-speed-magnetic-soc https://github.com/i-m-leo/GenerativeH.git
cd GenerativeH
pip install -e ".[dev]" jupyterlab
jupyter lab notebooks/tutorials/
```
