# 动手学 GenerativeH：从群论与图神经网络到第一性原理等变哈密顿量

本教程系列参照李沐《动手学深度学习》（*Dive into Deep Learning*）的编写与极简图解理念：**直觉与物理问题先行，示意图只画简洁算子流向、不堆砌文字段落，每讲透一个概念立即用 15–40 行可运行的真实 JAX 代码与图表当场验证**。

全套学习文档由 **6 章主线教程**（零群论门槛，按顺序即可彻底读懂 `GenerativeH` 全栈源码）与 **3 篇进阶深潜 DLC**（供想深入掌握第一性原理基组、群表示论证明与深度学习数学底层原理的读者选修）组成。所有 Notebook 均已实测执行并内嵌高清图表与数值输出，在 GitHub 网页端可直接阅读，也可在本地 Jupyter / Google Colab 一键重跑。

## 一、六章主线交互式教程（`notebooks/tutorials/`）

| 章节文件 | 解决的核心问题与基础概念 | 动手实验与可视化验证 |
| :--- | :--- | :--- |
| **`01_graphs_periodicity_and_message_passing.ipynb`**（第 1 章：数值原子轨道、周期晶体图与消息传递） | 什么是数值原子轨道基（NAO，`2s2p1d`）？重叠矩阵 $S_{ij}(\mathbf{R})$ 与 Kohn-Sham 哈密顿量 $H_{ij}(\mathbf{R})$ 为何具有严格实空间稀疏性？为什么普通 MLP 在原子换序和平移时失效？消息传递四步曲与周期多重图 `(R, i, j)` 怎么构造？ | 解剖真实 ABACUS 石墨烯 $13\times 13$ 哈密顿热力图及随距离衰减曲线；手写 25 行迷你 MPNN 验证置换/平移不变；可视化 $3\times 3$ 镜像晶胞周期边与静态分桶哑节点隔离 |
| **`02_groups_o3_and_3d_tetris_chirality.ipynb`**（第 2 章：群论直觉、球谐函数与 **3D Tetris 手性测试**） | 群、表示、“不变”与“等变”是什么？纯旋转群 $SO(3)$ 与满群 $O(3)$ 差的那面“镜子（空间反演 $-I_3$）”有多重要？为什么需要 3 层消息传递才能拼出有向体积 $\mathbf{r}_3\cdot(\mathbf{r}_1\times\mathbf{r}_2)$？ | **3D Tetris 八种三维积木对决**：仅用 8 个未旋转积木训练，在 **400 个随机 3D 旋转样本**上对比“丢弃奇宇称（卡在 **87.50%**）”与“`GenerativeH` 满局部 $O(2)$（**100.00% 全对**）”，解剖赝标量 `0o` 精确反号规律 |
| **`03_local_o2_frames_norm_and_activations.ipynb`**（第 3 章：局部 $O(2)$ 标架、零填充 `IrrepTuple`、等变 LN 与激活） | 为什么顺着化学键对齐 $\mathbf{z}'$ 轴能把 $O(L_{\max}^6)$ 张量积降到 $O(L_{\max}^3)$？正交 $J$-基吸收怎么把跨宇称耦合化为单次实矩阵乘 `xm @ W`？零填充 `IrrepTuple` 如何省下 67% 显存？`EquivariantMergeLayerNorm` 与 `strict` / `SwiGLU-S²` 怎么保护三维向量方向？ | 验证局部标架 25 个球谐分量坍缩为 5 个 $m=0$ 分量及 $10^{-15}$ 标架规范无关性；对比普通 LN 掰歪圆轨迹 vs 等变 LN 保持正圆；扫描 $0^\circ\sim 360^\circ$ 对比 `strict` 与 `SwiGLU-S²` |
| **`04_attention_elct_and_wigner_eckart_head.ipynb`**（第 4 章：Transformer、图注意力、**FFN 前馈块原理**、双流 `ELCT` 与输出头） | 经典 QKV 缩放点积自注意力在算什么？图注意力如何从静态 `GAT` 演进到动态 `GATv2` 与局部 $O(2)$ 双分支等变图注意力？**为什么光有注意力还不够、必须配 FFN Block？经典升维倒瓶颈（$C\to 4C\to C$）为何演进为门控 `SwiGLU`？`GlobalVertexFFN` 与 `LocalBondFFN` 如何分工？** Wigner-Eckart 输出头怎么拼回轨道块解能带？ | 手写 JAX 多头自注意力验证 $1/\sqrt{d_k}$ 抗饱和；可视化真实石墨烯 4 头注意力衰减；**实测同参数量级 `SwiGLU-FFN` 相比 `ReLU-FFN` 拟合二阶物理交叉项误差低 87 倍，并对比 `GlobalVertexFFN`（同阶保阶）与 `LocalBondFFN`（键轴跨 $\ell$ 升阶，$O(3)$ 误差 $6.9\times 10^{-17}$）**；绘制石墨烯狄拉克锥能带 |
| **`05_soc_magnetism_and_tetris_hamiltonian_audit.ipynb`**（第 5 章：自旋轨道耦合、磁性时间反演与 **3D Tetris 全对称性大考**） | 复数 $2\times 2$ 自旋矩阵怎么用泡利矩阵拆成 `0e + 1e` 实张量？什么是 Kramers 时间反演 $\mathcal{T}$？为什么磁矩 $\mathbf{m}_i$ 是 `1eo`？切比雪夫基和实心球谐怎么根除 $\mathbf{m}=\mathbf{0}$ 梯度奇点？为什么有/无 SOC 必须区分锁合群与解耦群？ | 在 **3D Tetris 手性对映体 + 非共线磁性积木 + 可变通道**上对完整 `GenerativeHModel` 进行 **8 项物理对称性实测体检**：全部残差处于 **$0 \sim 3.22\times 10^{-14}\text{ eV}$** |
| **`06_architecture_diagram_to_code_walkthrough.ipynb`**（第 6 章扩展：对照模型架构图 `(a)`–`(e)` 逐行读源码） | 架构图 `fig/generative_h_architecture.png` 中 `(a)`–`(e)` 每个方框对应 `src/generative_h/` 哪个类与哪几行代码？`IrrepTuple` 张量在整网每一层如何变形？ | 建立“架构图方框 $\leftrightarrow$ 真实源码 $\leftrightarrow$ 张量形状”全映射表；在石墨烯图上逐模块单步执行并验证与顶层 `model(graph)` 误差严格为 **`0.00e+00 eV`** |

## 二、三篇进阶深潜专题 DLC（`notebooks/tutorials/dlc/`）

面向想把第一性原理基组、群表示论与深度学习底层数学彻底学透的读者：

| DLC 专题文件 | 深潜核心内容 | 实测实验与定量验证 |
| :--- | :--- | :--- |
| **`dlc/DLC1_numerical_atomic_orbitals.ipynb`**（DLC 1：详解数值原子轨道与 LCAO 哈密顿量） | 平面波 / STO / GTO / NAO 四大基组对比；球贝塞尔截断与 Spill 泛函优化；`DZP (2s2p1d)` 双 $\zeta$ 径向呼吸与 `1d` 角向极化；ABACUS / OpenMX / 标准实球谐 Condon-Shortley 相位变换；Kohn-Sham 算符五项拆解与双中心 Slater-Koster vs 多体自洽势；Löwdin vs Cholesky 广义本征求解与 Hellmann-Feynman 定理 | 球贝塞尔零点基构造紧致截断双 $\zeta$ NAO；输出 13 轨道 ABACUS 相位置换表与极坐标花瓣图；将真实石墨烯 $H_{01}, S_{01}$ 转至键轴提取 $V_{pp\sigma}=+3.74\text{ eV}, V_{pp\pi}=-4.98\text{ eV}$ 及晶体场各向异性劈裂；`jax.grad` 验证能带导数与 Hellmann-Feynman 解析式误差 **$5.4\times 10^{-15}$** |
| **`dlc/DLC2_group_theory_compendium.ipynb`**（DLC 2：群论与等变表示论知识大全） | 群公理、直积 $O(3)=SO(3)\times\mathbb{Z}_2^P$ vs 半直积 $E(3), O(2)$；李群切空间李代数 $\mathfrak{so}(3)$ 与矩阵指数映射；不可约表示与 **Schur 引理**；CG 张量积分解与 Wigner-Eckart 定理；子群限制 $O(3)\downarrow O(2)$ 与正交 $J$-基吸收严格证明；旋量双群 $SU(2)$、反幺正时间反演 $\mathcal{T}^2=-I$ 与 **Kramers 简并定理三行证明** | `jax.jacfwd` 提取 $\ell=2$ 李代数生成元验证 `expm` 与多项式 Wigner-$D$ 误差 **$6.4\times 10^{-16}$**；4000 点 Haar 雷诺群平均可视化 Schur 引理坍缩；$15\times 15$ $p\otimes d$ CG 相似对角化误差 **$7.8\times 10^{-16}$**；$SU(2)$ $2\pi$ 反号/$4\pi$ 复原与非磁强 SOC Kramers 二重简并（劈裂 **$1.3\times 10^{-15}\text{ eV}$**）及磁劈裂曲线 |
| **`dlc/DLC3_transformer_and_gnn_math.ipynb`**（DLC 3：Transformer 与几何 GNN 必要数学知识） | 高维点积方差与 Softmax 雅可比矩阵 $J = \text{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ 谱迹分析；稀疏分段 `Log-Sum-Exp` 防溢出恒等式；SwiGLU 二阶双线性泰勒展开与 Pre-LN vs Post-LN 深层梯度分析；图拉普拉斯 Dirichlet 粗糙度能量与过平滑谱滤波；1-WL 与三维几何 GNN 分辨力层级；$C^2$ 埃尔米特截断包络推导与力/声子连续性 | `jax.jacfwd` 扫描 $d_k \in [2, 512]$ 雅可比谱迹与 `z=1200` 分段防溢出；24 层 Post-LN vs Pre-LN 梯度分布；32 层图网络朴素平均 Dirichlet 能量坍缩至 **$4.6\times 10^{-12}$** vs 残差注意力稳定保持；单层纯距离 MPNN 对正方形/正四面体配位完全失明（`0.00`）vs $\ell=2$ 四极张量瞬间分辨；二阶自动微分对比 $C^0/C^1/C^2$ 截断包络力与声子连续性 |

## 三、极简算子流向示意图索引（`figures/`）

全部 10 张原理图均遵循《动手学深度学习》极简算子框风格（框内仅保留算子名与符号，详细解释置于正文）：

- `figures/ch01_nao_and_periodic_multigraph.png`：NAO 截断稀疏块与周期晶格多重图折叠
- `figures/ch01_gnn_message_passing.png`：GNN 消息传递四步曲（Gather $\to$ Message $\to$ `segment_sum` $\to$ 残差更新）
- `figures/ch02_equivariance_and_o3_parity.png`：等变交换图与四类张量（`0e / 1o / 1e / 0o`）镜面反射 $M_x$
- `figures/ch03_local_o2_frame_and_irreptuple.png`：键对齐局部 $O(2)$ 标架降维与零填充 `IrrepTuple` 内存布局
- `figures/ch04_transformer_attention_and_gat.png`：Pre-LN Transformer QKV 自注意力、静态 `GAT` vs 动态 `GATv2` 与局部 $O(2)$ 图注意力
- `figures/ch04_ffn_and_equivariant_swiglu.png`：经典升维 FFN、现代 `SwiGLU` 门控 FFN 与双流等变 `GlobalVertexFFN` / `LocalBondFFN`
- `figures/ch05_wigner_eckart_and_spin.png`：Wigner-Eckart CG 轨道重构与泡利旋量四象限磁性对称群
- `figures/dlc01_lcao_kohn_sham_pipeline.png`：DLC 1 从 NAO 基函数到 Cholesky 广义本征求解链路
- `figures/dlc02_group_hierarchy_and_schur.png`：DLC 2 晶体物理对称群层级与 Schur 引理块对角选择定则
- `figures/dlc03_math_pillars.png`：DLC 3 Softmax 雅可比缩放、Pre-LN 梯度高速公路与几何 GNN 表达力层级

## 本地或 Colab 运行方式

```bash
git clone https://github.com/i-m-leo/GenerativeH.git
cd GenerativeH
pip install -e ".[dev]" jupyterlab
jupyter lab notebooks/tutorials/
```
