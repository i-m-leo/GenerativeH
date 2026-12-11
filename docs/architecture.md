# GenerativeH 数学架构与等变框架技术设计文档

本文档系统阐述 **GenerativeH** 的群表示论架构设计、局部坐标 $O(2) \times \mathbb{Z}_2^{\mathcal{T}}$ 满群宇称与时间反演守恒机制、$J$-基吸收单次矩阵乘（Single-GEMM）编译加速、双模式激活函数权衡，以及融合 **EquivariantX/mTACE + DeepH-2 + DeepH-E3 + xDeepH** 的四象限磁性与自旋轨道耦合（SOC）哈密顿量架构。

## 1. 等变神经网络编程语言与计算框架选型评估

在构建高阶球谐张量（$s, p, d, f$ 轨道要求内部角动量阶次 $L_{\max} = 4 \sim 6$）与周期性晶体稀疏块哈密顿量学习框架时，主流量产方案包括 **Python + JAX (`Equinox` + `e3nn-jax`)**、**Python + PyTorch (`e3nn`)**、**Julia (`Zygote` / `Lux.jl`)** 以及 **Rust / C++**：

| 语言与技术栈 | 编译优化与算子融合能力 | 等变张量与物理生态成熟度 | 自动微分与高阶导数（力/声子/能带微分） | 综合定位与适用性 |
| :--- | :--- | :--- | :--- | :--- |
| **Python + JAX (`Equinox` + `e3nn-jax`)** | XLA 全图编译器将细粒度局部坐标旋转、Clebsch-Gordan 缩并、`jax.lax.scan` 多层折叠与 `vmap` 微批融合为高效 GPU Kernel | [`e3nn-jax`](https://github.com/e3nn/e3nn-jax) 原生提供不可约表示原语，DeepH 团队新一代 [`deepx-pack`](https://pypi.org/project/deepx-pack/) 已转向此栈 | 函数式 PyTree 天然契合 `vmap`、`grad`、`jvp/vjp` 及广义本征值隐函数微分 | **GenerativeH 首选架构**：兼顾数学表达简洁性与高吞吐 GPU 编译运行效率 |
| **Python + PyTorch (`e3nn`)** | `torch.compile` 支持持续改善，但细粒度小矩阵循环仍易受限于 Kernel 启动开销 | [`equiformer_v3`](https://github.com/atomicarchitects/equiformer_v3) 与 [`DeepH-E3`](https://github.com/Xiaoxun-Gong/DeepH-E3) 原始参考实现所在地 | 一阶反向传播成熟，复数本征分解高阶导数略显繁琐 | 适合复用既有 PyTorch 预训练权重或动态图逐行调试 |
| **Julia (`Lux.jl` / `Zygote.jl`)** | LLVM 即时编译在数值线性代数循环上性能优良 | 高阶 $O(2)/O(3)$ 等变图网络生态相对小众 | `Zygote.jl` 在大型嵌套图结构与显存复用上存在编译耗时瓶颈 | 适合纯数值算法原型 |
| **Rust / C++ (`Burn` / `LibTorch`)** | 极致底层内存控制与无运行时部署能力 | 缺乏成熟的符号化高阶球谐/Clebsch-Gordan 自动微分生态 | 自动微分表达灵活性逊于 JAX 与 PyTorch | 适合推理侧稀疏矩阵组装后端扩展 |

## 2. 局部坐标 $O(2) \times \mathbb{Z}_2^{\mathcal{T}}$ 约化理论与 $J$-基单次 GEMM 加速

### 2.1 轨道与旋量张量积为何需要满群空间宇称 $p$ 与时间反演宇称 $t$？

在原子轨道基组 DFT 哈密顿量中，两个空间轨道壳层 $(l_1, p_1 = (-1)^{l_1})$ 与 $(l_2, p_2 = (-1)^{l_2})$ 的外积分解为：

$$
(l_1, p_1) \otimes (l_2, p_2) = \bigoplus_{L=|l_1-l_2|}^{l_1+l_2} \big(L,\; (-1)^{l_1 + l_2}\big)
$$

当 $l_1 + l_2 - L$ 为奇数时（如 $p \otimes p$ 中的 $\mathbf{1e}$ 赝矢量与 $p \otimes d$ 中的 $\mathbf{2o}$ 赝张量），其空间反演宇称 $p = -(-1)^L$ 属于非自然宇称赝张量；而在磁性与自旋轨道耦合体系中，原子磁矩 $\mathbf{m}_i$ 作为时间反演奇轴矢量（$\texttt{1eo}$：空间反演下 $\mathbf{m}_i \mapsto +\mathbf{m}_i$，时间反演下 $\mathbf{m}_i \mapsto -\mathbf{m}_i$），要求网络同时严格追踪空间宇称 $p \in \{+1, -1\}$ 与时间反演宇称 $t \in \{+1, -1\}$。

### 2.2 稳定子群 $O(2) \times \mathbb{Z}_2^{\mathcal{T}}$ 限制与 $J$-基吸收定理（`so2_ops.py`）

将局部键标架 $z'$ 轴对齐至键方向 $\hat{\mathbf{r}}_{ij} = (0, 0, 1)$（注意相对位置矢量 $\mathbf{r}_{ij} \sim \texttt{1oe}$ 是时间反演偶的 $t=+1$）时，保持键轴不变的正交稳定子群为 $O(2) \times \mathbb{Z}_2^{\mathcal{T}} \simeq (SO(2) \rtimes \{I, M_{y'}\}) \times \{I, \mathcal{T}\}$。参照 Xu & Xie (`arXiv:2608.16592v2`, Eqs. 6–7 & 15)，任意三维不可约表示 $(\ell, p, t)$ 限制到局部键标架上分解为：

$$
(\ell, p, t)\big\downarrow_{O(2) \times \mathbb{Z}_2^{\mathcal{T}}} = \big(m=0,\; q = p(-1)^\ell,\; t\big) \oplus \bigoplus_{m=1}^\ell (m, 0, t)
$$

在标准实球谐基下，镜面反射 $M_{y'}$ 在 $q = +1$ 与 $q = -1$ 的 $(+m, -m)$ 二维子空间上原本分别作用为 $+F$ 与 $-F$（其中 $F = \text{diag}(1, -1)$）。通过引入正交基变换矩阵 $J = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}$，利用恒等式 $J(-F)J^{-1} = +F$，我们将 $J$ **一次性吸收进 $q = -1$ 扇区的预计算键标架 Wigner-$D$ 矩阵** `D_neg = B_J @ D_pos` 中：

1. **所有 $m > 0$ 二维子空间统一对齐至标准 $O(2)$ 表示 $(R(\theta), +F)$**：原本在复数旋转权重下需要 4 次子矩阵乘法与交叉加减的 $O(2)$ 线性层，彻底退化为每个 $m$ 阶次**单次实数矩阵乘（1 Real GEMM）** `(E, 2, C_in * 2 n_l) @ (C_in * 2 n_l, C_out * 2 n_l)`，且全程零 `.at[...].set(...)` 拷贝；
2. **四扇区 $(t, q)$ 局部 $m = 0$ 一维特征标完备分级**：
   - `sector 0`: $(t=+1, q=+1) \equiv \texttt{0ee}$；`sector 1`: $(t=+1, q=-1) \equiv \texttt{0oe}$；
   - `sector 2`: $(t=-1, q=+1) \equiv \texttt{0eo}$；`sector 3`: $(t=-1, q=-1) \equiv \texttt{0oo}$。
   在局部键标架内，任意阶次 $\ell \in [0, L_{\max}]$ 的 $m = 0$ 分量均变换为一维标量/赝标量，`activation.py` 对 `0ee` 施加满阶 `SwiGLU`，对奇扇区施加保奇偶门控 $\tanh(x_s)\sigma(x_{\texttt{0ee}})$，并通过按位异或张量 `s1 ^ s2` 实现精确满足 $(q_1 q_2, t_1 t_2)$ 乘法表的所有跨扇区双线性耦合。

## 3. 编译与 GPU 吞吐加速工程设计

1. **`jax.lax.scan` 纵向折叠多层 Transformer（`model.py`）**：将 $L$ 层同构 `ELCTBlock` 堆叠为扫描状态，XLA 仅需追踪与编译单层计算图，显著压缩首次 JIT 编译耗时与 HLO 图体积。
2. **预计算对索引契约与静态缓存单次 GEMM CG 合成（`heads.py`）**：
   - 彻底消除按边展开巨型权重表 `W[pair_idx]` 的显存带宽瓶颈（在千原子莫尔超晶格上避免数 GB 中间张量分配），改为先在小元素对维度收缩后再按边收集；
   - 将静态 Clebsch-Gordan 合成张量移出 Equinox 参数树并存入进程级缓存 `_cached_flat_cg_spec`，既根除了 `optax.adamw` 权重衰减对冻结 CG 常数的侵蚀，又将 10+ 次逐阶四阶张量缩并融合为单次 `coeffs_flat @ cg_flat` 稠密矩阵乘法。
3. **静态分桶 `jax.vmap` 并行微批训练（`train.py`）**：在同一静态形状桶 `(max_nodes, max_edges)` 内通过 `--batch-size` 并行向量化多晶胞前向与反向传播，尾批使用全零掩码哑样本补齐，实现零重编译高 GPU 占用率。

## 4. 融合 mTACE + DeepH-E3 + xDeepH 的四象限磁性与 SOC 架构

### 4.1 零点光滑的磁矩径向与角向编码（`magnetic.py`）

原子磁矩 $\mathbf{m}_i \in \mathbb{R}^3$ 在非磁原子或顺磁极限 $\mathbf{m}_i \to \mathbf{0}$ 处若直接归一化 $\hat{\mathbf{m}}_i = \mathbf{m}_i / \|\mathbf{m}_i\|$ 会引发 $\nabla_{\mathbf{m}}\|\mathbf{m}\|$ 奇点。`GenerativeH` 采用两项零点无穷阶光滑（$C^\infty$）编码：
- **偏移切比雪夫磁矩径向基**：定义平方缩放变量 $\tilde{m}_i = 1 - 2\min(\|\mathbf{m}_i\|^2 / m_{\text{cut}}^2, 1) \in [-1, 1]$，采用无偏置偏移切比雪夫多项式 $T_n(\tilde{m}_i) - 1$，在 $\mathbf{m}_i = \mathbf{0}$ 处恒等于 $0$；
- **正则实心球谐函数（Regular Solid Harmonics）**：$\mathcal{R}^{(\ell)}(\mathbf{m}_i) = \|\mathbf{m}_i\|^\ell Y^{(\ell)}(\hat{\mathbf{m}}_i)$ 直接作为 $(m_{ix}, m_{iy}, m_{iz})$ 的 $\ell$ 次齐次笛卡尔多项式求值（偶 $\ell$ 注入 `sector 0` $[\texttt{2ee}, \texttt{4ee}]$，奇 $\ell$ 注入 `sector 3` $[\texttt{1eo}, \texttt{3eo}]$）。

### 4.2 有 SOC 锁合对称性 vs. 无 SOC 自旋-空间解耦对称性（`heads.py`）

遵循 xDeepH（*Nat. Comput. Sci.* 2023）与 mTACE（`arXiv:2608.16592v2` Sec. 4.3–4.4）的物理区分：

1. **有 SOC 磁性模式（`spinful_soc=True, magnetic=True`，$G_{\text{SOC}} = O(3)_{\text{space+spin}} \times \mathbb{Z}_2^{\mathcal{T}}$）**：
   自旋旋转与晶格空间旋转锁合。4 扇区主干网络同时演化 $t=+1$（`sectors 0:2`）与无偏置/去中心化归一化的 $t=-1$（`sectors 2:4`）特征流，输出头通过 `SpinorSOCConverter` 组合 `on_0e, on_1e, on_0o, on_1o` 四个旋量张量通道：
   - 满足联合空间-自旋正交/反演等变：$H(O\mathbf{r}, \det(O)O\mathbf{m}) = (U(O)\otimes D_{\text{orb}}(O)) H(\mathbf{r}, \mathbf{m}) (U(O)^\dagger \otimes D_{\text{orb}}(O)^\top)$；
   - 满足广义磁性时间反演恒等式：$H(\mathbf{r}, -\mathbf{m}) = \mathcal{T} H(\mathbf{r}, +\mathbf{m}) \mathcal{T}^{-1}$；
   - 在 $\mathbf{m} = \mathbf{0}$ 时时间奇扇区严格清零，自动退化至精确 Kramers 简并极限 $\mathcal{T} H(\mathbf{r}, \mathbf{0}) \mathcal{T}^{-1} = H(\mathbf{r}, \mathbf{0})$。
2. **无 SOC 磁性交换模式（`spinful_soc=False, magnetic=True`，$G_{\text{non-SOC}} = O(3)_{\text{space}} \times SO(3)_{\text{spin}} \times \mathbb{Z}_2^{\mathcal{T}}$）**：
   不存在相对论自旋-轨道锁合，自旋空间可独立于晶格空间做任意全局旋转 $R_s \in SO(3)_{\text{spin}}$：
   - 主干网络仅注入 $SO(3)_{\text{spin}}$ 不变内积 $\mathcal{M}_{ij}^{\text{non-SOC}} = \bigoplus_{\ell=1}^{L_{\text{mag}}} [\mathcal{R}^{(\ell)}(\mathbf{m}_i) \otimes \mathcal{R}^{(\ell)}(\mathbf{m}_j)]_{L=0}$（捕获海森堡 $\mathbf{m}_i \cdot \mathbf{m}_j$ 与双二次 $(\mathbf{m}_i \cdot \mathbf{m}_j)^2$ 交换调制），开销与 2 扇区非磁主干完全相同；
   - 输出头通过轨道等变交换耦合张量组合在位局域交换 $J_{\text{self}}(v_i)\tilde{\mathbf{m}}_i$、**配体近邻转移 Weiss 交换场** $J_{\text{Weiss}}(v_i)\sum_{j\in\mathcal{N}(i)} w_{ij}\tilde{\mathbf{m}}_j$（使 $\mathbf{m}_{\text{ligand}}=\mathbf{0}$ 的配体原子如 $\text{CrI}_3$ 中的 $\text{I}$ 自然获得近邻交换劈裂）、自旋极化跃迁 $(J_{\text{src}}\tilde{\mathbf{m}}_i + J_{\text{dst}}\tilde{\mathbf{m}}_j)$ 以及 $\mathcal{T}$-偶非共线自旋手性跃迁 $i J_{\text{cross}}(\widetilde{\mathbf{m}_i \times \mathbf{m}_j})\cdot\boldsymbol{\sigma}$；
   - 当所有磁矩沿 $z$ 轴共线排列 $\mathbf{m}_i = (0, 0, m_{iz})$ 时，$\mathbf{m}_i \times \mathbf{m}_j = \mathbf{0}$ 且 $\sigma_{x,y}$ 分量严格为零，输出自动精确退化为实数块对角矩阵 $\text{diag}(H^{\uparrow\uparrow}, H^{\downarrow\downarrow})$，与 ABACUS `nspin=2` 共线自旋极化 DFT 完全一致。
