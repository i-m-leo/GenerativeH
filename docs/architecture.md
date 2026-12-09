# GenerativeH 数学架构与等变框架技术设计文档

本文档系统阐述 **GenerativeH** 的群表示论架构设计、局部坐标 $O(2)$ 满群宇称守恒机制、双模式激活函数权衡、自旋轨道耦合（SOC）扩展契约，以及面向等变哈密顿量神经网络的编程语言与机器学习框架对比选型。

## 1. 等变神经网络编程语言与计算框架选型评估

在构建高阶球谐张量（$s, p, d, f$ 轨道要求内部角动量阶次 $L_{\max} = 4 \sim 6$）与周期性晶体稀疏块哈密顿量学习框架时，主流量产方案包括 **Python + JAX (`Equinox` + `e3nn-jax`)**、**Python + PyTorch (`e3nn`)**、**Julia (`Zygote` / `Lux.jl`)** 以及 **Rust / C++**：

| 语言与技术栈 | 编译优化与算子融合能力 | 等变张量与物理生态成熟度 | 自动微分与高阶导数（力/声子/能带微分） | 综合定位与适用性 |
| :--- | :--- | :--- | :--- | :--- |
| **Python + JAX (`Equinox` + `e3nn-jax`)** | XLA 全图编译器将细粒度局部坐标旋转、Clebsch-Gordan 缩并与 `segment_sum` 自动融合为单一 GPU Kernel，彻底消除 Python 调度开销 | [`e3nn-jax`](https://github.com/e3nn/e3nn-jax) 原生提供不可约表示原语，清华大学 DeepH 团队最新一代 [`deepx-pack`](https://pypi.org/project/deepx-pack/) 与 `AI2DFT-JAX` 已全面转向此栈 | 函数式 PyTree 天然契合 `vmap`、`grad`、`jvp/vjp` 及广义本征值隐函数微分（DFPT 声子与能带解析导数） | **GenerativeH 首选架构**：兼顾数学表达简洁性与接近手写 CUDA 的 XLA 运行效率 |
| **Python + PyTorch (`e3nn`)** | `torch.compile` 对动态图与高阶自定义张量积支持持续改善，但细粒度小矩阵循环仍易受限于 Kernel 启动开销 | [`equiformer_v3`](https://github.com/atomicarchitects/equiformer_v3) 与 [`DeepH-E3`](https://github.com/Xiaoxun-Gong/DeepH-E3) 原始参考实现所在地，社区用户基数最大 | 一阶反向传播成熟，但高阶混合导数与复数本征分解自定义伴随略显繁琐 | 适合复用既有 PyTorch 预训练权重或需要动态图逐行交互调试的场景 |
| **Julia (`Lux.jl` / `Zygote.jl`)** | LLVM 原生即时编译在数值线性代数循环上性能极佳 | 早期电子结构可微编程曾做过深入探索，但高阶 $SO(2)/O(3)$ 等变图网络开源生态相对小众 | `Zygote.jl` 在大型嵌套图结构、原地数组更新与 GPU 显存复用上存在编译耗时与稳定性瓶颈 | 适合纯数值算法原型，不建议作为现代大模型训练主栈 |
| **Rust / C++ (`Burn` / `LibTorch`)** | 具备极致的底层内存控制与无运行时部署能力 | 缺乏成熟的符号化高阶球谐/Clebsch-Gordan 自动微分生态，需从零维护大量底层算子 | 自动微分表达灵活性远逊于 JAX 与 PyTorch | 适合作为推理侧稀疏矩阵组装或高性能 MPI 对角化后端扩展 |

基于上述评估，**Python 依然是当前等变神经网络研发与训练的最优宿主语言**，而在 Python 生态内部，**`JAX + Equinox + e3nn-jax`** 在小矩阵密集型局部坐标旋转与本征值可微物理耦合上展现出显著的编译融合优势。

## 2. 局部坐标 $O(2)$ 满群 $O(3)$ 宇称等变线性层（`O2Linear`）

### 2.1 为什么朴素 $SO(2)$ 线性层不足以描述 DFT 哈密顿量？

在分子势能面预测中，目标为标量能量 $E$（$0e$）与极矢量力 $\mathbf{F}$（$1o$），内部特征往往仅需保留自然空间宇称 $p = (-1)^l$。然而在原子轨道基组 DFT 哈密顿量预测中，两个原子轨道壳层 $(l_1, p_1 = (-1)^{l_1})$ 与 $(l_2, p_2 = (-1)^{l_2})$ 的外积分解为：

$$
(l_1, p_1) \otimes (l_2, p_2) = \bigoplus_{L=|l_1-l_2|}^{l_1+l_2} \big(L,\; (-1)^{l_1 + l_2}\big)
$$

当 $l_1 + l_2 - L$ 为奇数时（例如 $p \otimes p = 1o \otimes 1o = 0e \oplus \mathbf{1e} \oplus 2e$ 中的 $\mathbf{1e}$ 赝矢量，以及 $p \otimes d = 1o \otimes 2e = 1o \oplus \mathbf{2o} \oplus 3o$ 中的 $\mathbf{2o}$ 赝张量），其空间反演宇称满足 $p = -(-1)^L$。若网络不严格追踪空间反演宇称或无法由几何构型激发赝张量通道，将导致中心反演对称性破缺或非对角角动量耦合块缺失。

### 2.2 镜面约化宇称 $\sigma = p(-1)^l$ 路由定理

将局部标架的 $z'$ 轴对齐至键矢量 $\hat{\mathbf{r}}_{ij} = (0, 0, 1)$ 时，保持键轴不变的最大正交稳定子群并非仅包含平面旋转 $SO(2)$，而是完整的二维正交群 $O(2) = SO(2) \rtimes \{I, M_{y'}\}$，其中 $M_{y'}: (x', y', z') \mapsto (x', -y', z')$ 为跨 $x'z'$ 平面的镜面反射（$\det M_{y'} = -1$）。

在标准物理实球谐基组（$z$ 轴极轴，$m = -l, \dots, +l$）下，定义约化镜面特征标 $\sigma \equiv p \cdot (-1)^l \in \{+1, -1\}$，则 $M_{y'}$ 在任意不可约表示 $(l, p)$ 上的精确作用为：
- 当 $m = 0$ 时，$D^{(l,p)}_{0, 0}(M_{y'}) = \sigma$；
- 当 $m > 0$ 时，在 $(+m, -m)$ 二维子空间上，$D^{(l,p)}_{(\pm m)}(M_{y'}) = \sigma \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$。

对比平面 $SO(2)$ 等变 $2 \times 2$ 权重块 $W_m = \begin{pmatrix} w_r & -w_i \\ w_i & w_r \end{pmatrix}$ 与 $\text{diag}(1, -1)$ 的对易/反对易关系：
1. **实部对角项 $w_r I_2$** 与 $\text{diag}(1, -1)$ **严格对易**，因此耦合相同约化宇称（$\sigma_{\text{out}} = \sigma_{\text{in}}$）；
2. **虚部反对称项 $w_i \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}$** 与 $\text{diag}(1, -1)$ **严格反对易**，因此精确翻转约化宇称（$\sigma_{\text{out}} = -\sigma_{\text{in}}$）！

据此，`GenerativeH` 将所有等变特征统一组织为形状 `(C, 2, (L_max + 1)^2)`（中间维度 `0` 对应 $\sigma = +1$，`1` 对应 $\sigma = -1$）。在不增加任何参数量与浮点运算量的前提下，仅由初始自然宇称几何球谐特征出发，经多键非共线消息传递即可严格生成全部赝张量通道，并在单元测试中达到 `< 1e-13` 的满群 $O(3)$ 旋转+反演等变精度。

## 3. EquiformerV3 核心算子融合与双模式激活权衡

- **无奇点多项式 Wigner-$D$ 递推（`symmetry.py`）**：利用物理坐标系与 `e3nn-jax` 坐标系间的正交循环置换矩阵 $C$（将物理 $(x, y, z)$ 映射至 $(y, z, x)$），一阶表示精确简化为 $D^{(1o)}_{\text{phys}}(R) = C R C^\top$，高阶表示由预计算等距 Clebsch-Gordan 张量 $\tilde{C}_l = \sqrt{2l+1}\, C^{l}_{l-1, 1}$ 多项式递推获得，彻底规避极轴欧拉角奇点。
- **跨阶次合并等变归一化（`EquivariantMergeLayerNorm`）**：仅对真标量 $(\sigma = +1, l = 0)$ 减去通道均值，并在全体 $(\sigma, l, m)$ 上按阶次平衡权重 $\frac{1}{2(L_{\max}+1)(2l+1)}$ 计算单一共享均方根进行缩放，保留不同角动量阶次间的物理幅值比例。
- **平滑截断多头注意力（`SO2MultiHeadVertexAttention`）**：采用五阶多项式平滑截断包络 $u(d_{ij}/R_c)$ 直接加权注意力指数项与边残差输出，保证原子跨过截断球面 $R_c$ 时哈密顿量对原子坐标二阶连续可微。
- **双模式激活函数（`activation.py`）**：
  - `strict`（默认）：利用各阶等变特征的不变量内积 $\langle \mathbf{x}^{(1)}_{c,\sigma,l}, \mathbf{x}^{(2)}_{c,\sigma,l} \rangle / \sqrt{2l+1}$ 调制每阶 `Sigmoid` 门控并与标量 `SwiGLU` 合并，具备机器精度连续旋转对称性，从而确保高对称晶体能带简并点（如石墨烯 $K$ 点狄拉克锥）绝不产生数值劈裂。
  - `s2`：投影至球面高斯-勒让德求积网格执行逐点 `SwiGLU-S²` 非线性耦合（隐式包含高达 $2L_{\max}$ 阶多体角向张量积），并通过偶数方位角采样点保证反演网格自同构 $\mathcal{G} = -\mathcal{G}$，严格保持空间反演对称性。

## 4. Wigner-Eckart 厄米输出头与自旋轨道耦合（SOC）接口

在周期性晶体多重图中，每条有向晶格边 $e = (i, j, \mathbf{R})$ 均预先建立共轭边索引 $\bar{e} = (j, i, -\mathbf{R})$。输出头经正交 Clebsch-Gordan 合成张量重构出轨道块 $\hat{H}_{ii}(\mathbf{0})$ 与 $\hat{H}_{ij}(\mathbf{R})$ 后，执行代数厄米对称化：

$$
H_{ii}(\mathbf{0}) = \frac{1}{2}\Big(\hat{H}_{ii}(\mathbf{0}) + \hat{H}_{ii}(\mathbf{0})^\dagger\Big), \qquad H_{ij}(\mathbf{R}) = \frac{1}{2}\Big(\hat{H}_{ij}(\mathbf{R}) + \hat{H}_{ji}(-\mathbf{R})^\dagger\Big)
$$

当开启 `spinful_soc=True` 时，`SpinorSOCConverter` 将自旋 $\frac{1}{2} \otimes \frac{1}{2}^* \cong 0e \oplus 1e$ 按时间反演算符 $\mathcal{T} = -i\sigma_y \mathcal{K}$ 严格分级为实数张量通道：
- 时间反演偶通道（`t = +1`，非磁 SOC 体系）：$\text{Re}(c_0) \sim 0eE$ 与 $\text{Im}(c_y, c_z, c_x) \sim 1eE$；
- 时间反演奇通道（`t = -1`，磁性体系 `magnetic=True`）：$\text{Im}(c_0) \sim 0eO$ 与 $\text{Re}(c_y, c_z, c_x) \sim 1eO$。

由此重构的复数 $2N_{\text{orb}} \times 2N_{\text{orb}}$ 矩阵块在单元测试中同时满足复厄米性、$\mathcal{T} H \mathcal{T}^{-1} = H$ 时间反演不变性以及 $SU(2) \times O(3)$ 联合自旋-轨道旋转等变性。
