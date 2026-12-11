# 开源原子基组周期性 DFT 软件评估与 ABACUS 接口规范

机器学习哈密顿量方法依赖实空间局域化的**原子中心轨道基组**（LCAO / NAO / GTO），因为只有局域原子基组下的 Kohn-Sham 哈密顿矩阵元 $H_{ij}(\mathbf{R}) = \langle \phi_{i,\mathbf{0}} | \hat{H}_{\text{KS}} | \phi_{j,\mathbf{R}} \rangle$ 才满足实空间近视性原理（Nearsightedness Principle）并在空间旋转下遵循有限维 Wigner-$D$ 变换规律（平面波基组不具备原子局域稀疏块结构）。

## 1. 现代开源周期性原子基组 DFT 软件横向对比

| 开源 DFT 软件 | 核心语言与并行硬件架构 | 原子轨道基组类型 | 稀疏度与截断特性 | 机器学习哈密顿量生态兼容性与适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| [**ABACUS**](https://github.com/deepmodeling/abacus-develop) | 现代 C++17，支持 MPI + OpenMP + CUDA/ROCm GPU 加速 | 严格空间截断数值原子轨道（NAO，如 `2s2p1d`、`4s2p2d1f`） | 轨道在截断半径 $r_c$ 外严格为零，$S_{ij}(\mathbf{R}), H_{ij}(\mathbf{R})$ 天然具备紧凑稀疏块边界 | **GenerativeH 首选默认接口**：`out_mat_hs2 1` 原生导出 `nspin=1, 2, 4` 稀疏 CSR 矩阵，支持 `calculation = get_S` 免 SCF 秒级生成大体系重叠矩阵，与 DeepH / DeepModeling 生态无缝贯通 |
| [**OpenMX**](https://www.openmx-square.org/) | C 语言（MPI + OpenMP），GPL 开源 | 严格截断数值赝原子轨道（PAO） | 严格实空间有限支集，内置共线/非共线自旋与重元素完全相对论 SOC | DeepH、DeepH-E3 与 xDeepH 磁性超晶格及转角莫尔体系（如转角 $\text{MoTe}_2$）经典基准软件；`symmetry.py` 内置 `openmx_to_standard_block` 精确基组置换工具 |
| [**PySCF (PBC)**](https://arxiv.org/pdf/1701.08223) | Python 前端 + 高性能 C 积分库（`libcint`）+ `GPU4PySCF` | 周期性高斯型轨道（GTO）与平面波密度拟合（GDF / RSGDF） | 高斯尾端渐近衰减，需配合距离阈值筛选 | 全电子与杂化泛函（HSE06 / B3LYP）精度极高，Python 原生内存交互便捷，适合分子晶体与高精度杂化泛函基准 |
| [**SIESTA (5.x)**](https://siesta-project.org/siesta/About/overview.html) | 现代模块化 Fortran，MPI + ELSI 稀疏求解器库 | 严格截断数值原子轨道（NAO）+ Kleinman-Bylander 模守恒赝势 | 极高实空间稀疏度，支持数千原子线性标度 DFT | 二维材料与莫尔超晶格模拟积累深厚，支持导出 `.HSX` 实空间稀疏矩阵并转换为标准 HDF5 |
| [**CP2K**](https://www.cp2k.org/) | Fortran + DBCSR 分布式块稀疏矩阵库 + CUDA/HIP GPU 加速 | 高斯与平面波混合基组（GPW / GAPW，如 MOLOPT 基组） | DBCSR 极速稀疏块代数，大体系分子动力学速度极快 | 极适合固液界面与周期性从头算分子动力学（AIMD）构型批量采样 |
| [**GPAW (LCAO)**](https://arxiv.org/html/2310.14776v2) | Python + C + CuPy GPU 加速，深度集成 ASE | 投影缀加波（PAW）框架下的数值原子轨道（LCAO 模式） | 严格局域 NAO，天然集成于 Python 工作流 | 与 ASE 晶体构建和主动学习脚本同进程联动方便 |

## 2. ABACUS / OpenMX 实球谐基组变换、自旋模式（`nspin=1, 2, 4`）与磁矩规范

在 `GenerativeH` 的 `generative_h.symmetry` 与 `generative_h.io.abacus` 模块中，完整支持非磁、共线自旋极化与非共线/SOC 三类 DFT 计算输出：

1. **磁量子数排列与相位对齐**：
   - **GenerativeH 标准物理实球谐基组**：同一角动量壳层 $l$ 内按 $m = -l, -l+1, \dots, 0, \dots, +l$ 排序（如 $l=1$ 为 $(p_y, p_z, p_x)$，$l=2$ 为 $(d_{xy}, d_{yz}, d_{z^2}, d_{xz}, d_{x^2-y^2})$）。
   - **ABACUS 基组变换（`abacus_to_standard_block` / `standard_to_abacus_block`）**：将 ABACUS 内部 $m = 0, +1, -1, \dots, +l, -l$ 排序与 $(-1)^m$ Condon-Shortley 相位精确双向转换。
   - **OpenMX 基组变换（`openmx_to_standard_block`）**：支持 $s, p, d, f$（$l \le 3$）壳层无相位正交重排，与 `DeepH-dock` 标准 HDF5 格式一致。
2. **三类自旋模式与磁矩 I/O（`io/abacus.py`）**：
   - **`nspin = 1`（无自旋非磁）**：读取 `data-HR-sparse_SPIN0.csr` 与 `data-SR-sparse_SPIN0.csr`，输出实数块 $(d_i, d_j)$。
   - **`nspin = 2`（共线自旋极化磁性，无 SOC）**：同时读取 `data-HR-sparse_SPIN0.csr`（自旋向上 $H^{\uparrow\uparrow}$）与 `data-HR-sparse_SPIN1.csr`（自旋向下 $H^{\downarrow\downarrow}$），组装为自旋主序块对角矩阵 $\begin{pmatrix} H^{\uparrow\uparrow} & 0 \\ 0 & H^{\downarrow\downarrow} \end{pmatrix}$，自动匹配 `GenerativeH` 的无 SOC 磁性交换模式（`spinful_soc=False, magnetic=True`）。
   - **`nspin = 4`（非共线自旋 / 强自旋轨道耦合 SOC）**：将 ABACUS 交错自旋-轨道排序 `(orb, 2)` 重排为标准自旋块排序 $\begin{pmatrix} H^{\uparrow\uparrow} & H^{\uparrow\downarrow} \\ H^{\downarrow\uparrow} & H^{\downarrow\downarrow} \end{pmatrix}$，匹配非磁 SOC（`spinful_soc=True, magnetic=False`）或磁性 SOC（`spinful_soc=True, magnetic=True`）。
   - **原子磁矩解析与持久化**：`parse_abacus_running_log` 自动解析 `running_scf.log` 中的共线或非共线三分量原子磁矩（单位 $\mu_{\text{B}}$），并在 DeepH HDF5 `info.json` 中通过 `"magnetic_moments_bohr_mag"` 字段双向保存与加载；对于异质多元素体系（如 $\text{MoTe}_2$ 或 $\text{CrI}_3$），各元素对有效子块紧凑存放于左上角 `[:d_i, :d_j]`（含自旋时为 `[:2d_i, :2d_j]`）。
3. **能量与长度单位**：
   - ABACUS `CSR` 哈密顿矩阵元由 **Rydberg (Ry)** 自动乘以 `RY_TO_EV = 13.605698` 转换为 **eV**；晶格与坐标统一为 **Å**。

## 3. 周期性 Bloch 能带广义本征值求解

预测得到原胞在位块 $H_{ii}(\mathbf{0})$ 与跨晶胞边块 $H_{ij}(\mathbf{R})$ 后，结合免自洽解析计算得到的重叠矩阵 $S_{ij}(\mathbf{R})$（对异质多元素体系通过 `site_norbs` 精确切片各原子有效轨道维数），对任意分数坐标波矢 $\mathbf{k}_{\text{frac}} = (k_1, k_2, k_3)$ 组装紧致无冗余的 Bloch 矩阵：

$$
H_{i\alpha, j\beta}(\mathbf{k}) = \delta_{ij} H_{ii;\alpha\beta}(\mathbf{0}) + \sum_{\mathbf{R}} e^{+i 2\pi \mathbf{k}_{\text{frac}} \cdot \mathbf{R}} H_{ij;\alpha\beta}(\mathbf{R}), \qquad S_{i\alpha, j\beta}(\mathbf{k}) = \delta_{ij} S_{ii;\alpha\beta}(\mathbf{0}) + \sum_{\mathbf{R}} e^{+i 2\pi \mathbf{k}_{\text{frac}} \cdot \mathbf{R}} S_{ij;\alpha\beta}(\mathbf{R})
$$

随后在 `complex128` 双精度下求解广义厄米本征方程 $H(\mathbf{k}) \mathbf{v}_{n\mathbf{k}} = \varepsilon_{n\mathbf{k}} S(\mathbf{k}) \mathbf{v}_{n\mathbf{k}}$。`generative_h.physics.band` 同时提供 SciPy `eigh` 标准求解器 `compute_band_structure` 与基于 Cholesky 白化的端到端 JAX 可微求解器 `solve_bloch_bands_jax`。
