# 开源原子基组周期性 DFT 软件评估与 ABACUS 接口规范

机器学习哈密顿量方法依赖实空间局域化的**原子中心轨道基组**（LCAO / NAO / GTO），因为只有局域原子基组下的 Kohn-Sham 哈密顿矩阵元 $H_{ij}(\mathbf{R}) = \langle \phi_{i,\mathbf{0}} | \hat{H}_{\text{KS}} | \phi_{j,\mathbf{R}} \rangle$ 才满足实空间近视性原理（Nearsightedness Principle）并在空间旋转下遵循有限维 Wigner-$D$ 变换规律（平面波基组不具备原子局域稀疏块结构）。

## 1. 现代开源周期性原子基组 DFT 软件横向对比

| 开源 DFT 软件 | 核心语言与并行硬件架构 | 原子轨道基组类型 | 稀疏度与截断特性 | 机器学习哈密顿量生态兼容性与适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| [**ABACUS**](https://github.com/deepmodeling/abacus-develop) | 现代 C++17，支持 MPI + OpenMP + CUDA/ROCm GPU 加速 | 严格空间截断数值原子轨道（NAO，如 `2s2p1d`）及平面波双基组 | 轨道在截断半径 $r_c$（如 $8\text{ Bohr}$）外严格为零，$S_{ij}(\mathbf{R}), H_{ij}(\mathbf{R})$ 天然具备紧凑稀疏块边界 | **GenerativeH 首选默认接口**：`out_mat_hs2 1` 原生导出稀疏 CSR 矩阵，支持 `calculation = get_S` 免 SCF 秒级生成大体系重叠矩阵及 SOC（`nspin=4`），与 DeepH / DeepModeling 生态无缝贯通 |
| [**PySCF (PBC)**](https://arxiv.org/pdf/1701.08223) | Python 前端 + 高性能 C 积分库（`libcint`）+ `GPU4PySCF` | 周期性高斯型轨道（GTO）与平面波密度拟合（GDF / RSGDF） | 高斯尾端渐近衰减，需配合距离阈值筛选 | 全电子与杂化泛函（HSE06 / B3LYP）乃至超越 DFT 方法精度极高，Python 原生内存交互便捷（参考 [DeepH-dock PySCF 接口](https://deeph-dock.readthedocs.io/en/latest/capabilities/compute/pyscf/demo.html)），但重元素周期大超胞开销高于 NAO |
| [**SIESTA (5.x)**](https://siesta-project.org/siesta/About/overview.html) | 现代模块化 Fortran，MPI + ELSI 稀疏求解器库 | 严格截断数值原子轨道（NAO）+ Kleinman-Bylander 模守恒赝势 | 极高实空间稀疏度，支持数千原子线性标度 DFT | 凝聚态二维材料、莫尔超晶格与纳米管模拟积累深厚，支持导出 `.HSX` 实空间稀疏矩阵并转换为标准 HDF5 |
| [**CP2K**](https://www.cp2k.org/) | Fortran + DBCSR 分布式块稀疏矩阵库 + CUDA/HIP GPU 加速 | 高斯与平面波混合基组（GPW / GAPW，如 MOLOPT 基组） | DBCSR 极速稀疏块代数，大体系分子动力学速度极快 | 极适合固液界面、电池电解液与周期性从头算分子动力学（AIMD）构型批量采样，输出高阶 `l >= 2` 球谐相位需额外做基组旋转对齐 |
| [**OpenMX**](https://www.openmx-square.org/) | C 语言（MPI + OpenMP），GPL 开源 | 严格截断数值赝原子轨道（PAO） | 严格实空间有限支集，内置共线/非共线自旋与重元素完全相对论 SOC | 早期 DeepH 与 xDeepH 磁性哈密顿量论文的经典基准软件，重元素拓扑绝缘体与二维磁性体系验证成熟，但近年现代 GPU 重构节奏慢于 ABACUS |
| [**GPAW (LCAO)**](https://arxiv.org/html/2310.14776v2) | Python + C + CuPy GPU 加速，深度集成 ASE | 投影缀加波（PAW）框架下的数值原子轨道（LCAO 模式） | 严格局域 NAO，天然集成于 Python 工作流 | 与 ASE 晶体构建和主动学习脚本同进程联动方便，但需额外处理 PAW 投影算子增广矩阵元约定 |

## 2. ABACUS 实球谐基组变换与单位严格对齐规范

在 `GenerativeH` 的 `generative_h.symmetry` 与 `generative_h.io.abacus` 模块中，已通过真实三维旋转 ABACUS 自洽计算将基组旋转误差校验至 $< 10^{-7}\text{ eV}$（受限于实空间积分网格精度的理论下限）：

1. **磁量子数排列与 Condon-Shortley 相位**：
   - 标准物理实球谐函数（及 `GenerativeH` 内部表示）在同一角动量壳层 $l$ 内按 $m = -l, -l+1, \dots, 0, \dots, +l$ 排序（例如 $l=1$ 对应 $(p_y, p_z, p_x)$）。
   - ABACUS 内部按 $m = 0, +1, -1, +2, -2, \dots, +l, -l$ 排序，且相差 $(-1)^m$ 的 Condon-Shortley 相位因子。
   - `abacus_orbital_perm_and_phase` 自动生成精确置换索引 `[2l, 2l-2, ..., 0, 1, 3, ..., 2l-1]` 与相位向量 `(-1)^m`，同时提供逆变换 `standard_to_abacus_block` 以便将预测哈密顿量写回 ABACUS 格式。
2. **能量与长度单位**：
   - ABACUS 导出的 `data-HR-sparse_SPIN*.csr` 矩阵元单位为 **Rydberg (Ry)**，`GenerativeH` 加载时统一乘以 `RY_TO_EV = 13.605698` 转换为 **eV**；重叠矩阵 `data-SR-sparse_SPIN0.csr` 无量纲。
   - 晶格常数与原子坐标统一转换为 **Å**（`BOHR_TO_ANGSTROM = 0.529177`）。
3. **截断半径选取准则**：
   - 若数值原子轨道径向截断为 $r_{\text{orb}}$（例如碳原子 `C_gga_8au_100Ry_2s2p1d.orb` 的 $r_{\text{orb}} = 8.0\text{ Bohr} \approx 4.233\text{ \AA}$），由于非局域赝势投影算子 $\langle \phi_{i,\mathbf{0}} | \beta_k \rangle \langle \beta_k | \phi_{j,\mathbf{R}} \rangle$ 的桥接耦合，非零哈密顿矩阵元最大距离略大于 $2 r_{\text{orb}} \approx 8.47\text{ \AA}$（实测石墨烯最大非零距离为 $8.52\text{ \AA}$）。因此默认设置 `cutoff = 8.7` Å 可 100% 覆盖全部非零矩阵块。

## 3. 周期性 Bloch 能带广义本征值求解

预测得到原胞在位块 $H_{ii}(\mathbf{0})$ 与跨晶胞边块 $H_{ij}(\mathbf{R})$ 后，结合免自洽解析计算得到的重叠矩阵 $S_{ij}(\mathbf{R})$，对任意分数坐标波矢 $\mathbf{k}_{\text{frac}} = (k_1, k_2, k_3)$ 组装 Bloch 矩阵：

$$
H_{i\alpha, j\beta}(\mathbf{k}) = \delta_{ij} H_{ii;\alpha\beta}(\mathbf{0}) + \sum_{\mathbf{R}} e^{+i 2\pi \mathbf{k}_{\text{frac}} \cdot \mathbf{R}} H_{ij;\alpha\beta}(\mathbf{R}), \qquad S_{i\alpha, j\beta}(\mathbf{k}) = \delta_{ij} S_{ii;\alpha\beta}(\mathbf{0}) + \sum_{\mathbf{R}} e^{+i 2\pi \mathbf{k}_{\text{frac}} \cdot \mathbf{R}} S_{ij;\alpha\beta}(\mathbf{R})
$$

随后在 `complex128` 双精度下求解广义厄米本征方程：

$$
H(\mathbf{k}) \mathbf{v}_{n\mathbf{k}} = \varepsilon_{n\mathbf{k}} S(\mathbf{k}) \mathbf{v}_{n\mathbf{k}}
$$

`generative_h.physics.band` 同时提供基于 SciPy `eigh` 的标准求解器 `compute_band_structure` 与基于 Cholesky 白化变换 $S(\mathbf{k}) = L L^\dagger \implies \tilde{H}(\mathbf{k}) = L^{-1} H(\mathbf{k}) L^{-\dagger}$ 的端到端 JAX 可微求解器 `solve_bloch_bands_jax`，可直接用于后续能带监督微调或费米面附近电子性质的自动微分优化。
