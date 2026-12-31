# 声子与材料计算进阶实操

[教程目录](README.md) · [直接 CLI、JSON 与 Python API](entry_points.md) · [公开子功能](public_subfunctions.md)

本章按专题汇总 17 个高频进阶设置（Tier 2 · Option B），补齐主教程 01–18 章之外的实用“拨盘”：极性晶体非解析修正（NAC）、跨代码 IFC2/IFC3 移交、随机与 MD 有限温 TDEP、有压 QHA、各向异性 MD 变胞、7 类 Monte Carlo 分支、低维二维结构搜索、高维弹性/拉伸/滑移/NEB/SSCHA 细项开关等。每节给出关键参数、运行命令、结果判读与常见边界限制。

## 17 项进阶专题总览与选型表

```{tabularcolumns} \X{24}{100}\X{38}{100}\X{38}{100}
```

| 专题方向 | 代表算例路径 | 核心开关与检查量 |
| --- | --- | --- |
| 极性晶体声子（NAC） | `examples/phonon_AlN/task.json` | `nac_born_file`、`nac_direction`、Γ 点 LO–TO 劈裂 |
| 力常数移交（IFC2/IFC3） | `examples/anharmonic_diamond/protocol/task.in` | `input_fc2_file`、`input_fc3_file`、`output_fc3_file` |
| 随机与 MD TDEP | `examples/tdep_diamond/stochastic_300.json`、`tdep_Ar` | `phonon_method = tdep`、`tdep_mode`、`tdep_samples` |
| 声子投影、速度与 ADP | `examples/phonon_Si/protocol/task.in` | `select_species`、`calculate_velocity`、`calculate_adp` |
| 完美/缺陷声子反折叠 | `examples/unfolding_graphene`、`unfolding_Ar_vacancy` | `reference_primitive`、周期权重守恒 |
| 有压 QHA 与 EOS 稳定支 | `examples/qha_Al`、`eos_diamond` | `pressures_gpa`、等温 $V_{\rm eq}(P,T)$ 反演 |
| MD 系综、变胞与续跑 | `examples/md_Ar/protocol/task.in` | `cell_mode`（`isotropic` / `anisotropic` / `flexible` / `normal`）、`--resume` |
| 七类 MC 分支 | `examples/mc_CuAu`、`mc_FeNi` | `sa`、`canonical`、`sgcmc`、`pt`、`ga`、`kmc`、`wang_landau` |
| 2D/低维 Crystor | `examples/crystor_MoS2/task.in` | `lattice_dim = 2D`、`relax_axes = xy`、配位复核 |
| 微调、松弛、弹性、拉伸、滑移、NEB、SSCHA、单点、共存 | 对应 01–18 章主算例 | 各任务高频进阶开关对照与限制边界 |

---

## 极性晶体声子 · 在 AlN 中开启非解析修正

**物理直觉**：极性晶体的纵向光学（LO）振动会诱发宏观静电场，在长波极限 $q \to 0$ 处提供额外恢复力，造成著名的 **LO–TO 劈裂**。这种劈裂的大小取决于你沿着哪一个倒格方向趋近 $\Gamma$ 点。Born 有效电荷张量刻画原子位移诱发的电极化，高频介电张量刻画电子屏蔽。

算例输入：`examples/phonon_AlN/task.json`（取自 `benchmark/phonon_wang_nac/results/transfer`）。

```{tabularcolumns} \X{26}{100}\X{28}{100}\X{46}{100}
```

| 输入字段 | AlN 示例取值 | 必核对事项 |
| --- | --- | --- |
| `input_structure` | `POSCAR.primitive` | 原胞中元素种类与原子质量顺序 |
| `input_fc_file` | `FORCE_CONSTANTS.in` | 外部导入 IFC2 单位必须为 `eV/Å²` |
| `ifc_supercell_file` | `POSCAR` | 超胞原子顺序须与 IFC2 行列严格一致 |
| `nac_born_file` | `BORN_EFFECTIVE_CHARGES.in` | 含静电介电张量及逐原子 Born 有效电荷张量 |
| `nac_direction` | `[1,0,0]` | 趋近 $\Gamma$ 点的原胞倒格坐标方向 |

先执行 `canvas --run task.json --validate-only` 预检，再把输出路径改到新目录运行即可直接读取归档 IFC2 计算频谱；若要对照关闭 NAC 的参考曲线，移除 `nac_born_file` 与 `nac_direction` 并保持原网格不变。归档验证路径下，上端 $\Gamma$ 光学支频率从 `21.51 THz` 跃升至 **`26.89 THz`**（与参考频率之差约 `7.93 × 10^-7 THz`）。下图展示导入工作流的 $\Gamma$ 至 Q1 路径色散。

<!-- practice-figure:aln_nac -->

## 力常数移交 · IFC2 和 IFC3

算例输入：`examples/anharmonic_diamond/protocol/task.in`。

要复用 Phonopy/Phono3py 或历史 CANVAS 任务生成的力常数，把 `output_fc_file` 指向文本、HDF5 或原生 NPZ 路径，并始终**成套保留原胞、超胞、整数超胞矩阵与元素次序**。切忌把一次微扰位移后的构型误作完美超胞参考。

在 `[anharmonic]` 节中同时传入已有 IFC2 与 IFC3 文件及对应超胞：

```ini
[anharmonic]
auto_relax = false
input_fc3_file = calculation_force_constants_3rd.npz
fc3_supercell_file = fc3_supercell.POSCAR
input_fc2_file = fc2.hdf5
fc2_supercell_file = fc2_supercell.POSCAR
output_fc3_file = transferred_fc3.hdf5
```

原始 NPZ 归档在 `benchmark/tutorial_runs/anharmonic_diamond/run02/calculation`。两套张量完整导入时可跳过对应求力步骤；若与 Phono3py 互传，务必核对紧凑/完整张量布局、原子顺序及单位，并用相同 q 路径复核 $\Gamma$ 点声学零频平移模。

## 随机 TDEP 与 MD TDEP

算例输入：`examples/tdep_diamond/stochastic_300.json`、`examples/tdep_Ar/task.json`。

当材料在高温下出现强非谐或零温虚频时，有限位移得到的谐力常数不再适用。**温度依赖有效势**（TDEP）在目标温度 $T$ 采集一组原子位移与受力的快照，最小二乘拟合出最贴合该温度热涨落的有效 IFC2。`stochastic` 分支从谐参考正则分布独立抽样（相关性低、易控）；`md` 分支从已平衡轨迹取帧（自动包含强非谐关联，但须注意帧间隔去相关）。

运行 `canvas --run stochastic_300.json`（同目录的 `fd.json` 与 `stochastic_900.json` 分别对应 0.00 K 有限位移与 900.00 K 随机采样；输入使用 `reference.POSCAR` 与 MACE-MH-1 `omat_pbe` head）。新输入 `[phonon]` 段核心设置如下：

```ini
[phonon]
phonon_method = tdep
tdep_mode = stochastic
temperature_k = 300
supercell_matrix = [2, 2, 2]
qpoint_mesh = [12, 12, 12]
smearing_method = tetrahedron
tdep_samples = 40
tdep_sampling_method = canonical
tdep_symmetrize = true
tdep_random_seed = 42
auto_relax = false
```

查看 `benchmark/phonon_tdep_diamond/summary.json` 时，必须同时核对拟合残差、DOS 积分和 $\Gamma$ 光学频率：归档 0.00 K 有限位移为 **`37.30 THz`**，300.00 K 与 900.00 K 随机 TDEP 分别为 **`37.44 THz`** 与 **`37.65 THz`**（两组有限温均为 `single_pass`）。判断温度趋势前须检查抽样数、势模型与热膨胀体积敏感性。

<!-- practice-figure:tdep_diamond -->

MD 分支以 15.00 K LJ Ar 为例，从仓库根目录运行 `canvas --run examples/tdep_Ar/task.json`（平衡 4 步、采样 16 帧）。该短例用于跑通拟合流程；研究级温度趋势须在同一势与参考体积下分别收敛平衡时长、保存间隔与样本数。

## 声子路径、简并、投影、群速度与位移

算例输入：`examples/phonon_Si/protocol/task.in`（承接 [08_phonon.md](08_phonon.md)）。

- **简并度与投影**：把 `*_phonon_band.dat` 的 q 坐标对齐 `*_phonon_modes_irreps.txt`；元素投影设 `select_species=Si`，同元素不等价位点改用 `select_atoms = 1 ; 2`，并在 $\Gamma$ 邻近对简并子空间求和检查权重。
- **DOS 展宽对照**：开启 `calculate_dos=true`，保持网格不变对比 `gaussian`（展宽单位 THz）与 `tetrahedron` 积分曲线。
- **群速度与 ADP**：非极性 Si 开启 `calculate_velocity=true` 后可与相邻 q 点色散斜率核对；热位移参数设 `calculate_adp=true` 及显式温度网格。**源码限制**：群速度暂不支持与 NAC 组合，ADP 暂不支持与 NAC 或自定义质量组合。

## 完美晶体与缺陷反折叠

算例输入：`examples/unfolding_graphene/protocol/task.in`、`examples/unfolding_Ar_vacancy/workflow.json`。

完美超胞反折叠（参见 [12_unfolding.md](12_unfolding.md)）中，核查重点是所有等价原胞波矢的投影权重之和及连续 KDOS 与布里渊区积分 DOS 的区分。缺陷分支从根目录运行 `canvas --run examples/unfolding_Ar_vacancy/workflow.json`：单个空位导致各 q 点总谱权重按占位比例缩放，积分 DOS 降至 **`2.63 states/原胞`**（详情见节点输出 `unfold_phonon_unfolding_report.txt`）。

迁移到其他缺陷体系时，通过 Python 入口 `PhononUnfoldingEngine(fc_data, parameters, reference_primitive=host)` 传入完美母相原胞，保留含缺陷的 `fc_data.primitive` 与 IFC 超胞。仅当只有方形 $\Gamma$ Hessian 时，只应读取与超胞共格的离散 q 点（例如 6×6×1 超胞对应 36 个共格 q）；想得到物理连续色散与体积分 DOS，必须提供周期像分辨的力常数。

## 有压 QHA 与 EOS 稳定支

算例输入：`examples/qha_Al/protocol/task.in`、`examples/eos_diamond/protocol/task.in`。

在 [10_qha.md](10_qha.md) 已有体积网格下，在 `[qha]` 节添加 `pressures_gpa = [0, 1, 2]`，程序对每个目标压力最小化 Gibbs 自由能求解平衡体积：

$$
V_{\mathrm{eq}}(P,T)=\underset{V}{\operatorname{arg\,min}}\,[F(V,T)+PV]
$$ (eq-pressure-min)

核查三件事：平衡体积是否严格落在采样区间内部（切勿外推）、体模量是否为正、等温压缩曲线是否随压力单调缩小。下图由既有 $F(V, T)$ 后处理生成，数据保存在 qha_pressure.json (本地归档 `manual/_static/results/manual/subfunctions/qha_pressure.json`)。

<!-- practice-figure:qha_pressure -->

对静态 [EOS 教程](02_eos.md)，压力反演时应检查目标体积处于哪一段连续稳定分支，并同时对比压缩侧与膨胀侧的拟合残差。

## MD 系综、各向异性变胞和续跑

算例输入：`examples/md_Ar/protocol/task.in`（承接 [13_md.md](13_md.md)）。

先用 NVE 检查能量漂移，再切 `ensemble_type=nvt_langevin` 确认温度起伏后截取平衡段。恒压/恒焓选用 `npt_mtk` 或 `nph_pr`（`pressure_gpa` 指定目标压；NPH 初温仅用于初始化速度，须检查扩展守恒量）。四种 `cell_mode` 的适用边界如下：
- `isotropic`：三轴等比例缩放（立方晶体体相）；
- `anisotropic`：独立调整各轴长度（正交/非立方晶体）；
- `flexible`：允许剪切变形（相变或非对称晶胞）；
- `normal`：锁定前两晶格矢量张成的面内面积、仅沿法向变胞（要求第 3 矢量平行法向，专为 [18_coexistence.md](18_coexistence.md) 固液共存设计）。

启用检查点续跑时保留参数、结构与势文件，在原目录执行 `canvas task.in --resume`，并在离线分析前检查拼接处有无重复帧。

## 七类 Monte Carlo 操作

算例输入：`examples/mc_CuAu/protocol/task.in` 与 `examples/mc_FeNi`（先用 `python run.py --check --job canonical` 校验对应 job）。

- **`sa`（模拟退火）**：参见 [14_mc.md](14_mc.md)，重点查降温曲线与接受率变化。
- **`canonical`**：固定组分（如 800.00 K）交换占位，核对元素守恒、接受率与平衡能量平台。
- **`sgcmc`**：设置 `chemical_potentials` 允许元素种类变换，分析化学势差驱动的组分分布。
- **`pt`（并行回火）**：用 `tempering_temperatures` 与 `tempering_swap_interval=5` 核查相邻温度梯交换率与副本走访。
- **`ga`（遗传算法）**：调控 `population_size`、`elite_count`、`tournament_size` 及代数，多种子对比最低能与多样性。
- **`kmc`**：示例用 `kmc_mode=exchange`、`base_barrier=0.65` eV，真实材料速率须独立标定势垒集。
- **`wang_landau`**：先用短采样估算能量边界 `wl_energy_bounds`（eV），再设 `wl_bins`、`wl_flatness` 与 `wl_f_final`，重点排查空箱与平坦化进度。

（注：FeNi 高成本五分支在历史归档中未全量执行，本节给出配置要点与验收标准。）

## 双周期与低维 Crystor

算例输入：`examples/crystor_MoS2/task.in`（三维基础见 [15_crystor.md](15_crystor.md)）。

二维搜索须确认 `lattice_dim=2D`、`pbc_dimension=2`、`symmetry_groups=72,78` 与 `relax_axes=xy`；选定模型与 head 后运行 `python run.py --check --model "$model"`。在归档目录 `benchmark/example_outputs/crystor_MoS2/lesson_validation_20261124/python/search` 中，两个候选均达力阈值，最低者 **`-7.28 eV/atom`**，另一项 **`-7.00 eV/atom`**；尽管初始层群分别标为 78 与 72，弛豫后群均标为 `Unverified`——**切勿**单凭初始层群定性 H 相或 T 相，务必打开 `search_ranked_phases.extxyz` 检查 Mo–S 配位与真空方向。1D/0D 搜索按对应周期边界与弛豫轴设置。

<!-- practice-figure:crystor_mos2 -->

## 势函数微调、松弛约束、弹性、拉伸、滑移、NEB 与 SSCHA 速查

```{tabularcolumns} \X{20}{100}\X{32}{100}\X{48}{100}
```

| 主题（主章链接） | 核心进阶开关 | 必查边界与限制 |
| --- | --- | --- |
| 势微调（[16_train](16_train.md)） | 填入基础模型与 `head`，保留标签键与精度 | 训练/验证/独立测试按来源隔离，能量 eV/atom、力 eV/Å 分开汇报 |
| 松弛约束（[01_relax](01_relax.md)） | `relax_mode=positions`/`both`、`relax_axes=xy`、`fire_lbfgs` | 初态力过大先用 `fire_steps` + `fire_fmax` 预弛豫；力与应力分开验收 |
| 二/三阶弹性（[03](03_soec.md)/[04](04_toec.md)） | `soec_method=stress`/`energy`、`toec_method`、2D `pbc_dimension=2` | 2D 刚度以面积归一（N/m）；有限温弹性须给 `temperature_k` 与 `discard_fraction` |
| 拉伸/双轴/剪切（[05](05_tensile.md)） | `deformation_mode=x`/`xy`/`shear_xy`、`relax_transverse` | 各模式独立建目录，横向应力残差核验边界，不可混比不同模式峰值 |
| 滑移路径（[06](06_gsfe.md)） | `grid_mesh`、`path_segments`、`fft_interpolate`、`calc_shear_stress` | 保留原始负值；FFT 仅用于平滑绘图与插值，不替代实际加密采样 |
| NEB 进阶（[07](07_neb.md)） | `interp_method=idpp`/`linear`、`use_mic=true`、`run_vibrational=true` | 路径平滑后再触发 `climb_threshold`；移除刚体零模后应仅留 1 个虚模 |
| 三声子/SSCHA（[09](09_anharmonic.md)/[11](11_sscha.md)） | `extract_fc3`、`calculate_scattering` | 先获得收敛有效的二阶力常数再开随机 IFC3 与散射；区分未收敛演示 |
| 单点/共存（[17](17_single_point.md)/[18](18_coexistence.md)） | `temperature_grid_k`、`site_cutoff`、`fit_window_ps` | 单点改变体积核对能量差分 vs 应力符号；共存保留未分辨原因与拟合窗 |

## 常见问题排查

```{tabularcolumns} \X{28}{100}\X{32}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 直接改法 |
| --- | --- | --- |
| 开启 `calculate_velocity` 或 `calculate_adp` 被拒 | 源码限制二者暂不能与 NAC 组合（ADP 也不支持自定义质量） | 单独新建无 NAC 声子任务运行群速度或 ADP |
| TDEP 拟合出现大残差或非物理虚频 | `tdep_samples` 太少，或 MD 帧间距过短高度相关 | 增加采样帧数、拉长存帧间隔并核查 `tdep_symmetrize = true` |
| 有压 QHA 输出警告体积触边界 | 压力过大把平衡体积推出了原 `V` 网格 | 向压缩侧扩展体积采样点后重算 $F(V, T)$ |
| 2D `crystor` 弛豫后层群变 `Unverified` | 变胞弛豫打破了初始高对称性（属正常现象） | 用配位多面体和最终晶格做 spglib 对称性重鉴定 |

## 练习题

1. **AlN 非解析修正的波矢方向性**\
   在 `examples/phonon_AlN` 副本中保留 `nac_born_file`，分别对比 `nac_direction = [1, 0, 0]` 与 `[0, 0, 1]`（六方纤锌矿 c 轴）时 $\Gamma$ 点最高光学频率的差异。

   *验收思路*：不同趋近方向耦合的 Born 有效电荷与介电张量分量不同，因此 LO 支极限频率会发生方向依赖的劈裂，验证了 NAC 的非解析特征。

2. **判断缺陷反折叠的权重守恒**\
   检查 `unfolding_Ar_vacancy` 节点的 `unfold_phonon_unfolding_report.txt`，解释为什么积分 DOS 是 `2.63` 而不是完美单原子晶体的 `3.00 states/原胞`。

   *验收思路*：超胞引入空位减少了原胞等效占位与自由度密度，投影权重按实际原子占位比例缩放，因此总态密度积分小于 3.00。

3. **有压 QHA 平衡体积单调性体检**\
   打开 `qha_pressure.json`，在固定 300.00 K 下对比 0.00、1.00、2.00 GPa 对应的平衡体积 $V_{\rm eq}(P, T)$，验证压缩符号并估算体积压缩率。

   *验收思路*：压力增大时 $V_{\rm eq}$ 应单调减小（体模量 $B = -V \partial P/\partial V > 0$），且三者均应严格位于原 `qha_Al` 体积采样网格之内。

4. **选择正确的 MD 变胞模式**\
   若你要模拟 (a) 立方 fcc Ar 静水压压缩、(b) 正交晶体各向异性热膨胀、(c) 固液共存界面法向恒压，分别应该把 `cell_mode` 设为哪个取值？

   *验收思路*：(a) `isotropic`；(b) `anisotropic`；(c) `normal`（且确保第 3 晶格矢量平行于界面法向）。

5. **TDEP 随机采样 vs MD 采样取舍**\
   说明在什么情况下优先用 `tdep_mode = stochastic`，什么情况下必须改用 `tdep_mode = md`。

   *验收思路*：谐参考附近温和非谐时 `stochastic` 样本彼此独立、收敛快；若材料存在强烈双势阱翻转或高温近熔化大振幅扩散，必须用 `md` 捕捉真实非谐相空间分布。

6. **二维弹性刚度的量纲核查**\
   为什么 `examples/soec_graphene` 必须汇报 N/m 而不是 GPa？若人为把真空层高度从 `15.00` Å 翻倍到 `30.00` Å，哪种单位会保持不变？

   *验收思路*：二维薄膜厚度随真空层任意变化，以三维体积归一的 GPa 会被真空稀释一半；以面内面积归一的二维刚度（N/m）严格与真空层厚度无关。

## 参考文献

1. Y. Wang, J. J. Wang, W. Y. Wang, Z. G. Mei, S. L. Shang, L. Q. Chen, and Z. K. Liu, "A mixed-space approach to first-principles calculations of phonon frequencies for polar materials," *J. Phys.: Condens. Matter* **22**, 202201 (2010).
2. O. Hellman, P. Steneteg, I. A. Abrikosov, and S. I. Simak, "Temperature dependent effective potential method for accurate free energy calculations of solids," *Phys. Rev. B* **87**, 104111 (2013).
3. F. Wang and D. P. Landau, "Efficient, multiple-range random walk algorithm to calculate the density of states," *Phys. Rev. Lett.* **86**, 2050–2053 (2001).
