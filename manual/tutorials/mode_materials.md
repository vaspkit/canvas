# 材料专题 · 采样、声子响应和训练

本章保留各算例的原始结构、势及采样条件。进入对应的 `examples/` 目录执行给出的命令，随后核对同一算例的原始表和参考值。

::: {note}
**Tier 3 归档说明**：本章汇编了 25 个材料专题模式回放（增强采样、相变与迁移、表面/界面/断裂/偏析、Grüneisen/软模/投影、红外/拉曼/四声子/迭代 BTE、NEP SNES 训练等），保留全部 37 个公式标签与关键实测数值。完整四入口模板统一通过 `canvas --template <task>` 获取。
:::

## Ar 增强采样

进入 `examples/enhanced_sampling/`，逐个进入下表子目录，执行 `canvas --run task.in`。相同 JSON 入口为 `canvas --run task.json`。能量采用 eV/模拟系统，距离和角度分别用 Å 与 rad。

```{tabularcolumns} \X{30}{100}\X{70}{100}
```

| 子目录 | 同一输入的输出和参考 |
| --- | --- |
| `collective` | 从 `sample_atomistic.json` 读取扭转角 1.77 rad 和平滑接触 0.91，与同坐标的 PLUMED 对照。 |
| `metadynamics` | `sample_HILLS` 有六项，每项高度 3.00e-4 eV。末次沉积前的偏置 1.28e-3 eV。 |
| `well_tempered` | `bias_factor=5`。末次沉积前偏置 1.21e-3 eV，PLUMED 为 1.21e-3 eV。 |
| `abf` | 总计 60 个采样点，逐点投影力与 LJ 解析式的最大差约 $3.04\times10^{-17}$ eV/Å。 |
| `umbrella2d` | 距离和角度四窗口，各 160 样本。重加权偏移 −8.19e-4 eV，与 PyMBAR 相同。 |
| `fep` | `delta_f_ev` = −2.41e-3 eV。 |
| `bar` | `delta_f_ev` = −2.37e-3 eV；同时检查正反微扰闭合差。 |
| `mbar` | `delta_f_ev` = −2.39e-3 eV；检查状态重叠与有效样本数。 |

状态估计由独立的 LAMMPS 力与 PyMBAR 对照。不同采样路径的估计不必一致，有效样本数远低于保存帧数。 轨迹条件、对照及 PMF 图 (本地归档 `benchmark/phase4b_20261213/README.md`)

### 归档样本的二维 FES 和块统计

```bash
canvas --run examples/free_energy_fes_Ar/task.json
canvas --run examples/free_energy_uncertainty_Ar/task.json
```

FES 读取 30.00 K 第一个伞形窗口的原始距离与角度。独立二维计数核对 `probability`，160 个样本落在 7 个格子。输入未使用去偏权重，输出对应被偏置的窗口。块统计读取三态轨迹的能量增量，使用 10 帧块及 100 次重采样。各序列均值之和为 $6.12\times10^{-5}$ eV，与 `closure_ev` 相同；该输入的自助法标准误约 $1.23\times10^{-5}$ eV。 直接计数与复算记录 (本地归档 `benchmark/documentation/tutorials/mode-runs/local-checks.json`)

<!-- practice-figure:ar_fes -->

<!-- tutorial-calls:start 0:examples/enhanced_sampling/collective/task.json -->

### enhanced_sampling/collective

两组原子的连续接触数以最小镜像距离为自变量。

$$
s=\sum_{i\in A,j\in B}\frac{1}{1+(r_{ij}/r_0)^6}
$$ (eq-contacts)

配位数模式再除以中心组原子数。二面角偏差折回到一个周期内，各集体变量通过链式法则把偏置传给原子。

$$
\mathbf F_i^{\rm bias}=-\sum_a\frac{\partial V}{\partial s_a}\nabla_i s_a
$$ (eq-bias-force)

**运行与参数**：操作：`atomistic`；输入：[task.json](../../examples/enhanced_sampling/collective/task.json)；本例的关键设置为 `method = "bias"`。；完整四入口模板：`canvas --template atomistic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/enhanced_sampling/collective
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `sample_atomistic.json`。

**结果与判读**：

归档读数为从 `sample_atomistic.json` 读取扭转角 1.77 rad 和平滑接触 0.91，与同坐标的 PLUMED 对照。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 1:examples/enhanced_sampling/metadynamics/task.json -->

### enhanced_sampling/metadynamics

在已访问位置沉积高斯势。第 $k$ 次沉积的高度为 $w_k$，宽度 $\sigma_a$ 决定沿各坐标平滑的尺度。

$$
V(s,t)=\sum_{t_k<t}w_k\exp\left[-\frac12\sum_a\frac{(s_a-s_{a,k})^2}{\sigma_a^2}\right]
$$ (eq-hills)

普通元动力学保持高度不变。按式 {eq}`eq-bias-force` 求力后，已采样区域逐渐受到排斥。

**运行与参数**：操作：`atomistic`；输入：[task.json](../../examples/enhanced_sampling/metadynamics/task.json)；本例的关键设置为 `method = "metadynamics"`、`temperature_k = 30.0`、`timestep_fs = 2.0`、`sampling_steps = 60`。；完整四入口模板：`canvas --template atomistic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/enhanced_sampling/metadynamics
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `sample_atomistic.json`。

**结果与判读**：

归档读数为`sample_HILLS` 有六项，每项高度 3.00e-4 eV。末次沉积前的偏置 1.28e-3 eV。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 2:examples/enhanced_sampling/well_tempered/task.json -->

### enhanced_sampling/well_tempered

良温元动力学沿用式 {eq}`eq-hills`，在沉积前读取当前位置已有的偏置。设偏置因子 $\gamma>1$。

$$
w_k=w_0\exp\left[-\frac{V(s_k,t_k^-)}{(\gamma-1)k_BT}\right]
$$ (eq-well-tempered)

从累计偏置估计自由能时，良温分支使用渐近比例并按最低值平移。

$$
F(s)\simeq-\frac{\gamma}{\gamma-1}V(s)+C
$$ (eq-meta-fes-asymptote)

有限沉积时间的输出是暂态估计。ABF 则对采样充分的连通距离区间积分平均径向力。

$$
F(r)-F(r_0)=-\int_{r_0}^{r}\bar f_r(s)\,ds
$$ (eq-abf-fes-integral)

平均力包含 {eq}`eq-abf-force` 的三维径向体积元项。程序以中心间距对均力作梯形积分，若已采样箱不连续，程序将该剖面标记为未连通。

反复访问同一区域时新增偏置逐渐减小。重建势面要使用每次实际沉积的高度。

**运行与参数**：操作：`atomistic`；输入：[task.json](../../examples/enhanced_sampling/well_tempered/task.json)；本例的关键设置为 `method = "well_tempered"`、`temperature_k = 30.0`、`timestep_fs = 2.0`、`sampling_steps = 60`。；完整四入口模板：`canvas --template atomistic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/enhanced_sampling/well_tempered
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `sample_atomistic.json`。

**结果与判读**：

归档读数为`bias_factor=5`。末次沉积前偏置 1.21e-3 eV，PLUMED 为 1.21e-3 eV。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 3:examples/enhanced_sampling/abf/task.json -->

### enhanced_sampling/abf

对三维原子间距 $r$，投影物理力时需加上径向体积元产生的熵项。

$$
f_r=\tfrac12\sum_i\mathbf F_i\cdot\nabla_i r+2k_BT/r
$$ (eq-abf-force)

在每个距离箱内累计均值。样本数 $n$ 达到设定值 $n_*$ 后施加全部反向平均力。

$$
f_{\rm bias}=-\min(1,\max(0,2n/n_*-1))\,\bar f_r
$$ (eq-abf-ramp)

**运行与参数**：操作：`atomistic`；输入：[task.json](../../examples/enhanced_sampling/abf/task.json)；本例的关键设置为 `method = "abf"`、`temperature_k = 30.0`、`timestep_fs = 2.0`、`sampling_steps = 60`。；完整四入口模板：`canvas --template atomistic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/enhanced_sampling/abf
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `sample_atomistic.json`。

**结果与判读**：

归档读数为总计 60 个采样点，逐点投影力与 LJ 解析式的最大差约 $3.04\times10^{-17}$ eV/Å。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 4:examples/enhanced_sampling/umbrella2d/task.json -->

### enhanced_sampling/umbrella2d

两个集体变量分别受到谐约束，窗口 $j$ 的总偏置为

$$
W_j=\frac12\sum_{a=1}^2 k_{ja}(s_a-s_{ja})^2
$$ (eq-umbrella-two)

按式 {eq}`eq-mbar` 消除窗口偏置。两个方向都要有相邻窗口重叠，才能确定不同区域的相对自由能。

**运行与参数**：操作：`atomistic`；输入：[task.json](../../examples/enhanced_sampling/umbrella2d/task.json)；本例的关键设置为 `method = "umbrella"`、`temperature_k = 30.0`、`timestep_fs = 2.0`、`sampling_steps = 160`。；完整四入口模板：`canvas --template atomistic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/enhanced_sampling/umbrella2d
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `sample_atomistic.json`。

**结果与判读**：

归档读数为距离和角度四窗口，各 160 样本。重加权偏移 −8.19e-4 eV，与 PyMBAR 相同。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 5:examples/enhanced_sampling/fep/task.json -->

### enhanced_sampling/fep

按式 {eq}`eq-fep` 在初态样本上计算终态与初态的能量差。指数权重会放大少量低能差样本，用式 {eq}`eq-ess` 检查是否由个别构型主导。

**运行与参数**：操作：`atomistic`；输入：[task.json](../../examples/enhanced_sampling/fep/task.json)；本例的关键设置为 `method = "fep"`、`temperature_k = 30.0`、`timestep_fs = 2.0`、`sampling_steps = 60`。；完整四入口模板：`canvas --template atomistic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/enhanced_sampling/fep
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `sample_atomistic.json`。

**结果与判读**：

归档读数为`delta_f_ev` = −2.41e-3 eV。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 6:examples/enhanced_sampling/bar/task.json -->

### enhanced_sampling/bar

在两个端点各自采样，对同一构型计算两套能量。式 {eq}`eq-bar` 的两侧来自相反方向，调节自由能差使两侧平衡。能量差的正负约定必须一致。

**运行与参数**：操作：`atomistic`；输入：[task.json](../../examples/enhanced_sampling/bar/task.json)；本例的关键设置为 `method = "bar"`、`temperature_k = 30.0`、`timestep_fs = 2.0`、`sampling_steps = 60`。；完整四入口模板：`canvas --template atomistic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/enhanced_sampling/bar
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `sample_atomistic.json`。

**结果与判读**：

归档读数为`delta_f_ev` = −2.37e-3 eV；同时检查正反微扰闭合差。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 7:examples/enhanced_sampling/mbar/task.json -->

### enhanced_sampling/mbar

对每个样本求所有状态的约化势，按式 {eq}`eq-mbar` 自洽求解。给全部自由能加同一常数不改变权重，因此只比较相对参考态的差值。

**运行与参数**：操作：`atomistic`；输入：[task.json](../../examples/enhanced_sampling/mbar/task.json)；本例的关键设置为 `method = "mbar"`、`temperature_k = 30.0`、`timestep_fs = 2.0`、`sampling_steps = 60`。；完整四入口模板：`canvas --template atomistic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/enhanced_sampling/mbar
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `sample_atomistic.json`。

**结果与判读**：

归档读数为`delta_f_ev` = −2.39e-3 eV；检查状态重叠与有效样本数。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 8:examples/free_energy_fes_Ar/task.json -->

### free_energy_fes_Ar

将无偏权重按集体变量分箱，以箱体积 $\Delta s_b$ 归一后代入式 {eq}`eq-pmf`。

$$
p_b=\frac{\sum_{n:s_n\in b}w_n}{\Delta s_b\sum_n w_n}
$$ (eq-fes-bin)

空箱没有有限的自由能估计。最低有样本箱可作为绘图零点。

**运行与参数**：操作：`free_energy`；输入：[task.json](../../examples/free_energy_fes_Ar/task.json)；本例的关键设置为 `estimator = "fes"`、`temperature_k = 30.0`。；完整四入口模板：`canvas --template free_energy`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/free_energy_fes_Ar
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `result_free_energy.json`。

**结果与判读**：

归档记录中，温度（K）为 30.00。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 9:examples/free_energy_uncertainty_Ar/task.json -->

### free_energy_uncertainty_Ar

将时间序列分成 $B$ 个完整区块，分别得到估计值 $x_b$。区块近似独立时，均值的标准误为

$$
\mathrm{SE}(\bar x)=\sqrt{\frac{\sum_b(x_b-\bar x)^2}{B(B-1)}}
$$ (eq-block-se)

至少需要两个区块。区块短于相关时间时，误差通常偏小。

**运行与参数**：操作：`free_energy`；输入：[task.json](../../examples/free_energy_uncertainty_Ar/task.json)；本例的关键设置为 `estimator = "uncertainty"`。；完整四入口模板：`canvas --template free_energy`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/free_energy_uncertainty_Ar
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `result_free_energy.json`。

**结果与判读**：

读归档的自由能差及分块重抽样区间。窗口内样本存在时间相关性，增加同一相关块内的采样点不等于提高独立样本数。

<!-- tutorial-calls:end -->

## Si 压力相变及 Al 空位迁移

进入 `examples/atomistic/pressure/`，保留输入指定的 Si 势，执行 `canvas --run task.in`。打开 `sample_atomistic.json`，同一对相在 10.00 GPa 的焓差为 0.06 eV/atom，20.00 GPa 变为 −0.01 eV/atom。独立对照的交点约 18.13 GPa。`phase_pt` 提供解析的压力—温度输入，真实材料有限温相界仍需相应的自由能曲线。 Si 相变对照 (本地归档 `benchmark/phase4a_20261213/README.md`)

在 `examples/defect/` 准备输入指定的 Al EAM 势，执行 `canvas --run migration_kmc.in`。读 NEB 路径与 KMC 事件时间。起点 −110.24 eV 和鞍点附近 −109.91 eV，与同样参考态的 LAMMPS 分别为 −110.24 和 −109.91 eV。改变尝试频率会改变事件时标。 迁移和事件统计 (本地归档 `benchmark/phase3_20261213/README.md`)

<!-- tutorial-calls:start 10:examples/atomistic/pressure/task.json -->

### atomistic/pressure

在同一外压下分别求两相的平衡焓，统一到每原子口径。

$$
\Delta h(P)=e_B(P)-e_A(P)+P[v_B(P)-v_A(P)]
$$ (eq-phase-cross)

随压力变号的区间给出静态相变压力的搜索范围。两相均须处于各自可用的体积支。

**运行与参数**：操作：`atomistic`；输入：[task.json](../../examples/atomistic/pressure/task.json)；本例的关键设置为 `method = "pressure"`。；完整四入口模板：`canvas --template atomistic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/atomistic/pressure
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `sample_atomistic.json`。

**结果与判读**：

在各归档压力下比较两种 Si 结构的每原子焓。焓差变号给出交叉区间；若采样的端点未变号，不能报告转变压力。

<!-- tutorial-calls:end -->

## 表面、界面、断裂和偏析

```{tabularcolumns} \X{32}{100}\X{68}{100}
```

| 模式 | 操作与对照位置 |
| --- | --- |
| 表面能、应力与厚度扫描 | `examples/surface` 有 Wulff 输入与层数扫描入口。按该 README 运行 `metals.py` 和 `layers.py`，读取不同面族的单面能与面内应力，核对两侧面积约定。 |
| 界面形成与晶界 | `examples/interface` 从给定板层准备同面内应变参考，用 `relaxed.in` 或 README 中的配对入口，对照 `sample_interface.json`、层间距及黏附能。 |
| 界面和晶界断裂 | 进入 `examples/fracture`，执行 `canvas --run CuNi.in` 或 `canvas --run Sigma5.in`。用同一分离路径对照归档牵引与解理功。`adaptive.in`、`relaxed.in` 对应自适应和松弛分支。 |
| 弛豫偏析 | `examples/segregation` 的 Ni 替换算例按 README 选择固定几何或自由松弛。按位点 ID 对照体相参考能、力残差和偏析能。 |

[表面输入和对照](../../examples/surface/README.md) · [界面输入和对照](../../examples/interface/README.md) · [断裂输入和对照](../../examples/fracture/README.md) · [偏析输入和对照](../../examples/segregation/README.md)

## 模 Grüneisen 参数、软模、投影和轨迹谱

在 `examples/phonon_modes` 依次进入 `bulk`、`soft`、`unfold`，运行 `canvas --run task.in`。FCC Ar 的加权有效模式数 2.95，恰对应 64 q 点网格排除三条 Γ 平移。简单立方 Ar 在 X 点的中心体积横模为 −0.27 THz，与解析中央差分一致。正负冻结幅度的弛豫均得到约 −0.01 eV/胞。`unfold` 读 `sample_phonon_localization.npz`，对照 PR/IPR 和每个 q 点的投影权重和 3。 模分析的独立对照 (本地归档 `benchmark/phase5a_20261213/README.md`)

在 `examples/md_spectra` 执行 `canvas --run task.in`。查看 `sample_spectra.dat` 的 q 索引 2、模式 3。第二个 Ar 记录的谐参考频率 1.65 THz、TDEP 1.60 THz、MD 峰位 1.61 THz。须保持同一原子次序、固定晶胞及共格波矢。 [Ar 输入及同例对照](../../examples/md_spectra/README.md) · 实际 Si、金刚石轨迹对照 (本地归档 `benchmark/phase5b_20261213/README.md`)

<!-- tutorial-calls:start 11:examples/phonon_modes/bulk/task.json -->

### phonon_modes/bulk

对比不同体积下同一约化波矢和对应声子支。

$$
\gamma_{\mathbf q\nu}=-\frac{\partial\ln\omega_{\mathbf q\nu}}{\partial\ln V}
$$ (eq-mode-gamma)

正值表示膨胀使该模软化。简并附近须检查本征矢匹配，零频处对数导数没有定义。

**运行与参数**：操作：`phonon`；输入：[task.json](../../examples/phonon_modes/bulk/task.json)；本例的关键设置为 `qpoint_mesh = [4, 4, 4]`。；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/phonon_modes/bulk
canvas --run task.json --result-file receipt.json
```

**输出**：读取声子频率及波矢。计算投影、DOS 或位移时，核对相应输出的数据列和单位。 本例保存了 `sample_compressed_checkpoint.json`、`sample_expanded_checkpoint.json`。

**结果与判读**：

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 12:examples/phonon_modes/soft/task.json -->

### phonon_modes/soft

动力学矩阵的负本征值代表参考构型沿相应模存在负曲率。用带符号频率显示这类模式。

$$
\nu_{\rm plot}=\operatorname{sgn}(\lambda)\sqrt{|\lambda|}/(2\pi)
$$ (eq-soft-mode)

这里 $\lambda$ 已换算为角频率平方。沿该本征矢取正负振幅比较能量，可以检查软化方向。

**运行与参数**：操作：`phonon`；输入：[task.json](../../examples/phonon_modes/soft/task.json)；本例的关键设置为 `force_tol = 1e-06`。；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/phonon_modes/soft
canvas --run task.json --result-file receipt.json
```

**输出**：读取声子频率及波矢。计算投影、DOS 或位移时，核对相应输出的数据列和单位。 本例保存了 `sample_compressed_checkpoint.json`、`sample_expanded_checkpoint.json`。

**结果与判读**：

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 13:examples/phonon_modes/unfold/task.json -->

### phonon_modes/unfold

把归一化模的三个分量合并为原子权重 $p_i$。

$$
p_i=\sum_\alpha|e_{i\alpha}|^2
$$ (eq-site-weight)

$$
\mathrm{IPR}=\sum_i p_i^2
$$ (eq-ipr)

$$
\mathrm{PR}=\frac1{N\,\mathrm{IPR}}
$$ (eq-participation)

均匀分布时参与率为 1，集中在单原子时为 $1/N$。式 {eq}`eq-project` 的波矢权重衡量平移对称性，两者描述不同性质。

**运行与参数**：操作：`unfolding`；输入：[task.json](../../examples/phonon_modes/unfold/task.json)；完整四入口模板：`canvas --template unfolding`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/phonon_modes/unfold
canvas --run task.json --result-file receipt.json
```

**输出**：读取谱矩阵的波矢、频率及其权重。核查投影总权重和谱图的单位。

**结果与判读**：

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 14:examples/md_spectra/task.json -->

### md_spectra

将质量加权速度投影到归一化简正模，设 $l$ 标记原胞，$a$ 标记胞内原子。

$$
\dot Q_{\mathbf q\nu}=\frac1{\sqrt{N_c}}\sum_{la}\sqrt{m_a}\,\mathbf e_{a\nu}^*(\mathbf q)\cdot\mathbf v_{la}\,e^{-i\mathbf q\cdot\mathbf R_l}
$$ (eq-mode-speed)

本征矢和相位须使用同一基底约定。对投影序列求功率谱，谱峰给出该模的主要振动频率。

**运行与参数**：操作：`phonon`；输入：[task.json](../../examples/md_spectra/task.json)；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_spectra
canvas --run task.json --result-file receipt.json
```

**输出**：读取声子频率及波矢。计算投影、DOS 或位移时，核对相应输出的数据列和单位。

**结果与判读**：

用归档帧间隔确认速度频谱的有效频率范围。比较峰位时需固定原子组和时间窗；低频结构尤其依赖采样长度。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

## 光谱、迭代 BTE 和四声子

分别进入 `examples/phonon_response` 中下表的子目录，执行 `canvas --run task.in`。保留随附力常数或响应张量。

```{tabularcolumns} \X{30}{100}\X{70}{100}
```

| 子目录 | 同例对照 |
| --- | --- |
| `optics` | NaCl 的 IR 峰强 0.25 e²/u，与独立收缩一致；INS 最高约化权重 3.86，参考为 3.86。Raman 张量为构造夹具。 |
| `transport` | Si 在 300.00 K 沿 [1,2,3] 的迭代热导率 396.24 W/(m K)，phono3py 为 396.24。共同条件下的 RTA 为 322.63 W/(m K)。 |
| `quartic` | 受控四次弹簧作用在 Si 谐模上。三个四声子通道的总线宽最大 HWHM 2.07e-4 THz，独立求和 2.07e-4 THz。 |

同位素和边界散射可按 `examples/anharmonic_transport` 对照。比较固定温度、网格、积分方案和散射参数下的输出。 光谱与输运对照 (本地归档 `benchmark/phase5c_20261213/README.md`) · [同位素输运操作](../../examples/anharmonic_transport/README.md)

<!-- tutorial-calls:start 15:examples/phonon_response/optics/task.json -->

### phonon_response/optics

Γ 点红外响应取决于模有效电荷。各原子的 Born 有效电荷按质量归一化位移相加。

$$
\mathbf Z_\nu=\sum_a Z_a^*\mathbf e_{a\nu}/\sqrt{m_a}
$$ (eq-ir-charge)

拉曼响应需要极化率导数。令 $R$ 为该模拉曼张量，$\bar R$ 为迹的三分之一。

$$
A=45|\bar R|^2+10.5\|R-\bar R I\|_F^2
$$ (eq-raman)

活性给出模的耦合强度，展宽后的峰高还受线宽影响。

非弹性散射还要对不同原子的振幅作相干叠加。设 $b_a$ 为中子散射长度或依赖动量的 X 射线形状因子，$U_a$ 见式 {eq}`eq-adp`。

$$
W_a=\tfrac12\mathbf Q^{\mathsf T}U_a\mathbf Q
$$ (eq-debye-waller)

$$
A_s(\mathbf Q)=\sum_a\frac{b_a\,e^{-W_a+i\mathbf Q\cdot\mathbf r_a}}{\sqrt{2m_a}}\,\mathbf Q\cdot\mathbf e_{as}^*
$$ (eq-scattering-amp)

$$
I_s\propto |A_s|^2\frac{1+n_B(\nu_s,T)}{\nu_s}
$$ (eq-stokes)

这里 $n_B$ 为玻色占据数，末式用于产生一个声子的正频率过程。相位抵消会使振动态密度中突出的峰在特定动量下很弱。

**运行与参数**：操作：`phonon`；输入：[task.json](../../examples/phonon_response/optics/task.json)；本例的关键设置为 `temperature_k = 300.0`、`qpoint_mesh = [3, 3, 3]`。；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/phonon_response/optics
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

归档读数为NaCl 的 IR 峰强 0.25 e²/u，与独立收缩一致；INS 最高约化权重 3.86，参考为 3.86。Raman 张量为构造夹具。

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 16:examples/phonon_response/transport/task.json -->

### phonon_response/transport

线性化输运方程把模间散射写入碰撞矩阵 $\Omega$，温度梯度产生驱动 $b$。

$$
\sum_{\lambda'}\Omega_{\lambda\lambda'}x_{\lambda'}=b_\lambda
$$ (eq-bte)

设 $\lambda$ 为全网格模式索引，$D_\Gamma=\operatorname{diag}(\Gamma_\lambda)$，$\Gamma_\lambda$ 是合成半宽的 THz 数值。$C$ 表示三声子非对角耦合块，$P$ 是简并组平均投影。用于求解的碰撞算符如下。

$$
\Omega x=D_\Gamma x+\tfrac12 P(C+C^{\mathsf T})Px
$$ (eq-bte-collision-action)

对每个笛卡尔方向 $a$，用同一模式热容和群速度构造驱动并求解响应。

$$
b_{\lambda a}=\sqrt{C_{V,\lambda}}\,v_{\lambda a}
$$ (eq-bte-heat-drive)

令 $V$ 用 m³、$v$ 用 m/s、单模热容用 J/K，$N_q$ 为全网格点数。热导张量由收缩并转置对称化得到。

$$
\kappa_{ab}=
\frac{b_a^{\mathsf T}x_b+b_b^{\mathsf T}x_a}
{2(4\pi\,10^{12})VN_q}
$$ (eq-bte-heat-tensor)

程序用半宽进行右对角预条件。迭代通过后，以原方程的相对残差判定收敛。零半宽且驱动非零的模式会使迭代模式报错。

在可求解子空间中求响应，比较残差与热流。保留非对角耦合后，各模响应不再由单独的寿命决定。

**运行与参数**：操作：`anharmonic`；输入：[task.json](../../examples/phonon_response/transport/task.json)；本例的关键设置为 `qpoint_mesh = [3, 3, 3]`。；完整四入口模板：`canvas --template anharmonic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/phonon_response/transport
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

归档读数为Si 在 300.00 K 沿 [1,2,3] 的迭代热导率 396.24 W/(m K)，phono3py 为 396.24。共同条件下的 RTA 为 322.63 W/(m K)。

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 17:examples/phonon_response/quartic/task.json -->

### phonon_response/quartic

四阶力常数描述势能的四阶导数。

$$
\Phi^{(4)}_{ijkl}=-\frac{\partial^3 F_i}{\partial u_j\partial u_k\partial u_l}
$$ (eq-ifc4)

下标合并原子与方向。四阶张量的提取与四声子散射率计算是两个步骤，不能由张量文件直接读出寿命。边界平均自由程对应的附加逆寿命见式 {eq}`eq-boundary-rate`。

**运行与参数**：操作：`anharmonic`；输入：[task.json](../../examples/phonon_response/quartic/task.json)；本例的关键设置为 `qpoint_mesh = [3, 2, 1]`。；完整四入口模板：`canvas --template anharmonic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/phonon_response/quartic
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

归档读数为受控四次弹簧作用在 Si 谐模上。三个四声子通道的总线宽最大 HWHM 2.07e-4 THz，独立求和 2.07e-4 THz。

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

## 局域结构、筛选和数据库

在 `examples/microstructure_b` 运行 `canvas --run task.in`。Cu Σ5 双晶报告两个 60 站点晶粒、40 个未分配；周期邻接图为一个含 160 个站点的连通体。均匀变形的 Cu 中 Wigner–Seitz 无空位或过占位。`examples/dislocations` 用同样命令运行 DXA，构造的 BCC Fe 螺位错阵列得到四条线，总长 29.74 Å，与直接 OVITO 结果相同。 晶粒、占位、层错和团簇 (本地归档 `benchmark/phase6b_20261213/README.md`) · DXA 与网络 (本地归档 `benchmark/phase6c_20261213/README.md`)

从 `examples/screening_Ar` 执行 `canvas --run task.in`，接着执行 `canvas --run query.in`。四原子 Ar 候选的最小刚度特征值为 1.42 GPa。对照 `shortlist_database.json` 中记录的筛选结果与势函数身份。 [筛选与入库算例](../../examples/screening_Ar/README.md)

<!-- tutorial-calls:start 18:examples/microstructure_b/task.json -->

### microstructure_b

用式 {eq}`eq-common` 辨认局域环境，同类近邻再按连通性聚类。Voronoi 单元将空间分给最近的原子。

$$
\mathcal V_i=\{\mathbf r:\ d(\mathbf r,\mathbf r_i)\le d(\mathbf r,\mathbf r_j),\ \forall j\}
$$ (eq-voronoi)

周期体系的距离要包含镜像。局域分类比例与晶粒个数分别统计原子和连通区域。

**运行与参数**：操作：`local_structure`；输入：[task.json](../../examples/microstructure_b/task.json)；完整四入口模板：`canvas --template local_structure`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/microstructure_b
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `cu_local_structure.json`。

**结果与判读**：

先核对原子 ID 与参考结构的对应关系，再比较区域标签计数和局部结构分布，避免把原子选择的差别误读成微结构变化。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 19:examples/screening_Ar/task.json -->

### screening_Ar

按化学式独立生成并弛豫候选。每个组分在相同外压下按式 {eq}`eq-rank-h` 排序。构建相图时还需指定端元，按式 {eq}`eq-formation-mix` 扣除组成贡献。

**运行与参数**：操作：`crystor`；输入：[task.json](../../examples/screening_Ar/task.json)；本例的关键设置为 `force_tol = 0.005`。；完整四入口模板：`canvas --template crystor`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/screening_Ar
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

在同一能量单位和约束下比较筛选前后的候选。入选数受阈值和去重控制，排序要与保存的结构逐一对应。

<!-- tutorial-calls:end -->

## NEP4 用真实 Si 标签短训练

进入 `examples/train_nep_Si/`，使用带 NEP 支持的 CANVAS。输入 6 个真实 DFT 训练构型和 3 个验证构型，未拟合缺失的应力标签。

```bash
canvas --run task.json
canvas --run resume.json
```

保留初始两代的输出目录以供恢复。初始训练的验证能量、力 RMSE 分别约 4.78e-3 eV/atom 和 0.96 eV/Å。继续至第 4 代后，独立按两张预测表的逐列差值复算，约为 0.10 eV/atom 和 0.33 eV/Å。在这批很短的训练中，两项误差没有同时下降。 验证集复算 (本地归档 `benchmark/documentation/tutorials/mode-runs/local-checks.json`)

<!-- tutorial-calls:start 20:examples/train_nep_Si/task.json -->

### train_nep_Si

可分离自然进化策略按分量扰动参数。令 $z_k$ 为独立标准正态向量，$u_k$ 为按损失排名并中心化的效用。

$$
\theta_k=\mu+\sigma\odot z_k
$$ (eq-snes)

$$
\mu'=\mu+\sigma\odot\sum_k u_k z_k
$$ (eq-snes-update)

对排序效用 $u_k$ 和采样扰动 $z_k$，分布的尺度量也在同一轮更新。$n$ 为每元素参数维数尺度。

$$
\sigma'=\operatorname{clip}_{[10^{-12},\,1]}
\left[\sigma\odot \exp\!\left(\eta_\sigma\sum_k u_k(z_k^2-1)\right)\right]
$$ (eq-snes-scale-update)

分组模式中，$u_k$ 是该参数所属元素组或共享组对候选 $k$ 的效用，公式逐分量计算。统一的效用向量只对应未分组模式。

$$
\eta_\sigma=\frac{3+\ln n}{10\sqrt n}
$$ (eq-snes-scale-rate)

设第 $k$ 个候选在共同损失排序中的名次为 $r_k$（从 1 开始），种群大小为 $P$。权重先裁掉负值。

$$
w_k=\max\bigl(0,\ln(P/2+1)-\ln r_k\bigr)
$$ (eq-snes-positive-rank)

归一后减均匀基线得到更新效用。

$$
u_k=\frac{w_k}{\sum_j w_j}-\frac1P .
$$ (eq-snes-rank-utility)

并列的候选共享其对应名次的平均效用。全部并列时，各效用为零。分组模式对元素组分别计算这些权重。

$n$ 为展平参数总数对元素数的整数除法结果。各组真实参数量可以不同。排名效用的归一和并列处理见 {eq}`eq-snes-rank-utility`。训练目标按 {eq}`eq-nep-rmse-force` 和 {eq}`eq-nep-regularization` 定义。

优胜样本引导分布中心移动，各参数的探索宽度也随排名更新。并列损失共享效用。

**运行与参数**：操作：`train`；输入：[task.json](../../examples/train_nep_Si/task.json)；本例的关键设置为 `optimizer_type = "snes"`。；完整四入口模板：`canvas --template train`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/train_nep_Si
canvas --run task.json --result-file receipt.json
```

**输出**：打开训练摘要、损失记录和导出的势文件。用分配清单核对训练与验证构型。

**结果与判读**：

用相同验证构型分别检查力与能量误差。少量 Si 构型上的短训练只覆盖这些局部环境；要应用于新变形，需查看该变形附近的误差。

<!-- tutorial-calls:end -->

## 空位跳跃与两种结构搜索策略

```bash
canvas --run examples/calculation_modes/mc_kmc-vacancy/task.json
canvas --run examples/calculation_modes/crystor_airss_genetic/task.json
canvas --run examples/calculation_modes/crystor_airss_pso/task.json
```

空位算例的 FCC Ar 超胞含 31 原子与一个 `Vac` 位点。［100］轴盒长 10.50 Å，邻接半径 4.20 Å。最近邻为 12 个，第二邻居不进入候选集。65.00 K 和 0.05 eV 教学势垒下，从 Arrhenius 关系得到总率约 $1.59\times10^{10}$ s⁻¹，与 `result_trajectory.dat` 一致。固定种子完成 12 次跳跃，末时刻约 $5.29\times10^{-10}$ s。本例的势垒用于事件率演练。

两个 Crystor 算例使用非周期 Ar 二聚体和相同种子。各运行 6 次试验，均无失败且去重后保留 1 组。遗传与粒子群的最低候选分别约 −3.83e-3 和 −3.74e-3 eV/atom。从 `result_csp_summary.txt` 对照候选次数及其收敛状态。小预算只覆盖当前搜索路径。

## 热流与有限温二阶弹性

```bash
canvas --run examples/md_heat_Ar/task.json
canvas --run examples/calculation_modes/soec_thermal_fluctuation/task.json
canvas --run examples/calculation_modes/soec_thermal_stress_strain/task.json
```

Ar 热流以 2.00 fs 采样，使用 Green–Kubo 积分。打开 `result_thermal_conductivity.json` 的 `isotropic_w_m_k`，末端 24.00 fs 为 5.55e-4 W/(m K)。同一轨迹归档回放为 5.55e-4，LAMMPS 热流及独立积分为 5.55e-4 W/(m K)。平台状态为 `not_identified`，该数值用于积分核对。 热流对照 (本地归档 `benchmark/md_thermal_20261212/README.md`)

<!-- practice-figure:ar_heat -->

Al 的两种 300.00 K 固定晶胞估计使用相同 EAM 表、32 个原子和每态 96 个 NVT 步。从 `result_300K_soec_tensors.dat` 读取 $C_{11}$。波动法得到 104.54 GPa，应力—应变法得到 99.73 GPa；与同一轨迹的 LAMMPS 应力估计分别为 104.54 和 99.73 GPa。有效样本不足，归档的四个材料—估计器组合均未解决统计收敛。 原始独立对照 (本地归档 `benchmark/phase1_20261213/README.md`)

<!-- tutorial-calls:start 21:examples/md_heat_Ar/task.json -->

### md_heat_Ar

设 $\mathbf J$ 为体系总热流，平衡涨落的时间积分给出热导张量。

$$
\kappa_{\alpha\beta}(t)=\frac{1}{Vk_BT^2}\int_0^t\langle J_\alpha(0)J_\beta(\tau)\rangle\,d\tau
$$ (eq-heat-gk)

若使用热流密度，前因子中的体积应移到分子。积分平台的稳定性决定可读出的时间范围。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/md_heat_Ar/task.json)；本例的关键设置为 `ensemble_type = "nve"`、`temperature_k = 30.0`、`timestep_fs = 1.0`、`total_steps = 64`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_heat_Ar
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。 本例保存了 `result_plots.json`、`result_thermal_conductivity.json`。

**结果与判读**：

热流以 **2.00 fs** 采样，Green–Kubo 积分到 **24.00 fs** 为 $5.55\times10^{-4}$ W/(m K)，与归档 LAMMPS 热流及独立积分一致。当前未识别出平台，该读数用于复核积分过程。

<!-- tutorial-calls:end -->

## SW、Tersoff、MEAM 和多势验证

在 `examples/calculation_modes` 的 `single_point_sw`、`single_point_tersoff`、`single_point_meam` 分别运行 `canvas --run task.json`。前三个输入分别调用 Si SW、Si Tersoff 及 NiAl 2NN MEAM。根据回执的单点总能、力及应力核对归档，势文件和参考计算保持相同。不同势的绝对能量零点分别解释。 同一势及几何的 LAMMPS 对照 (本地归档 `benchmark/phase7a_20261213/README.md`)

`examples/validation_Si` 运行 `canvas task.in`，加载两种有文件的 Si 势和 `refs.json`。打开 `out/validation_summary.json` 中 `material.models` 与 `material.comparisons`，核对每种势的 EOS 和各自参考条件，性能计时按本机环境记录。 本次 SW/Tersoff 验证输出 (本地归档 `benchmark/documentation/tutorials/mode-runs/validation_Si/validation_summary.json`)

<!-- tutorial-calls:start 22:examples/validation_Si/task.json -->

### validation_Si

将相同构型的预测和参考按元素顺序、单位及归一口径配对。

$$
\mathrm{MAE}=\frac1N\sum_{i=1}^N|y_i-y_i^{\rm ref}|
$$ (eq-mae)

对照式 {eq}`eq-force-rmse`，均方根误差对少数大偏差更敏感。不同单位的观测量分别统计。

**运行与参数**：操作：`validation`；输入：[task.json](../../examples/validation_Si/task.json)；完整四入口模板：`canvas --template validation`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/validation_Si
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。

**结果与判读**：

归档记录中，同构型参考能量最大偏差（eV/原子）为 1.78e-15。

<!-- tutorial-calls:end -->

## Al 表面应力、层数及真空复核

从项目根目录执行 `canvas --run examples/calculation_modes/surface_stress_Al/task.json` 及 `canvas --run examples/calculation_modes/surface_convergence_Al/task.json`。读取 `result_surface.json`。12 层、15.00 Å 真空的 Al(111) 单面能为 0.83 J/m²，面内应力对角元约 1.25 N/m。固定 15.00 Å 真空时 8、12、16 层的面能一致到 $5.00\times10^{-9}$ J/m²；固定 12 层时 5.00 Å 真空的数值降至 0.53 J/m²，而 10.00 Å 与 15.00 Å 恢复一致。5.00 Å 小于本计算的真空隔离要求，应保留这条不合适的真空计算作为诊断。 同势 LAMMPS 表面对照 (本地归档 `benchmark/surface/README.md`)

## 离线拟合和重建速度

```bash
canvas --run examples/md_analysis/standalone-msd-fit/task.json
canvas --run examples/md_analysis/velocity-difference/task.json
```

第一个请求直接读取归档的 AgI MSD 表。核对 `fit_times_fs` 的 1410–2000.00 fs 取值范围和 $R^2\approx0.999359$。总 MSD 方向无关的拟合值约 $2.08\times10^{-4}$ cm²/s；z 分量的斜率为小负值，不能作为正扩散系数使用。第二个请求从同一 AgI 几何序列以 10.00 fs 间隔重建速度再计算 VACF 和 VDOS，逐步核对时用归档 JSON 的 `time_fs`、`vacf` 和频率数组。

## Ar 恒温轨迹的检查点恢复

从项目根目录进入 `examples/md_resume_Ar/`。两次调用共用原结构、步长、随机数种子与历史记录。

```bash
canvas --run task.json
canvas --run full.json --resume
```

短请求停在第 6 步。长请求把同一生产段延至第 12 步。用新目录和相同 `full.json` 一次跑完，两个 `result_trajectory.extxyz` 逐字节相同，包含相同时间标签。若希望改变系综、势或采样设置，应另设运行目录。 恢复与连续计算回执 (本地归档 `benchmark/documentation/tutorials/mode-runs/md_resume_Ar/resumed.json`)

<!-- tutorial-calls:start 23:examples/md_resume_Ar/task.json -->

### md_resume_Ar

在完整步边界读取检查点，继续使用保存的积分器状态。用式 {eq}`eq-restart-error` 比较同一步号的位置，同时核对速度和总能量。只读入末帧结构会丢失速度或热浴历史。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/md_resume_Ar/task.json)；本例的关键设置为 `ensemble_type = "nvt_langevin"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 6`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_resume_Ar
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

从第 6 步恢复并推进到第 12 步的归档轨迹，与一次推进的结果逐字节一致。这检验了本例的随机恒温状态能否恢复。

<!-- tutorial-calls:end -->

## 两轮主动学习的待标注暂停与恢复

在 `examples/active_learning_Si/campaign` 的干净副本中执行：

```bash
canvas --run pause.json
python import_archived_pending.py
canvas --run pause.json
python import_archived_pending.py
canvas --run pause.json
```

每次回到相同的输出目录。前两次状态均为 `waiting_for_labels`，已使用标签数依次为 0、1。脚本匹配当批候选几何并写入归档 DFT 标签。第三次为 `budget_exhausted`，两轮共两条标签。保留每轮选帧及反馈文件，避免更换初始委员会或输入目录后误复用状态。 三次调用和最终回执 (本地归档 `benchmark/documentation/tutorials/mode-runs/campaign-resume/campaign.json`)
