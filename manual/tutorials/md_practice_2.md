# MD 实操 2 · 原子位移、驻留和散射

[MD 主教程](13_md.md) · [覆盖与证据](public_subfunctions.md)

位移采用连续展开坐标，近邻接触采用最小镜像距离。MSD 只保留位移的二阶矩。自 van Hove 函数保留同一粒子的位移分布，互异项统计另一粒子在延迟后的相对位置。ISF 在指定波矢描述时间关联，DSF 给出其频率分布。连续驻留要求中途从未离开，间歇驻留允许返回。

本组 AgI 算例使用同一归档轨迹。每节分别给出该分析所需的完整请求。

前一章的原子对距离案例会写出所需的 pair_distances.json。

## 本章物理导读与 16 项动力学选型表

静态结构只拍了一张“集体照”；真正决定离子怎么迁移、有没有协同跳跃或快慢两群粒子分化的是**时间关联与空间分布函数**。本章 16 个子操作从单粒子位移（MSD / RMSD / van Hove）一路延伸到集体动力学异质性（ISF / DSF / $\chi_4$）、驻留时间与离散位点跳跃网络：

```{tabularcolumns} \X{26}{100}\X{28}{100}\X{46}{100}
```

| 动力学问题 | 对应子操作 | 核心物理量与读图要点 |
| --- | --- | --- |
| 谁在动、动得多远 | `msd`、`atomic_msd`、`atomic_displacement`、`rmsd_rmsf` | 区分流动子晶格（Ag）与刚性骨架（I） |
| 位移分布是不是高斯钟形 | `van_hove`、`distinct_van_hove`、`van_hove_series`、`non_gaussian` | $G_s(r,t)$ 双峰/长尾与 $\alpha_2(t)$ 提示跳跃或异质性 |
| 倒空间弛豫与动态散射谱 | `isf`、`dsf`、`four_point_susceptibility` | $F_s(q,t)$、$S(q,\omega)$ 及四点涨落 $\chi_4(t)$ |
| 邻居/氢键能维持多久 | `paired_residence`、`residence`、`hydrogen_bonds` | 生存概率衰减与特征驻留时间 |
| 离散晶格位点间的跳跃统计 | `ion_hopping`、`site_occupancy`、`migration_network` | 位点占据率、跨胞跳跃计数与有向网络 |

## `msd` · 计算 Ag 对多个时间原点平均后的 MSD

<!-- tutorial-calls:start 0:examples/md_analysis/msd.json -->

对未折回的连续坐标，按式 {eq}`eq-msd` 平均。滞后 $k$ 增大时，可用起点数从 $T$ 降到 $T-k$。

$$
M(k)=\frac{\sum_{t=0}^{T-k-1}\sum_i\|\mathbf r_i(t+k)-\mathbf r_i(t)\|^2}{N(T-k)}
$$ (eq-msd-k)

长滞后尾部的不确定性通常更大，拟合时应检查不同时间窗。

**运行与参数**：操作：`md.msd`；输入：[msd.json](../../examples/md_analysis/msd.json)；本例的关键设置为 `method = "fft"`。；完整四入口模板：`canvas --template md.msd`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run msd.json --result-file receipt.json
```

**输出**：先打开 `msd_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

先检查零延迟及时间单位，再比较三个笛卡尔分量。总 MSD 应等于三分量之和。

在 0.20 ps，Ag 总 MSD 为 0.48 Å²。 归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/msd.json`)

<!-- md-figure:msd -->

<!-- tutorial-calls:end -->

## `atomic_msd` · 找出对 Ag 总 MSD 贡献最大的单个原子

<!-- tutorial-calls:start 1:examples/md_analysis/atomic_msd.json -->

保留原子编号，只在时间起点上求平均。

$$
M_i(k)=\frac{1}{T-k}\sum_{t=0}^{T-k-1}|\Delta\mathbf r_i(t,k)|^2
$$ (eq-msd-i)

对相同选择组再次取原子平均，应恢复式 {eq}`eq-msd-k`。少数高迁移率原子可能支配整体斜率。

**运行与参数**：操作：`md.atomic_msd`；输入：[atomic_msd.json](../../examples/md_analysis/atomic_msd.json)；本例的关键设置为 `method = "fft"`。；完整四入口模板：`canvas --template md.atomic_msd`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run atomic_msd.json --result-file receipt.json
```

**输出**：先打开 `atomic_msd_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

结合 atom_ids 分辨曲线。所选原子的逐原子 MSD 平均应与同选择的 msd 一致。

导出 8 个 Ag 原子的独立 MSD 序列。 归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/atomic_msd.json`)

<!-- md-figure:atomic_msd -->

<!-- tutorial-calls:end -->

## `atomic_displacement` · 追踪相对第一帧的位移

<!-- tutorial-calls:start 2:examples/md_analysis/atomic_displacement.json -->

每个原子都以保留轨迹的第一帧为参考，输出带符号的位移分量。

$$
\Delta\mathbf r_i(t)=\mathbf r_i(t)-\mathbf r_i(0)
$$ (eq-displacement)

首帧位移为零。相反方向的迁移可在平均位移中抵消，平方位移不会抵消。

**运行与参数**：操作：`md.atomic_displacement`；输入：[atomic_displacement.json](../../examples/md_analysis/atomic_displacement.json)；完整四入口模板：`canvas --template md.atomic_displacement`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run atomic_displacement.json --result-file receipt.json
```

**输出**：先打开 `atomic_displacement_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

输出 displacement 和 magnitude 记录参考初帧后的位移和模长。同一条轨迹的时间原点固定。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/atomic_displacement.json`)

<!-- md-figure:atomic_displacement -->

<!-- tutorial-calls:end -->

## `rmsd_rmsf` · 比较 I 子晶格相对参考结构的变化

<!-- tutorial-calls:start 3:examples/md_analysis/rmsd_rmsf.json -->

先按设置对齐轨迹。RMSD 对每帧跨原子平均，RMSF 对每个原子跨时间平均。

$$
\mathrm{RMSD}(t)=\sqrt{\frac1N\sum_i|\mathbf r_i(t)-\mathbf r_i^{\mathrm{ref}}|^2}
$$ (eq-rmsd)

$$
\mathrm{RMSF}_i=\sqrt{\left\langle|\mathbf r_i(t)-\langle\mathbf r_i\rangle_t|^2\right\rangle_t}
$$ (eq-rmsf)

检查是否去除了平移或转动后，再解释局部涨落。

**运行与参数**：操作：`md.rmsd_rmsf`；输入：[rmsd_rmsf.json](../../examples/md_analysis/rmsd_rmsf.json)；完整四入口模板：`canvas --template md.rmsd_rmsf`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run rmsd_rmsf.json --result-file receipt.json
```

**输出**：先打开 `rmsd_rmsf_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

RMSD 沿时间轴，RMSF 沿原子轴。扩散体系做整体配准前要考虑真实位移可能被移除。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/rmsd_rmsf.json`)

<!-- md-figure:rmsd_rmsf -->

<!-- tutorial-calls:end -->

## `van_hove` · 查看 0.20 ps 延迟的单粒子位移分布

<!-- tutorial-calls:start 4:examples/md_analysis/van_hove.json -->

对给定滞后下同一原子的位移模分箱。体积密度用球壳体积，径向密度用箱宽。

$$
G_{s,j}(k)=\frac{H_j(k)}{N(T-k)\Delta V_j}
$$ (eq-self-vh)

$$
p_j(k)=\frac{H_j(k)}{N(T-k)\Delta r_j}
$$ (eq-radial-vh)

有限半径范围会漏掉尾部概率。归一化分母仍包含落在范围外的样本。

**运行与参数**：操作：`md.van_hove`；输入：[van_hove.json](../../examples/md_analysis/van_hove.json)；本例的关键设置为 `r_max = 3.5`。；完整四入口模板：`canvas --template md.van_hove`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run van_hove.json --result-file receipt.json
```

**输出**：先打开 `van_hove_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

位移来自同一原子。这里采用径向概率密度，积分受 r_max 截断影响。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/van_hove.json`)

<!-- md-figure:van_hove -->

<!-- tutorial-calls:end -->

## `distinct_van_hove` · 查看延迟 0.20 ps 后其他原子相对初始 Ag 位置的分布

<!-- tutorial-calls:start 5:examples/md_analysis/distinct_van_hove.json -->

比较起始帧的中心与滞后帧的其他原子，排除同一原子身份。

$$
G_{d,j}(k)=\frac{\sum_t H^{A(t),B(t+k)}_j}{N_A(T-k)\Delta V_j}
$$ (eq-distinct-vh)

该量具有数密度单位。对于互不重叠的均匀组，远距离基线由邻居数密度决定。

**运行与参数**：操作：`md.distinct_van_hove`；输入：[distinct_van_hove.json](../../examples/md_analysis/distinct_van_hove.json)；本例的关键设置为 `r_max = 3.5`。；完整四入口模板：`canvas --template md.distinct_van_hove`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run distinct_van_hove.json --result-file receipt.json
```

**输出**：先打开 `distinct_van_hove_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

纵轴是壳层粒子数密度。用同一半径及归一化讨论峰位移动。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/distinct_van_hove.json`)

<!-- md-figure:distinct_van_hove -->

<!-- tutorial-calls:end -->

## `van_hove_series` · 并排检查多个延迟上的自项和互异项

<!-- tutorial-calls:start 6:examples/md_analysis/van_hove_series.json -->

在同一径向网格上逐个滞后计算式 {eq}`eq-self-vh`，把帧差换算为物理时间。

$$
t_k=k\Delta t_{\mathrm{frame}}
$$ (eq-lag)

比较不同滞后下的峰宽和长距离尾部时，固定分箱及归一化方式。

**运行与参数**：操作：`md.van_hove_series`；输入：[van_hove_series.json](../../examples/md_analysis/van_hove_series.json)；本例的关键设置为 `r_max = 3.5`。；完整四入口模板：`canvas --template md.van_hove_series`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run van_hove_series.json --result-file receipt.json
```

**输出**：先打开 `van_hove_series_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

两个热图分别给出径向自概率和互异数密度。比较峰位随延迟的变化时保留各自单位。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/van_hove_series.json`)

<!-- md-figure:van_hove_series -->

<!-- tutorial-calls:end -->

## `non_gaussian` · 检查均方位移是否掩盖快慢粒子差异

<!-- tutorial-calls:start 7:examples/md_analysis/non_gaussian.json -->

在三维空间，用位移四阶矩相对二阶矩平方的比值表征偏离高斯分布的程度。

$$
\alpha_2(t)=\frac{3\langle r^4(t)\rangle}{5\langle r^2(t)\rangle^2}-1
$$ (eq-ngp)

这里 $r$ 是位移模。零滞后分母为零，不能用该点判断运动是否高斯。

**运行与参数**：操作：`md.non_gaussian`；输入：[non_gaussian.json](../../examples/md_analysis/non_gaussian.json)；完整四入口模板：`canvas --template md.non_gaussian`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run non_gaussian.json --result-file receipt.json
```

**输出**：先打开 `non_gaussian_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

短延迟与长延迟的非高斯参数以同一空间维度比较。长延迟可用时间原点较少。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/non_gaussian.json`)

<!-- md-figure:non_gaussian -->

<!-- tutorial-calls:end -->

## `isf` · 在同一倒格矢观察自和相干中间散射函数

<!-- tutorial-calls:start 8:examples/md_analysis/isf.json -->

自项只关联同一原子，集体项关联整个选择组的密度波。

$$
F_s(\mathbf q,t)=\frac1N\sum_j\langle e^{i\mathbf q\cdot\Delta\mathbf r_j(t)}\rangle
$$ (eq-fs)

$$
\rho_{\mathbf q}(t)=\sum_j e^{i\mathbf q\cdot\mathbf r_j(t)}
$$ (eq-rhoq)

$$
F(\mathbf q,t)=\frac1N\langle\rho_{\mathbf q}(t_0+t)\rho_{\mathbf q}^*(t_0)\rangle_{t_0}
$$ (eq-fq)

自项在零滞后等于 1，集体项在零滞后给出静态结构因子。

**运行与参数**：操作：`md.isf`；输入：[isf.json](../../examples/md_analysis/isf.json)；完整四入口模板：`canvas --template md.isf`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run isf.json --result-file receipt.json
```

**输出**：先打开 `isf_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

用第 0 帧延迟识别两种归一化。q 是倒格矢坐标。表中复数以 real、imag 两字段保存。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/isf.json`)

<!-- md-figure:isf -->

<!-- tutorial-calls:end -->

## `dsf` · 将中间散射函数变换到频域

<!-- tutorial-calls:start 9:examples/md_analysis/dsf.json -->

由式 {eq}`eq-fq` 的正滞后序列作共轭延拓，乘时间窗后离散变换。

$$
S(\mathbf q,\nu)=\Delta t\sum_{k=-K}^K w_k F(\mathbf q,k\Delta t)e^{-2\pi i\nu k\Delta t}
$$ (eq-dsf)

这里用普通频率。时间窗改变峰宽，频率轴和谱强度的时间单位应按所选网格约定读取。

**运行与参数**：操作：`md.dsf`；输入：[dsf.json](../../examples/md_analysis/dsf.json)；完整四入口模板：`canvas --template md.dsf`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run dsf.json --result-file receipt.json
```

**输出**：先打开 `dsf_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

使用相同 q、帧间隔和窗函数比较谱线。谱峰宽度受最大延迟和窗函数影响。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/dsf.json`)

<!-- md-figure:dsf -->

<!-- tutorial-calls:end -->

## `four_point_susceptibility` · 判断未超过 0.80 Å 的粒子比例及其起伏

<!-- tutorial-calls:start 10:examples/md_analysis/four_point_susceptibility.json -->

统计位移小于阈值 $a$ 的原子比例，再对不同起始时刻计算方差。

$$
Q(t_0,t)=\frac1N\sum_i\mathbf1[|\Delta\mathbf r_i(t_0,t)|<a]
$$ (eq-overlap)

$$
\chi_4(t)=N\left(\langle Q^2\rangle_{t_0}-\langle Q\rangle_{t_0}^2\right)
$$ (eq-chi4)

峰值对应重叠率起伏最强的时间尺度，需注意长滞后有效样本数下降。

**运行与参数**：操作：`md.four_point_susceptibility`；输入：[four_point_susceptibility.json](../../examples/md_analysis/four_point_susceptibility.json)；完整四入口模板：`canvas --template md.four_point_susceptibility`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run four_point_susceptibility.json --result-file receipt.json
```

**输出**：先打开 `four_point_susceptibility_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

先读重叠随时间衰减，再读 $\chi_4$。少数原子的峰值只适合示范读图。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/four_point_susceptibility.json`)

<!-- md-figure:four_point_susceptibility -->

<!-- tutorial-calls:end -->

## `paired_residence` · 估计邻居持续处于截断范围之内的生存曲线

<!-- tutorial-calls:start 11:examples/md_analysis/paired_residence.json -->

用同一中心和邻居的身份定义配对指示量，邻居交换后不能沿用旧配对。

$$
h_{ij}(t)=\mathbf1[r_{ij}(t)<r_c]
$$ (eq-pair-h)

连续驻留要求每一帧都在截断内，见式 {eq}`eq-continuous`。

**运行与参数**：操作：`md.paired_residence`；输入：[paired_residence.json](../../examples/md_analysis/paired_residence.json)；完整四入口模板：`canvas --template md.paired_residence`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run paired_residence.json --result-file receipt.json
```

**输出**：先打开 `paired_residence_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

连续生存要求在中间帧仍有接触。使用 origins 判断某个滞后帧上的统计支撑。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/paired_residence.json`)

<!-- md-figure:paired_residence -->

<!-- tutorial-calls:end -->

## `residence` · 对外部选出的接触事件计算生存概率

<!-- tutorial-calls:start 12:examples/md_analysis/residence.json -->

对占据序列 $h_p$，统计所有有效起点中持续到第 $k$ 帧的比例。

$$
C_{\mathrm{cont}}(k)=\frac{\sum_{p,t}\prod_{s=0}^k h_p(t+s)}{\sum_{p,t}h_p(t)}
$$ (eq-continuous)

中途离开再返回的事件只会计入间歇相关。分母为零时应同时查看样本计数。

**运行与参数**：操作：`md.residence`；输入：[residence.json](../../examples/md_analysis/residence.json)；完整四入口模板：`canvas --template md.residence`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run residence.json --result-file receipt.json
```

**输出**：先打开 `residence_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

先用 pair_distances 的 contact 得到帧 × 原子对布尔阵列，再转置为接触 × 帧。输出第二列数组给出有效起点。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/residence.json`)

<!-- md-figure:residence -->

<!-- tutorial-calls:end -->

## `hydrogen_bonds` · 读取含氢真实体系的已有轨迹并累计氢键

实算输入　`examples/md_hbond_H2O/task.json`。输入准备、运行和结果对照见{ref}`完整教程 <hydrogen_bonds-tutorial>`。

## `ion_hopping` · 在固定的晶体学位点上识别 Ag 跳跃

<!-- tutorial-calls:start 13:examples/md_analysis/ion_hopping.json -->

根据原子与候选位点的周期距离分配最近位点。

$$
a_i(t)=\arg\min_s d_{\mathrm{PBC}}(\mathbf r_i(t),\mathbf R_s)
$$ (eq-site)

超过捕获半径标为未分配。判读跳跃时核对驻留要求，避免把边界附近的往返振动计入迁移。

**运行与参数**：操作：`md.ion_hopping`；输入：[ion_hopping.json](../../examples/md_analysis/ion_hopping.json)；完整四入口模板：`canvas --template md.ion_hopping`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run ion_hopping.json --result-file receipt.json
```

**输出**：先打开 `ion_hopping_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

算例输入　`examples/md_analysis/ion_hopping.json`。在项目根目录运行下列命令。

算例使用归档 AgI 轨迹和 48 个理想四面体位点。位点由 α-AgI 的 bcc 碘
子晶格和原模拟超胞变换生成。最近位点截断为 1.00 Å，至少驻留 3 个保存帧。
本例记录 13 次满足驻留阈值的跳跃。核对 `events` 中的位点编号和跳跃时间。 改变截断或驻留阈值时应重新统计。

<!-- tutorial-calls:end -->

## `site_occupancy` · 统计 Ag 在给定位点的占据

<!-- tutorial-calls:start 14:examples/md_analysis/site_occupancy.json -->

把逐帧位点标签转为占据比例。设 $T$ 为帧数，$N$ 为所选离子数。

$$
p_s=\frac1{TN}\sum_t\sum_i\mathbf1[a_i(t)=s]
$$ (eq-occupancy)

位点标签见式 {eq}`eq-site`。所有位点占据比例之和等于成功分配的离子观测所占比例。

**运行与参数**：操作：`md.site_occupancy`；输入：[site_occupancy.json](../../examples/md_analysis/site_occupancy.json)；完整四入口模板：`canvas --template md.site_occupancy`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run site_occupancy.json --result-file receipt.json
```

**输出**：先打开 `site_occupancy_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

算例输入　`examples/md_analysis/site_occupancy.json`。在项目根目录运行下列命令。

算例使用归档 AgI 轨迹和 48 个理想四面体位点。位点由 α-AgI 的 bcc 碘
子晶格和原模拟超胞变换生成。最近位点截断为 1.00 Å，至少驻留 3 个保存帧。
本例约 20.52% 的原子帧未分配到位点。比较 `occupancy` 时请同时记录这一比例。 改变截断或驻留阈值时应重新统计。

<!-- tutorial-calls:end -->

## `migration_network` · 把跨位点事件累积为有向迁移网络

<!-- tutorial-calls:start 15:examples/md_analysis/migration_network.json -->

用位点作为节点，按跳跃方向累计事件。

$$
C_{ab}=\sum_{e}\mathbf1[s_e^{\mathrm{from}}=a]\mathbf1[s_e^{\mathrm{to}}=b]
$$ (eq-network)

用过滤后的位点标签统计从 $a$ 出发的暴露时间 $t_a$。设 $T$ 为保存的帧数。因果模式按相邻帧对的起点计，回顾模式按全部保存帧计。

$$
\begin{aligned}
k_{ab}&=\frac{C_{ab}}{t_a},&
t_a&=\Delta t\sum_i\sum_{n=1}^{N_{\rm exp}}\mathbf1[a_i(n)=a],\\
N_{\rm exp}&=
\begin{cases}
T-1,&\texttt{causal},\\
T,&\texttt{retrospective}.
\end{cases}
\end{aligned}
$$ (eq-md-hop-exposure)

这里 $i$ 遍历所选离子，帧编号从 1 到 $T$。本例沿用默认的 `retrospective`，所以第 $T$ 帧参与归一化。若 $\Delta t$ 用 ps，速率单位为 ps⁻¹。暴露时间为零的行按程序约定显示为零，需结合暴露计数解释。

有向计数区分正反跳跃。若要解释为跃迁率，还须按起点的实际驻留时间归一化。

**运行与参数**：操作：`md.migration_network`；输入：[migration_network.json](../../examples/md_analysis/migration_network.json)；完整四入口模板：`canvas --template md.migration_network`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run migration_network.json --result-file receipt.json
```

**输出**：先打开 `migration_network_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

算例输入　`examples/md_analysis/migration_network.json`。在项目根目录运行下列命令。

算例使用归档 AgI 轨迹和 48 个理想四面体位点。位点由 α-AgI 的 bcc 碘
子晶格和原模拟超胞变换生成。最近位点截断为 1.00 Å，至少驻留 3 个保存帧。
本例的 `hop_counts` 共 13 次。矩阵行对应初始位点，列对应目标位点。 改变截断或驻留阈值时应重新统计。

<!-- tutorial-calls:end -->

## 常见问题排查

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 直接改法 |
| --- | --- | --- |
| `msd` 或 `atomic_displacement` 出现周期性折返平台 | 输入轨迹未做坐标解卷（unwrap） | 导出/传入展开坐标，确保跨越周期边界时位移连续 |
| `non_gaussian` 参数 $\alpha_2(t)$ 在短时突然飙升 | 初始几帧存在个别高速碰撞或极端低统计采样 | 增大时间原点平均数，关注中间扩散过渡区的峰值位置 |
| `isf` / `dsf` 在低频出现剧烈吉布斯振铃 | 延迟时间截断太早，$F(q, t)$ 尚未衰减到零 | 延长轨迹或使用适当窗函数截断后再做傅里叶变换 |
| `migration_network` 统计到的总跳跃数远低于实际 | 参考位点列表不完整或捕获半径过窄导致漏判 | 先用 `site_occupancy` 检查未归属位点的比例 |

## 练习题

1. **区分平均 `msd` 与 `atomic_msd`**\
   为什么在固态缺陷或部分熔化体系里，仅看平均 `msd` 可能误判所有离子都在均匀扩散？`atomic_msd` 如何揭示快慢分化？

   *验收思路*：少数高速通道离子就能大幅拉高全体均值；逐原子检查 `atomic_msd` 可以直接把少数快离子和绝大多数局域振动原子剥离开。

2. **用 `van_hove` 自项识别跳跃迁移**\
   对比纯 Fick 扩散的单一高斯钟形曲线，如果 `van_hove` 在延迟 `0.20 ps` 后于 $r \approx 2.00\text{–}3.00$ Å 处出现第二小峰，这说明什么微观机制？

   *验收思路*：第二峰对应离子跨越势垒跳入相邻平衡位点的特征距离，是固态/超离子导体典型“间歇跳跃扩散”的指纹，也常伴随 `non_gaussian` 参数 $\alpha_2 > 0$。

3. **比较 `paired_residence` 与 `residence`**\
   简述二者在输入数据上的本质区别。

   *验收思路*：`paired_residence` 直接从原始轨迹按距离截断判定邻居接触；`residence` 接收外部已筛选好的布尔接触事件序列，便于复用自定义氢键或配位判据。

4. **解读 `rmsd_rmsf` 在超离子导体里的对比**\
   在 $\alpha$-AgI 中，对比 Ag 与 I 两种元素的 `rmsf`，预期哪一种明显更高？为什么骨架稳定性对 `ion_hopping` 至关重要？

   *验收思路*：熔融亚晶格 Ag 的 `rmsf` 远高于构成体心立方骨架的 I；若骨架本身发生整体漂移或坍塌，基于固定晶体学位点的 `ion_hopping` 与 `site_occupancy` 将失去物理意义。

5. **排查 `four_point_susceptibility` 的截断距离选择**\
   把 $\chi_4$ 中的位移阈值从 `0.80 Å` 改为 `0.10 Å` 或 `5.00 Å`，重重叠函数 $Q(t)$ 分别会发生什么极端变化？

   *验收思路*：阈值过小（`0.10 Å`）时几乎所有原子因热振动瞬间“失活”，$Q(t)$ 迅速跌零；过大（`5.00 Å`）时短时间内几乎全员停留，均难以分辨真实的动力学异质性峰值。

## 参考文献

1. L. Van Hove, "Correlations in space and time and Born approximation scattering in systems of interacting particles," *Phys. Rev.* **95**, 249–262 (1954).
2. A. Rahman, "Correlations in the motion of atoms in liquid argon," *Phys. Rev.* **136**, A405–A411 (1964).
3. C. Toninelli, M. Wyart, L. Berthier, G. Biroli, and J.-P. Bouchaud, "Dynamical susceptibility of glass formers: Contrasting the predictions of theoretical scenarios," *Phys. Rev. E* **71**, 041505 (2005).
