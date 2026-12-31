# MD 实操 3 · 速度相关、扩散和离子输运

[MD 主教程](13_md.md) · [覆盖与证据](public_subfunctions.md)

速度自相关在频域给出振动谱。扩散系数来自展开坐标的长时 MSD 斜率。三维各向同性扩散区满足 

$$
D=\frac16\frac{d\,\mathrm{MSD}}{dt}
$$ (eq-d3)

电荷加权 MSD 的自项对应 Nernst–Einstein 估计，集体项还包含不同离子之间的关联。Green–Kubo 用电流自相关的积分估计同一集体量，两种估计都需要考察时间窗和轨迹长度。

本组 AgI 算例使用同一归档轨迹。每节分别给出该分析所需的完整请求。

电导与长度收敛分析读取第 61 至 166 帧，对应 0.60–1.65 ps。

## 本章物理导读与 15 项输运选型表

要得到发表级的扩散系数与离子电导率，**光把斜率算出来远远不够**——你还必须分清自项与集体项、核验线性扩散区增长指数、交叉比对 Einstein 与 Green–Kubo 两条路线，并把独立重复轨迹正确池化。本章 15 项子操作构成完整的输运诊断流水线：

```{tabularcolumns} \X{26}{100}\X{28}{100}\X{46}{100}
```

| 输运分析层级 | 对应子操作 | 核心物理量与注意事项 |
| --- | --- | --- |
| 速度关联与振动谱 | `vacf`、`vdos`、`velocity_spectrum` | 归一化衰减、声子态密度及由坐标差分重建速度 |
| 示踪扩散与窗口诊断 | `diffusion_coefficient`、`diffusion_diagnostics`、`msd_fit`、`diffusion_tensor` | 三维/单轴斜率换算、增长指数与各向异性张量 |
| 集体电导与 Haven 比 | `diffusion_decomposition`、`ionic_conductivity`、`haven_ratio` | 自项 vs 交叉项、$\sigma_{\rm NE}$ vs $\sigma$ 及协同关联 |
| Green–Kubo 电流积分 | `green_kubo_conductivity`、`green_kubo_species` | 积分平台判读与 Ag–Ag / I–I / Ag–I 分解 |
| 收敛、池化与温依拟合 | `transport_convergence`、`transport_pool`、`arrhenius` | 轨迹截长收敛、独立副本加权池化与活化能 $E_a$ |

## `vacf` · 用保存的 Ag 速度计算归一化速度自相关

<!-- tutorial-calls:start 0:examples/md_analysis/vacf.json -->

先对同一原子的速度矢量做多时间起点内积平均，再除以零滞后值。

$$
C_v(k)=\frac{\langle\mathbf v_i(t+k)\cdot\mathbf v_i(t)\rangle_{i,t}}{\langle|\mathbf v_i(t)|^2\rangle_{i,t}}
$$ (eq-vacf)

分母使用全部帧。归一化曲线从 1 开始，负值表示速度方向出现反相关。

**运行与参数**：操作：`md.vacf`；输入：[vacf.json](../../examples/md_analysis/vacf.json)；完整四入口模板：`canvas --template md.vacf`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run vacf.json --result-file receipt.json
```

**输出**：先打开 `vacf_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

比较首个点与 1，查看正负振荡及衰减。帧间隔决定可分辨的振动频带。

零延迟的归一化速度自相关为 1.00。 归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/vacf.json`)

<!-- md-figure:vacf -->

<!-- tutorial-calls:end -->

## `vdos` · 把 Ag 的速度自相关转换为振动谱

<!-- tutorial-calls:start 1:examples/md_analysis/vdos.json -->

对每个速度分量减去时间均值，乘 Hann 窗后求单边功率谱。除直流和可能存在的 Nyquist 点外，正频率权重加倍。

$$
P_m=\frac{c_m}{\sum_t w_t^2}\sum_{i,\alpha}\left|\sum_t w_t(v_{i\alpha,t}-\bar v_{i\alpha})e^{-2\pi i mt/T}\right|^2
$$ (eq-vdos-p)

$$
g_m=\frac{P_m}{\int P(\nu)\,d\nu}
$$ (eq-vdos)

程序先按完整频段归一到单位面积，再截取指定频率范围。这里的积分不采用谐声子 DOS 的 $3N$ 计数。

**运行与参数**：操作：`md.vdos`；输入：[vdos.json](../../examples/md_analysis/vdos.json)；完整四入口模板：`canvas --template md.vdos`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run vdos.json --result-file receipt.json
```

**输出**：先打开 `vdos_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

读取谱峰频率（THz），用相同归一和截断比较其他元素。短有限温轨迹的谱线会随分析窗口变化。

在所绘频带内的最高峰为 0.50 THz。 归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/vdos.json`)

<!-- md-figure:vdos -->

<!-- tutorial-calls:end -->

## `velocity_spectrum` · 同时导出未归一速度自相关和相对频谱

<!-- tutorial-calls:start 2:examples/md_analysis/velocity_spectrum.json -->

对有量纲的速度内积相关 $C_k$ 乘半余弦窗，按第一类离散余弦变换生成频谱。

$$
S_m=\Delta t_{\rm fs}\left[C_0+2\sum_{k=1}^{K-1}w_k C_k\cos\frac{\pi mk}{K}\right]
$$ (eq-velocity-spectrum)

$$
\nu_m=\frac{m}{2K\,\Delta t_{\rm ps}}\quad(0\leq m\leq K)
$$ (eq-velocity-spectrum-grid)

频率单位为 THz。相关函数 $C_k$ 的单位是 Å²/ps²，谱幅沿用兼容输出的尺度。单位面积 VDOS 应读取对应的 VDOS 输出。

窗函数 $w_k=(1+\cos(\pi k/K))/2$ 在末端为零。零滞后只计一次。代码的谱幅乘以以 fs 计的帧间隔，频率轴使用以 ps 计的帧间隔。

**运行与参数**：操作：`md.velocity_spectrum`；输入：[velocity_spectrum.json](../../examples/md_analysis/velocity_spectrum.json)；完整四入口模板：`canvas --template md.velocity_spectrum`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run velocity_spectrum.json --result-file receipt.json
```

**输出**：先打开 `velocity_spectrum_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

检查 velocity_source 为 saved，并核对频率和时延单位。使用 difference 时结果由间隔差分速度得到。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/velocity_spectrum.json`)

<!-- md-figure:velocity_spectrum -->

<!-- tutorial-calls:end -->

## `diffusion_coefficient` · 按三维 Einstein 关系拟合一个示范窗口

<!-- tutorial-calls:start 3:examples/md_analysis/diffusion_coefficient.json -->

在长时线性段拟合 MSD，允许有截距。斜率 $b$ 需按所取空间维数 $d$ 换算。

$$
M(t)\simeq a+bt
$$ (eq-diff-fit)

$$
D=\frac{b}{2d}
$$ (eq-einstein-slope)

斜率若用 Å²/ps，换成 cm²/s 时乘 $10^{-4}$。弹道段不能用于这一拟合。

**运行与参数**：操作：`md.diffusion_coefficient`；输入：[diffusion_coefficient.json](../../examples/md_analysis/diffusion_coefficient.json)；完整四入口模板：`canvas --template md.diffusion_coefficient`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run diffusion_coefficient.json --result-file receipt.json
```

**输出**：先打开 `diffusion_coefficient_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

JSON 标量为 D（cm²/s）和 R²。拟合分数作用于 lag 索引。先看 MSD 与诊断窗口，再决定能否报告扩散系数。

窗口拟合给出 9.87e-5 cm²/s，R² 为 1.00。 归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/diffusion_coefficient.json`)

<!-- tutorial-calls:end -->

## `diffusion_diagnostics` · 检查扩散拟合是否具备窗口与统计支撑

<!-- tutorial-calls:start 4:examples/md_analysis/diffusion_diagnostics.json -->

正常扩散时 MSD 近似随时间一次增长，可用对数斜率辅助判读。

$$
\beta_{[1,2]}=\frac{\ln[M(t_2)/M(t_1)]}{\ln(t_2/t_1)}
$$ (eq-growth)

自动扩散窗对一组平移、扩展或缩短后的邻近窗口重新拟合。设 $b$ 为当前线性窗的 MSD 斜率，$b_j$ 为邻近窗斜率，诊断量为

$$
r_{\rm shift}=\frac{\max_j|b_j-b|}{|b|}
$$ (eq-md-window-slope-shift)

对于正斜率窗，代码还比较同一窗口前后两半的斜率差。

$$
r_{\rm half}=\frac{|b_{\rm early}-b_{\rm late}|}{b}
$$ (eq-md-window-half-stability)

自动搜索要求 $r_{\rm half}\le0.25$。认定扩散窗时至少需 12 个有效滞后，且结束滞后与起始滞后的比至少为 1.50。还需 $b>0$、$R^2\ge0.98$、$0.80\le\beta\le1.20$、$r_{\rm shift}\le0.30$。条件不齐时仍可报告表观拟合量，已识别扩散系数留空。

程序用窗口两端的正时间和正 MSD 计算这一指数。窗口内若近似为幂律，它给出该幂律的指数。判断是否处于扩散区间时还应比较斜率与窗口稳定性。

**运行与参数**：操作：`md.diffusion_diagnostics`；输入：[diffusion_diagnostics.json](../../examples/md_analysis/diffusion_diagnostics.json)；完整四入口模板：`canvas --template md.diffusion_diagnostics`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run diffusion_diagnostics.json --result-file receipt.json
```

**输出**：先打开 `diffusion_diagnostics_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

读取 status、reasons 及 apparent_D_cm2_s。只有定义了物理扩散区且结果具备统计支持时，才把 D 当材料量。

此窗口的诊断状态为 not_identified。 归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/diffusion_diagnostics.json`)

<!-- md-figure:diffusion_diagnostics -->

<!-- tutorial-calls:end -->

## `msd_fit` · 在 MSD 的末段做分量线性拟合

<!-- tutorial-calls:start 5:examples/md_analysis/msd_fit.json -->

在指定滞后区间内拟合带截距直线。

$$
b=\frac{\sum_j(t_j-\bar t)(M_j-\bar M)}{\sum_j(t_j-\bar t)^2}
$$ (eq-msd-slope)

自动窗口还使用 {eq}`eq-growth` 的端点指数与窗口移动后的斜率变化。固定电导率拟合共享同一个正滞后区间，避免改变拟合窗口就改变 Haven 比的解释。
对 $R$ 条独立且可比较的副本，按各滞后的起点数合并曲线后重算目标量。若 $X_{(-r)}$ 表示删去第 $r$ 条副本后的完整估计，则副本层面的删一标准误为

$$
{\rm SE}_{\rm jack}=\sqrt{\frac{R-1}{R}
\sum_{r=1}^R(X_{(-r)}-\bar X_{(-\cdot)})^2}
$$ (eq-md-replica-jackknife)

至少需要三条独立副本，且各次删一后的目标量都有定义。每次按 {eq}`eq-pool` 重新合并对应滞后的起点数，保留同一拟合或积分窗口。对 Haven 比重算分子和分母后再求比。不等长副本的标准误用于描述敏感性。

用式 {eq}`eq-diff-fit` 换算扩散系数。若输入时间为 fs，须先与拟合接口的单位约定对齐。

**运行与参数**：操作：`md.msd_fit`；输入：[msd_fit.json](../../examples/md_analysis/msd_fit.json)；本例的关键设置为 `method = "manual"`。；完整四入口模板：`canvas --template md.msd_fit`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run msd_fit.json --result-file receipt.json
```

**输出**：先打开 `msd_fit_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

检查实际拟合的时间点、各分量斜率及截距。末端拟合是明确的分析选择，长延迟统计支撑应另行核对。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/msd_fit.json`)

<!-- md-figure:msd_fit -->

<!-- tutorial-calls:end -->

## `diffusion_tensor` · 由位移协方差估算笛卡尔扩散张量

<!-- tutorial-calls:start 6:examples/md_analysis/diffusion_tensor.json -->

把位移外积按原子和时间起点平均，逐分量拟合长时斜率。

$$
D_{\alpha\beta}=\frac12\frac{d}{dt}\langle\Delta r_\alpha\Delta r_\beta\rangle
$$ (eq-diff-tensor)

对角元体现各方向扩散，非对角元反映方向耦合。迹除以所取维数给出方向平均值。

**运行与参数**：操作：`md.diffusion_tensor`；输入：[diffusion_tensor.json](../../examples/md_analysis/diffusion_tensor.json)；完整四入口模板：`canvas --template md.diffusion_tensor`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run diffusion_tensor.json --result-file receipt.json
```

**输出**：先打开 `diffusion_tensor_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

检查协方差迹与总 MSD 同量纲，再比较各轴和非对角分量。使用固定晶胞，短运行中的张量只用作诊断。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/diffusion_tensor.json`)

<!-- md-figure:diffusion_tensor -->

<!-- tutorial-calls:end -->

## `diffusion_decomposition` · 把集体 MSD 分成自项和不同原子的交叉项

<!-- tutorial-calls:start 7:examples/md_analysis/diffusion_decomposition.json -->

自项先平方再跨原子求和，集体项先求和再平方。

$$
M_c=\frac1N\left\langle\left|\sum_i\Delta\mathbf r_i\right|^2\right\rangle
$$ (eq-collective)

$$
M_{\mathrm{distinct}}=M_c-M_{\mathrm{self}}
$$ (eq-distinct)

自项按式 {eq}`eq-msd` 定义。异粒子关联可能为负，表示部分位移相互抵消。

**运行与参数**：操作：`md.diffusion_decomposition`；输入：[diffusion_decomposition.json](../../examples/md_analysis/diffusion_decomposition.json)；完整四入口模板：`canvas --template md.diffusion_decomposition`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run diffusion_decomposition.json --result-file receipt.json
```

**输出**：先打开 `diffusion_decomposition_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

各量按 Ag 原子数归一化。逐延迟检查集体量等于自项与互异项之和。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/diffusion_decomposition.json`)

<!-- md-figure:diffusion_decomposition -->

<!-- tutorial-calls:end -->

## `ionic_conductivity` · 用电荷位移的 Einstein 关系比较 NE 与集体估计

<!-- tutorial-calls:start 8:examples/md_analysis/ionic_conductivity.json -->

设 $q_i$ 为实际电荷，$T$ 为绝对温度。集体电导率取总电荷位移二阶矩的长时斜率。

$$
\sigma_{\mathrm{charge}}=\frac{1}{2dVk_BT}\frac{d}{dt}\left\langle\left|\sum_i q_i\Delta\mathbf r_i\right|^2\right\rangle
$$ (eq-sigma-charge)

Einstein 电导率的体积因子取参考体积 $V_{\rm ref}$，默认等于固定模拟胞体积。指定有效体积时，用同一参考体积同时换算自项和集体项。

$$
\sigma_{\rm charge}=
\frac{e^2\,10^{-20}}{2d\,k_BT\,V_{\rm ref}}\,
\frac{dM_{q,\text{\AA}^2}}{dt_{\rm s}} .
$$ (eq-md-charge-fit-normalization)

$M_{q,\text{\AA}^2}$ 的输入电荷用基本电荷的倍数，位移用 Å。$k_B$ 和 $e$ 取 SI，$V_{\rm ref}$ 用 m³，拟合时间轴用秒。输出 S/m。

仅保留各粒子的自项得到 Nernst–Einstein 估计。

$$
\sigma_{\mathrm{NE}}=\frac{\sum_i q_i^2D_i}{Vk_BT}
$$ (eq-sigma-ne)

若输入电荷按元电荷计，换算 SI 时须包含元电荷平方。

**运行与参数**：操作：`md.ionic_conductivity`；输入：[ionic_conductivity.json](../../examples/md_analysis/ionic_conductivity.json)；本例的关键设置为 `temperature_k = 656.96`。；完整四入口模板：`canvas --template md.ionic_conductivity`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run ionic_conductivity.json --result-file receipt.json
```

**输出**：先打开 `ionic_conductivity_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

电荷为 +1 和 −1 的形式电荷。读两个 MSD 的斜率及单位和拟合窗口，轨迹长度只支持观察窗口敏感性。

该窗口给出 NE 估计 404.20 S/m 和集体估计 150.10 S/m。 归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/ionic_conductivity.json`)

<!-- md-figure:ionic_conductivity -->

<!-- tutorial-calls:end -->

## `haven_ratio` · 用同一电荷位移记录计算 Haven 比

<!-- tutorial-calls:start 9:examples/md_analysis/haven_ratio.json -->

本例的 Haven 比采用式 {eq}`eq-haven`。用相同时间窗分别拟合式 {eq}`eq-sigma-ne` 与式 {eq}`eq-sigma-charge`，避免时间窗差异混入相关效应。集体斜率接近零时，比值对噪声极敏感。

**运行与参数**：操作：`md.haven_ratio`；输入：[haven_ratio.json](../../examples/md_analysis/haven_ratio.json)；本例的关键设置为 `temperature_k = 656.96`。；完整四入口模板：`canvas --template md.haven_ratio`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run haven_ratio.json --result-file receipt.json
```

**输出**：先打开 `haven_ratio_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

本例采用的比值定义为

$$
H=\frac{\sigma_{\mathrm{NE}}}{\sigma_{\mathrm{charge}}}
$$ (eq-haven)

先分开检查两个电导率的拟合，集体斜率不稳时比值也会不稳。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/haven_ratio.json`)

<!-- md-figure:haven_ratio -->

<!-- tutorial-calls:end -->

## `green_kubo_conductivity` · 从集体电流自相关积分估计离子电导率

<!-- tutorial-calls:start 10:examples/md_analysis/green_kubo_conductivity.json -->

总电流取所有带电粒子的速度加权和。

$$
\mathbf J(t)=\sum_i q_i\mathbf v_i(t)
$$ (eq-current)

$$
\sigma(t)=\frac1{dVk_BT}\int_0^t\langle\mathbf J(0)\cdot\mathbf J(s)\rangle\,ds
$$ (eq-green-kubo)

这里使用总电流，未预先除以体积。积分曲线的平台比单个末端点更有解释力。

**运行与参数**：操作：`md.green_kubo_conductivity`；输入：[green_kubo_conductivity.json](../../examples/md_analysis/green_kubo_conductivity.json)；本例的关键设置为 `temperature_k = 656.96`。；完整四入口模板：`canvas --template md.green_kubo_conductivity`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run green_kubo_conductivity.json --result-file receipt.json
```

**输出**：先打开 `green_kubo_conductivity_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

查看自相关衰减和积分曲线。用多个窗口检查平台，瞬时峰值没有稳态电导率含义。

0.20–0.50 ps 窗内的表观估计为 196.70 S/m。积分曲线仍有起伏，状态为 `not_identified`。 归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/green_kubo_conductivity.json`)

<!-- md-figure:green_kubo_conductivity -->

<!-- tutorial-calls:end -->

## `green_kubo_species` · 分辨 Ag–Ag、I–I 和 Ag–I 对集体电流的贡献

<!-- tutorial-calls:start 11:examples/md_analysis/green_kubo_species.json -->

按元素拆分电流，合并同类项和不同元素间的交叉项。

$$
C_{ab}(t)=\langle\mathbf J_a(0)\cdot\mathbf J_b(t)\rangle
$$ (eq-species-current)

$$
C(t)=\sum_a C_{aa}(t)+\sum_{a<b}[C_{ab}(t)+C_{ba}(t)]
$$ (eq-total-current)

把总相关代入式 {eq}`eq-green-kubo`。不同元素交叉项可以相互抵消。

**运行与参数**：操作：`md.green_kubo_species`；输入：[green_kubo_species.json](../../examples/md_analysis/green_kubo_species.json)；本例的关键设置为 `temperature_k = 656.96`。；完整四入口模板：`canvas --template md.green_kubo_species`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run green_kubo_species.json --result-file receipt.json
```

**输出**：先打开 `green_kubo_species_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

同种项含自项和互异项，异种项含组间交叉贡献。保留符号，核对分项之和能恢复总曲线。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/green_kubo_species.json`)

<!-- md-figure:green_kubo_species -->

<!-- tutorial-calls:end -->

## `transport_convergence` · 在固定延迟窗内检查不同轨迹截长的输运估计

<!-- tutorial-calls:start 12:examples/md_analysis/transport_convergence.json -->

在相同电荷、轴向和温度下，比较截断时间或轨迹长度改变后的估计。

$$
\Delta\sigma=\sigma(t_2)-\sigma(t_1)
$$ (eq-transport-change)

用分块波动判断变化是否显著，避免在噪声最大的尾端挑选一个吻合值。

**运行与参数**：操作：`md.transport_convergence`；输入：[transport_convergence.json](../../examples/md_analysis/transport_convergence.json)；本例的关键设置为 `temperature_k = 656.96`。；完整四入口模板：`canvas --template md.transport_convergence`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run transport_convergence.json --result-file receipt.json
```

**输出**：先打开 `transport_convergence_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

三个前缀共享数据。比较 NE、Einstein 集体、Green–Kubo 与 Haven 的长度漂移。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/transport_convergence.json`)

<!-- md-figure:transport_convergence -->

<!-- tutorial-calls:end -->

## `transport_pool` · 合并相同条件的独立重复轨迹

实算输入　`examples/md_pool_AgI/task.json`。输入准备、运行和结果对照见{ref}`完整教程 <transport_pool-tutorial>`。

## `arrhenius` · 由多温度的扩散数据拟合活化能

实算输入　`examples/md_arrhenius_Ar/task.json`。输入准备、运行和结果对照见{ref}`完整教程 <arrhenius-tutorial>`。

<!-- tutorial-calls:start 13:examples/md_analysis/standalone-msd-fit/task.json -->

## 从已保存的 MSD 数据拟合

从归档表读取实际时间和 MSD 列，按式 {eq}`eq-msd-slope` 估计斜率，再用式 {eq}`eq-diff-fit` 换算。只保留均值的表无法重建独立轨迹的统计误差。

**运行与参数**：操作：`md.msd_fit`；输入：[task.json](../../examples/md_analysis/standalone-msd-fit/task.json)；本例的关键设置为 `method = "manual"`。；完整四入口模板：`canvas --template md.msd_fit`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis/standalone-msd-fit
canvas --run task.json --result-file receipt.json
```

**输出**：先打开 `results/analysis.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

对照归档数组的单位、时间窗和原子组。相关函数和扩散量要使用相同帧间隔与选择范围。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 14:examples/md_analysis/velocity-difference/task.json -->

## 用坐标差分重建速度

对未折回坐标求时间梯度，内部帧用中心差分，首末帧用单侧差分。

$$
\mathbf v_{i,n}\simeq\frac{\mathbf r_{i,n+1}-\mathbf r_{i,n-1}}{2\Delta t}
$$ (eq-velocity-diff)

差分后帧数不变，采样间隔决定 Nyquist 上限。再按式 {eq}`eq-velocity-spectrum` 求谱。

**运行与参数**：操作：`md.velocity_spectrum`；输入：[task.json](../../examples/md_analysis/velocity-difference/task.json)；完整四入口模板：`canvas --template md.velocity_spectrum`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis/velocity-difference
canvas --run task.json --result-file receipt.json
```

**输出**：先打开 `results/analysis.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

对照归档数组的单位、时间窗和原子组。相关函数和扩散量要使用相同帧间隔与选择范围。

<!-- tutorial-calls:end -->

## 常见问题排查

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 直接改法 |
| --- | --- | --- |
| `green_kubo_conductivity` 积分尾部持续发散或剧烈抖动 | 电流自相关尾部统计噪声随积分上限累积 | 缩短积分截断至关联衰减零区，或改用多条独立副本平均后积分 |
| Einstein `sigma` 与 `green_kubo` 对不上 | 拟合窗尚未进入真正线性扩散区，或两条轨迹使用了不同帧间隔 | 先跑 `diffusion_diagnostics` 检查增长指数，再统一温度/体积/电荷表 |
| `vdos` 在零频 $\omega = 0$ 处出现非预期高值 | 存在刚体整体扩散（对应 $D \propto \mathrm{VDOS}(0)$）或速度未去漂移 | 液体/超离子导体零频非零属正常物理；绝缘固相须扣除质心漂移 |
| `arrhenius` 活化能误差极大或弯曲 | 低温点仍处亚扩散平台，或跨越了结构相变温度 | 只纳入满足扩散诊断的温度点，并检查 $\ln D$–$1/T$ 是否分段线性 |

## 练习题

1. **连接 `vacf` 零频与扩散系数**\
   对比固态 I 骨架与快离子 Ag 亚晶格，预期哪个物种的 `vdos` 在 $\omega = 0$ 处的取值严格大于零？它与扩散系数 $D$ 是什么关系？

   *验收思路*：根据 Green–Kubo 关系 $D = \frac{1}{3}\int_0^\infty \langle\mathbf v(0)\cdot\mathbf v(t)\rangle dt$，正是流动的 Ag 离子在 $\omega = 0$ 处具有非零谱密度；局域振动的 I 骨架在零频处趋近零。

2. **用 `diffusion_decomposition` 拆解相关性**\
   说明把集体电荷 MSD 拆为自项与不同离子交叉项后，如果交叉项总和为负值，Haven 比 $H = \sigma_{\rm NE}/\sigma$ 会大于 1 还是小于 1？

   *验收思路*：负的交叉项会压低集体电导率 $\sigma$（低于理想 $\sigma_{\rm NE}$），因此 $H > 1$。

3. **比较 `transport_pool` 与 `md.concat`**\
   为什么三条不同随机种子的独立 $\alpha$-AgI 轨迹必须用 `transport_pool` 汇总，而**绝不能**用 `md.concat` 强行首尾拼成一条长轨迹？

   *验收思路*：独立副本在拼接点坐标不连续，强行 `concat` 会制造巨大的虚假跨步位移，彻底毁掉 MSD 和速度自相关；`transport_pool` 保持各副本独立并按有效权重合并统计量与误差棒。

4. **识别 `transport_convergence` 的截长趋势**\
   如果轨迹长度从 `10 ps` 翻倍到 `20 ps` 时，自电导率 $\sigma_{\rm NE}$ 几乎不动，但集体电导率 $\sigma$ 仍在大幅波动，下一步最该做什么？

   *验收思路*：集体交叉关联收敛慢于单粒子自项；应优先增加独立轨迹副本数并继续延长采样时长，而非只盯着单一短轨迹调拟合窗。

5. **排查 `velocity_spectrum` 与原生 `vacf` 的差异**\
   当轨迹里只保存了坐标而没有保存速度时，用中心坐标差分重建速度会带来什么高频失真？

   *验收思路*：有限时间步差分相当于对真实速度谱乘上 sinc 滤波因子，在接近 Nyquist 截止频率的高频端会显著压低谱峰并引入相位平滑。

## 参考文献

1. M. S. Green, "Markoff random processes and the statistical mechanics of time-dependent phenomena. II. Irreversible processes in fluids," *J. Chem. Phys.* **22**, 398–413 (1954).
2. R. Kubo, "Statistical-mechanical theory of irreversible processes. I," *J. Phys. Soc. Jpn.* **12**, 570–586 (1957).
3. G. E. Murch, "The Haven ratio in fast ionic conductors," *Solid State Ionics* **7**, 177–198 (1982).
