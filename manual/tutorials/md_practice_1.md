# MD 实操 1 · 结构、近邻与局域有序

[MD 主教程](13_md.md) · [覆盖与证据](public_subfunctions.md)

RDF 按距离统计近邻，并用相同密度下的球壳计数归一化。从 RDF 第一谷选定近邻截断后，配位数回答有多少邻居，键角和键取向序参量回答邻居如何排列。沿一轴的层剖面用于比较组分，体素占据图用于定位三维高概率区域。

本组 AgI 算例使用同一归档轨迹。每节分别给出该分析所需的完整请求。

## 本章物理导读与 15 项分析选型表

拿到一条平衡后的分子动力学轨迹，第一步不是急着算扩散系数，而是确认“原子周围的局域环境长什么样、有没有熔化或相分离”。下表按分析目标归类本章全部 15 个子操作（均复用归档 $\alpha$-AgI 轨迹，`examples/md_analysis/`），帮你一秒挑出对应接口：

```{tabularcolumns} \X{25}{100}\X{26}{100}\X{49}{100}
```

| 你想回答的问题 | 对应子操作 | 核心参数与物理判据 |
| --- | --- | --- |
| 第一近邻键长与截断谷底在哪 | `rdf`、`time_resolved_rdf`、`rdf_2d` | `r_max` 须小于半盒长；观察峰位随时间是否漂移 |
| 平均有多少个最近邻原子 | `coordination_number`、`dynamic_coordination` | 积分上限取 RDF 第一谷底；跟踪单帧配位起伏 |
| 局部多面体几何与化学偏好 | `angle_distribution`、`bond_histogram`、`sro` | I–Ag–I 键角分布与 Warren–Cowley 短程序参量 |
| 有没有有序晶体核或取向变化 | `steinhardt`、`steinhardt_series`、`crystallinity` | $q_l$ / $w_l$ 键取向序参量及固态样原子比例 |
| 沿某轴的分层、三维占据与畸变 | `layer_profile`、`sdf`、`pair_distances`、`non_affine` | 密度剖面、体素占据、特定原子对与 $D^2_{\min}$ |

## `rdf` · 定位 Ag 周围 I 的第一近邻壳层

<!-- tutorial-calls:start 0:examples/md_analysis/rdf.json -->

第 $t$ 帧中，从 $N_A$ 个中心出发，记第 $j$ 个径向箱内的邻居计数为 $H_{tj}$。程序按周期镜像搜索，排除原子与自身的零位移配对。

$$
\Delta V_j=\frac{4\pi}{3}(r_{j+1}^3-r_j^3)
$$ (eq-shell)

$$
g_{AB,j}=\frac1T\sum_t\frac{H_{tj} V_t}{N_A N_B\Delta V_j}
$$ (eq-rdf)

这里 $T$ 为所取帧数，$V_t$ 是当帧体积。均匀且互不重叠的两组在充分采样下趋近于 1。两组相同时分母仍用 $N_A N_B$，小体系有有限粒子数效应。

**运行与参数**：操作：`md.rdf`；输入：[rdf.json](../../examples/md_analysis/rdf.json)；本例的关键设置为 `r_max = 3.5`。；完整四入口模板：`canvas --template md.rdf`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run rdf.json --result-file receipt.json
```

**输出**：先打开 `rdf_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

横坐标是半径（Å），峰位给出常见近邻距离。截断半径取 3.50 Å，处于本晶胞的最短半周期以内。

Ag–I 的最高峰在 2.78 Å。 归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/rdf.json`)

<!-- md-figure:rdf -->

<!-- tutorial-calls:end -->

## `coordination_number` · 把距离分布转换为累计配位数

<!-- tutorial-calls:start 1:examples/md_analysis/coordination_number.json -->

从中心逐壳累加邻居数，再按中心数与采样帧数平均。

$$
N_{AB}(r_{j+1})=\frac1{T N_A}\sum_t\sum_{k=0}^j H_{tk}
$$ (eq-coord)

壳层边界处的累计数即平均配位数。第一峰高描述局部富集程度，第一谷附近的平台才适合读配位数。

**运行与参数**：操作：`md.coordination_number`；输入：[coordination_number.json](../../examples/md_analysis/coordination_number.json)；本例的关键设置为 `r_max = 3.5`。；完整四入口模板：`canvas --template md.coordination_number`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run coordination_number.json --result-file receipt.json
```

**输出**：先打开 `coordination_number_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

在第一峰之后的谷值处读累计邻居数。随半径的累计曲线应非递减。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/coordination_number.json`)

<!-- md-figure:coordination_number -->

<!-- tutorial-calls:end -->

## `angle_distribution` · 辨认 I–Ag–I 的局域几何

<!-- tutorial-calls:start 2:examples/md_analysis/angle_distribution.json -->

从同一中心 $i$ 指向两个邻居的键向量决定夹角。

$$
\theta_{jik}=\arccos\frac{\mathbf r_{ij}\cdot\mathbf r_{ik}}{|\mathbf r_{ij}|\,|\mathbf r_{ik}|}
$$ (eq-angle)

按度分箱时，将计数除以总角数和箱宽。

$$
p_j=\frac{H_j}{N_{\mathrm{angles}}\Delta\theta}
$$ (eq-angle-hist)

峰面积代表该角度区间的样本比例。

**运行与参数**：操作：`md.angle_distribution`；输入：[angle_distribution.json](../../examples/md_analysis/angle_distribution.json)；完整四入口模板：`canvas --template md.angle_distribution`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run angle_distribution.json --result-file receipt.json
```

**输出**：先打开 `angle_distribution_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

确认中心是 Ag，两端均为 I。先由 RDF 选择邻域半径，再比较角度峰。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/angle_distribution.json`)

<!-- md-figure:angle_distribution -->

<!-- tutorial-calls:end -->

## `time_resolved_rdf` · 查看近邻壳层随时间是否漂移

<!-- tutorial-calls:start 3:examples/md_analysis/time_resolved_rdf.json -->

每个时间块单独计算径向分布。最小镜像计数排除重复原子身份，因此重叠组要扣除自配对。

$$
N_{\mathrm{pair}}=N_A N_B-|A\cap B|
$$ (eq-pair-count)

$$
g_{b,j}=\frac1{T_b}\sum_{t\in b}\frac{H_{tj} V_t}{N_{\mathrm{pair}}\Delta V_j}
$$ (eq-block-rdf)

与式 {eq}`eq-rdf` 比较时，先确认两组是否重叠以及截断是否覆盖完整球壳。

**运行与参数**：操作：`md.time_resolved_rdf`；输入：[time_resolved_rdf.json](../../examples/md_analysis/time_resolved_rdf.json)；本例的关键设置为 `r_max = 3.5`。；完整四入口模板：`canvas --template md.time_resolved_rdf`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run time_resolved_rdf.json --result-file receipt.json
```

**输出**：先打开 `time_resolved_rdf_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

每 40 个保存帧做一次统计。看峰位在时间块之间是否持续移动。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/time_resolved_rdf.json`)

<!-- md-figure:time_resolved_rdf -->

<!-- tutorial-calls:end -->

## `rdf_2d` · 比较 xy 投影的面内近邻分布

<!-- tutorial-calls:start 4:examples/md_analysis/rdf_2d.json -->

将原子间向量投影到所选平面，按平面周期边界取最短位移。以当帧面积 $A_t$ 和圆环面积归一化。

$$
g^{(2)}_j=\left\langle\frac{H_{tj}A_t}{N_{\mathrm{pair}}\pi(r_{j+1}^2-r_j^2)}\right\rangle_t
$$ (eq-planar-rdf)

这里不使用垂直方向的盒高，增加真空层不改变面密度。

**运行与参数**：操作：`md.rdf_2d`；输入：[rdf_2d.json](../../examples/md_analysis/rdf_2d.json)；本例的关键设置为 `r_max = 3.5`。；完整四入口模板：`canvas --template md.rdf_2d`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run rdf_2d.json --result-file receipt.json
```

**输出**：先打开 `rdf_2d_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

本例对三维 AgI 作 xy 投影。以面密度和环面积归一化，面内投影距离与三维近邻长度含义不同。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/rdf_2d.json`)

<!-- md-figure:rdf_2d -->

<!-- tutorial-calls:end -->

## `dynamic_coordination` · 跟踪每帧 Ag 的 I 近邻数

<!-- tutorial-calls:start 5:examples/md_analysis/dynamic_coordination.json -->

对每个中心逐帧保留截断内邻居个数。

$$
z_i(t)=\sum_{j\in B,\,j\ne i}\mathbf1[r_{ij}(t)<r_c]
$$ (eq-dynamic-cn)

平均配位相同的两段轨迹，仍可能有不同的配位涨落和交换频率。

**运行与参数**：操作：`md.dynamic_coordination`；输入：[dynamic_coordination.json](../../examples/md_analysis/dynamic_coordination.json)；完整四入口模板：`canvas --template md.dynamic_coordination`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run dynamic_coordination.json --result-file receipt.json
```

**输出**：先打开 `dynamic_coordination_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

JSON 以帧和中心原子为轴。图为跨 Ag 原子平均，离散跳变也受截断半径影响。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/dynamic_coordination.json`)

<!-- md-figure:dynamic_coordination -->

<!-- tutorial-calls:end -->

## `sro` · 用 Warren–Cowley 参数量化 Ag–I 近邻偏好

<!-- tutorial-calls:start 6:examples/md_analysis/sro.json -->

按所有中心的接触总数加权，统计其中属于邻居组的比例。

$$
P(B\mid A)=\frac{N_{AB}^{\mathrm{contact}}}{N_{A}^{\mathrm{contact}}}
$$ (eq-wc)

将此比例代入式 {eq}`eq-sro`。参数为负表示该壳内异类接触比随机参考更常见。没有接触时该比例无定义。

**运行与参数**：操作：`md.sro`；输入：[sro.json](../../examples/md_analysis/sro.json)；完整四入口模板：`canvas --template md.sro`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run sro.json --result-file receipt.json
```

**输出**：先打开 `sro_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

同时查看邻居计数和参数。负值表示相对总体比例更偏好异种邻居。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/sro.json`)

<!-- md-figure:sro -->

<!-- tutorial-calls:end -->

## `bond_histogram` · 分箱计数 I–Ag–I 键角

<!-- tutorial-calls:start 7:examples/md_analysis/bond_histogram.json -->

在指定截断内按键长分箱，计算各箱在已计数键中的百分比。

$$
p_j=100\%\frac{H_j}{\sum_k H_k}
$$ (eq-bond-hist)

这里比较的是键长分布，不含 RDF 的球壳体积修正。

**运行与参数**：操作：`md.bond_histogram`；输入：[bond_histogram.json](../../examples/md_analysis/bond_histogram.json)；完整四入口模板：`canvas --template md.bond_histogram`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run bond_histogram.json --result-file receipt.json
```

**输出**：先打开 `bond_histogram_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

给出 group_c 后统计角度，bin_width 以度计。删除 group_c 并把 bin_width 改为 0.05，即统计键长。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/bond_histogram.json`)

<!-- md-figure:bond_histogram -->

<!-- tutorial-calls:end -->

## `steinhardt` · 比较最后一帧各原子的局域键取向

<!-- tutorial-calls:start 8:examples/md_analysis/steinhardt.json -->

对每个原子周围的单位键方向求球谐平均，再对磁量子数求模平方和。

$$
q_{\ell m}(i)=\frac{1}{N_i}\sum_{j\in\mathcal N_i}Y_{\ell m}(\hat{\mathbf r}_{ij})
$$ (eq-qlm)

$$
q_\ell(i)=\sqrt{\frac{4\pi}{2\ell+1}\sum_m|q_{\ell m}(i)|^2}
$$ (eq-ql)

整体旋转不改变 $q_\ell$。比较不同结构时应保持近邻判据一致。

**运行与参数**：操作：`md.steinhardt`；输入：[steinhardt.json](../../examples/md_analysis/steinhardt.json)；完整四入口模板：`canvas --template md.steinhardt`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run steinhardt.json --result-file receipt.json
```

**输出**：先打开 `steinhardt_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

在 JSON 一起读 coordination、local_q 和 local_w。先确认各原子邻居数，再比较相同截断下的序参量。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/steinhardt.json`)

<!-- tutorial-calls:end -->

## `steinhardt_series` · 查看局域键取向随时间的变化

<!-- tutorial-calls:start 9:examples/md_analysis/steinhardt_series.json -->

按式 {eq}`eq-qlm` 逐帧更新近邻和键方向。三阶不变量按角动量耦合选取三个分量。

$$
W_\ell=\sum_{m_1+m_2+m_3=0}\begin{pmatrix}\ell&\ell&\ell\\m_1&m_2&m_3\end{pmatrix}\prod_{a=1}^3q_{\ell m_a}
$$ (eq-wl)

归一化形式再除以 $(\sum_m|q_{\ell m}|^2)^{3/2}$。结合 $q_4$ 与 $q_6$ 比较相同原子随时间的变化。

**运行与参数**：操作：`md.steinhardt_series`；输入：[steinhardt_series.json](../../examples/md_analysis/steinhardt_series.json)；完整四入口模板：`canvas --template md.steinhardt_series`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run steinhardt_series.json --result-file receipt.json
```

**输出**：先打开 `steinhardt_series_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

对每个原子分别读 $q_4$、$q_6$、$w_4$、$w_6$。按时间顺序查找持续变化及个别帧的波动。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/steinhardt_series.json`)

<!-- md-figure:steinhardt_series -->

<!-- tutorial-calls:end -->

## `crystallinity` · 按键取向相关统计固态样原子比例

<!-- tutorial-calls:start 10:examples/md_analysis/crystallinity.json -->

用归一化的六阶键向量比较相邻原子的局域取向。

$$
c_{ij}=\operatorname{Re}\sum_{m=-6}^6\hat q_{6m}(i)\hat q^*_{6m}(j)
$$ (eq-solid-link)

当相干键数达到设定下限 $n_c$ 时，将该原子归为类固态。

$$
f_s=\frac1N\sum_i\mathbf1\left[\sum_{j\in\mathcal N_i}\mathbf1(c_{ij}>c_*)\ge n_c\right]
$$ (eq-solid-fraction)

阈值依赖结构类型，不能把局域判据直接等同于热力学相分数。

**运行与参数**：操作：`md.crystallinity`；输入：[crystallinity.json](../../examples/md_analysis/crystallinity.json)；完整四入口模板：`canvas --template md.crystallinity`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run crystallinity.json --result-file receipt.json
```

**输出**：先打开 `crystallinity_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

先固定截断、相关阈值及最小固态样键数。当前曲线只描述这一判据下的比例，跨体系比较需要校准阈值。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/crystallinity.json`)

<!-- md-figure:crystallinity -->

<!-- tutorial-calls:end -->

## `layer_profile` · 沿晶胞 c 方向比较质量、数密度与成分

<!-- tutorial-calls:start 11:examples/md_analysis/layer_profile.json -->

沿指定方向将晶胞分层。令 $\Delta V_j$ 为单层体积，$n_{sjt}$ 为每帧该层元素 $s$ 的原子数。

$$
\rho_{s,j}=\frac{\sum_t n_{sjt}}{T\Delta V_j}
$$ (eq-layer)

对各层密度乘层体积再求和，应恢复平均原子数。质量密度还要乘相应原子质量并换算单位。

**运行与参数**：操作：`md.layer_profile`；输入：[layer_profile.json](../../examples/md_analysis/layer_profile.json)；完整四入口模板：`canvas --template md.layer_profile`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run layer_profile.json --result-file receipt.json
```

**输出**：先打开 `layer_profile_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

图中每种元素分开显示。axis 对应晶胞方向，分箱方向以相应晶面的法向定义。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/layer_profile.json`)

<!-- md-figure:layer_profile -->

<!-- tutorial-calls:end -->

## `sdf` · 把 Ag 的高占据区域写成三维格点数据

<!-- tutorial-calls:start 12:examples/md_analysis/sdf.json -->

将主胞内的位置映射到分数坐标体素，累计占据次数。

$$
p_v=\frac{n_v}{\sum_u n_u}
$$ (eq-voxel)

所有体素概率之和为 1。改变网格间距会改变单个体素的概率，比较空间密度需再除以体素体积。

**运行与参数**：操作：`md.sdf`；输入：[sdf.json](../../examples/md_analysis/sdf.json)；完整四入口模板：`canvas --template md.sdf`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run sdf.json --result-file receipt.json
```

**输出**：先打开 `sdf_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

检查 probability 的总和并在体数据查看器中打开 ag-probability.vasp。PDF 将概率沿 c 方向求和。

离散网格上的占据概率之和为 1。 归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/sdf.json`)

<!-- md-figure:sdf -->

<!-- tutorial-calls:end -->

## `pair_distances` · 追踪两个指定 Ag–I 原子对

<!-- tutorial-calls:start 13:examples/md_analysis/pair_distances.json -->

在周期方向枚举允许的晶格平移，取物理长度最小的位移。令 $A$ 的各行为基矢。

$$
r_{ij}=\min_{\mathbf n}\|(\mathbf f_j-\mathbf f_i+\mathbf n)A\|
$$ (eq-mic)

非周期方向的平移分量为零。斜晶胞中，逐分量取整未必找到最短的笛卡尔距离。

**运行与参数**：操作：`md.pair_distances`；输入：[pair_distances.json](../../examples/md_analysis/pair_distances.json)；完整四入口模板：`canvas --template md.pair_distances`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run pair_distances.json --result-file receipt.json
```

**输出**：先打开 `pair_distances_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

输入原子对索引从 0 起算，输出标注的原子 ID 从 1 起算。距离采用最小镜像，接触时标志为 1。

共输出 201 帧、2 组最小镜像距离。 归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/pair_distances.json`)

<!-- md-figure:pair_distances -->

<!-- tutorial-calls:end -->

## `non_affine` · 找出局域邻域变化无法由最佳仿射变换解释的原子

<!-- tutorial-calls:start 14:examples/md_analysis/non_affine.json -->

固定参考帧近邻，用局域线性变换 $F$ 拟合两帧间的键向量变化。

$$
D^2_{\min}(i)=\min_F\sum_{j\in\mathcal N_i}\|\mathbf r'_{ij}-F\mathbf r_{ij}\|^2
$$ (eq-d2)

程序报告残差平方和，单位 Å²。近邻方向秩不足时变换无法唯一确定，必须同时查看有效标记。

**运行与参数**：操作：`md.non_affine`；输入：[non_affine.json](../../examples/md_analysis/non_affine.json)；完整四入口模板：`canvas --template md.non_affine`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run non_affine.json --result-file receipt.json
```

**输出**：先打开 `non_affine_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

比较 0 与 100 帧的 D²min（Å²）。较大值指出值得回看结构的局部位置。

归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/non_affine.json`)

<!-- md-figure:non_affine -->

<!-- tutorial-calls:end -->

## `pcdat` · 从已完成的 VASP 计算读取 RDF

实算输入　`examples/md_pcdat_Si/task.json`。输入准备、运行和结果对照见{ref}`完整教程 <pcdat-tutorial>`。

## 常见问题排查

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 直接改法 |
| --- | --- | --- |
| RDF 在大半径处突然掉到零或出现假周期峰 | `r_max` 超过了晶胞最短半周期长度 | 将 `r_max` 缩至最小盒边长的一半以内 |
| 配位数对 `r_max` 极其敏感没有平台 | 液体或超离子导体第一/第二壳层重叠明显 | 同时绘制 `rdf` 与 `coordination_number`，取第一极小值并注明截断 |
| `steinhardt` 与 `crystallinity` 把热振动晶粒判成无序 | 瞬时热涨落拉宽了键角和邻域集合 | 先检查时间平均的 `steinhardt_series` 或调整近邻截断 |
| `layer_profile` 出现周期性锯齿空谷 | 分箱宽度远小于原子热振动幅度或晶面间距 | 适度加宽 bin，确认沿周期轴采样分布平滑 |

## 练习题

1. **由 RDF 第一谷底选定配位截断**\
   运行 `rdf.json` 读取 Ag–I 主峰（约 `2.78 Å`）与峰后第一极小值位置，再检查 `coordination_number.json` 在该半径处给出的平均配位数。

   *验收思路*：截断半径必须落在第一峰与第二峰之间的极小值附近且小于半盒长；在 $\alpha$-AgI 四面体位点框架下，Ag 周围 I 的平均第一近邻配位数约在 4 附近。

2. **分辨 `rdf` 与 `rdf_2d` 的适用场景**\
   对比本章 `rdf` 与 `rdf_2d` 两节的归一化体积元，说明为何研究表面吸附层或二维材料时应优先看 `rdf_2d`。

   *验收思路*：`rdf` 按三维球壳 $4\pi r^2 \Delta r$ 归一化，含真空层时会严重稀释面内密度；`rdf_2d` 投影到 $xy$ 平面按圆环面积归一化，不受真空厚度干扰。

3. **时间分辨 RDF 嗅探结构弛豫**\
   说明如何借助 `time_resolved_rdf` 判断一条刚升温的 MD 轨迹是否已真正进入结构稳态。

   *验收思路*：若前后时段第一峰位或峰高仍在系统性移动，说明体系尚未热平衡，需继续切除前期平衡段再统计。

4. **用 Warren–Cowley SRO 解读化学偏好**\
   在本章 `sro` 输出中，如果某异种原子对的参数 $\alpha_{AB} < 0$、$> 0$ 或 $\approx 0$，分别对应哪三种局域化学环境？

   *验收思路*：$\alpha_{AB} < 0$ 表示偏向异类成键（化学有序），$> 0$ 表示偏向同类团聚（相分离），$\approx 0$ 对应随机混合。

5. **识别 `non_affine` 局部重排热点**\
   为什么在晶体发生滑移或晶界迁移时，全局 RDF 变化不大，但 `non_affine` ($D^2_{\min}$) 能立刻亮出活性原子？

   *验收思路*：RDF 对所有原子求平均，会淹没少数局部畸变位点；$D^2_{\min}$ 逐原子衡量局部邻域偏离仿射变形的程度，直接定位滑移核心。

## 参考文献

1. M. P. Allen and D. J. Tildesley, *Computer Simulation of Liquids*, 2nd ed. (Oxford University Press, 2017).
2. J.-P. Hansen and I. R. McDonald, *Theory of Simple Liquids*, 4th ed. (Academic Press, 2013).
3. P. J. Steinhardt, D. R. Nelson, and M. Ronchetti, "Bond-orientational order in liquids and glasses," *Phys. Rev. B* **28**, 784–805 (1983).
