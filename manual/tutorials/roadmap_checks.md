# 用最小算例核对材料计算结果

先用有解析解或可手算的输入检查公式、单位和文件，再换成材料数据。本章的数字来自示例输入。教学用势参数、构造的占位序列和人为指定的跃迁率不代表实验材料。

## 如何判断扫描真的收敛了

把 `examples/convergence_Ar/` 复制到空目录，在副本中执行
`canvas --run task.in`。也可使用同目录的 `task.json` 或 `python run.py`。
这个例子固定了 2 × 2 × 2 超胞，采用移位截断的 LJ 势。它只检查位移步长，
不能据此判断真实 Ar 的物性或超胞已经收敛。

```ini
[convergence]
scan_task = phonon
scan_parameter = finite_disp
scan_values = ["accurate"]
observable = bands.max
observable_unit = THz
stable_steps = 2
stop_when_stable = true
```

这只是扫描段的节选。请保留示例中的 `fixed_parameters`，尤其是
`derivative_method = finite_difference`。打开 `ar_convergence.json`，按顺序读
`planned_axes`、`trials` 和 `convergence_checks`。这三个字段中的计划值、
实际使用的参数和判据结果可以逐一核对。

| 步长（Å） | 最高频率（THz） | 与同一超胞自动微分结果的绝对差（THz） |
| ---: | ---: | ---: |
| 0.0200 | 27.948431 | 0.108519 |
| 0.0100 | 27.867061 | 0.027148 |
| 0.0050 | 27.846701 | 0.006788 |
| 0.0025 | 27.841610 | 0.001697 |

自动微分的最高频率为 27.839913 THz。步长减半时误差约缩小到四分之一，
与中心差分的二阶截断误差相符。连续两个区间至少需要三个采样点。
后面三个点通过了标量和全谱判据，窗口起点为 0.01 Å，程序不再计算第五点。
`fast`、`standard`、`accurate` 分别给出三、四、五个候选点。
给出数值列表即可自行指定步长。切换预设不改变容差。

将求导方式改成 `auto` 时，该 LJ 后端实际使用自动微分。
此时步长不参与计算。查看 `status = inactive_parameter` 和
`recommended = null`，不要沿用目录中早先导出的推荐文件。
另一次把超胞重复数从 2 增至 4 的测试中，虽然最高频率变化低于 1%，
但全谱最大差异为 0.23429 THz，超过 0.05 THz 的限值。该扫描没有给出推荐超胞。

对 MD 的 `total_steps` 使用预设时，需要设置 `scan_replicas` 至少为 3。
同一设置下有 $n$ 个独立副本时，均值的 95% 区间半宽为
$t_{0.975,n-1}s/\sqrt{n}$，其中 $s$ 是副本均值的样本标准差。
在四原子 LJ 教学体系上，1000、2000 和 4000 步的平均温度分别为
17.55、18.30 和 19.55 K，半宽为 7.24、0.91 和 2.77 K。
均值接近目标温度 20 K 仍不足以证明收敛。该扫描返回 `unresolved`。

## 怎样识别共同偏差和局域外推

在 `examples/validation_Ar2/` 副本中执行 `canvas --run task.json`，读取
`out/validation_summary.json`。先看 `reliability_screen` 中的模型、结构指纹、
目标属性和参考误差。再看 `domain.query` 中逐原子的环境距离。
`reference_file` 提供能量与力标签，`domain_reference` 提供局域几何，
`domain_holdout` 专用于核对告警，三者用途不同。

相同中心元素的最近参考直方图距离为 $d$ 时，程序计算
$d/\sqrt{1+d^2}$。任一原子分数达到阈值即告警。未知中心元素记为 1。
示例查询分数为 0.041957，低于 0.2。留出文件中有意设置了两条反例，
四个构型分别为正确放行、正确告警、误报和漏报。更换实际材料后，
应按轨迹或来源独立划分样本，在查看留出结果之前固定阈值。
如果未获得训练集，只能表述为相对指定参考库的覆盖程度。

在另一个反例中，两个 LJ 势的能量参数都比参照值大约 10%。
两模型的原子力分歧仅为 1.15 × 10⁻⁶ eV/Å，平均力的误差却达到
0.04585 eV/Å。此时 `committee_calibration` 中的 `fn` 会增加。
使用真实模型时，即使导数检查全部通过，也要单独检查带标签的数据。
`consistency_only` 只说明已执行的一致性检查通过。

## 从一个可核对的峰开始

复制仓库中的 `examples/diffraction_Si/` 到空目录。保留 `POSCAR`、`factors.json` 和任务文件之间的相对路径。进入副本目录，运行下面两条命令。

```bash
canvas --run task.json --validate-only --result-format json
canvas --run task.json --result-file receipt.json
```

第一条命令核对输入。查看 `data.settings` 中的任务参数、未生效选项及最小请求。第二条实际计算并保存回执。也可以用独立的副本执行 `canvas --run task.in` 或 `python run.py`。核对方式是比较计算值，时间戳和保存路径不参与数值比较。

读 `si_diffraction.dat`。晶面间距与衍射角满足

$$
2d_{hkl}\sin\theta=\lambda,\qquad
F_{hkl}=\sum_j f_j \exp[2\pi i(hx_j+ky_j+lz_j)].
$$

这里 $x_j,y_j,z_j$ 是分数坐标。横轴给出 $2\theta$。首峰间距约 3.13501 Å，角度约 28.44745°，来自八个带符号的等价 (111) 指数。检查 (200) 的结构因子消光。90° 以内可见 6 组峰。教学输入采用常数散射因子，峰位和消光可以核对，定量强度比较需采用适当的散射因子及实验修正。只给几何数据时保留未知强度。

## 多帧计算、恢复和结果查询

进入 `examples/single_point_frames_Ar/` 副本。直接从命令行传入参数的写法为

```bash
canvas --task single_point --system.input-structure frames.extxyz \
    --system.output-prefix ar --potential.potential-type lj \
    --potential.lj-epsilon 0.01032 --potential.lj-sigma 3.405 \
    --potential.lj-cutoff 5.5 --single-point.all-frames true \
    --result-file receipt.json
```

`ar_frames.json` 中两帧的原子 ID 分别为 `[21,9]` 和 `[19,18,2]`。首帧使用斜胞，第二帧没有周期边界。能量分别约为 −0.00753710285 eV 和 −0.01507420570 eV。对照每帧的 `pbc`、晶格和受力顺序。非周期体系缺失的应力不应填零。先读 `failed_indices`，再把有效行和原始数据按帧号关联。

中断后保留原始 ExtXYZ、模型、计算参数和输出前缀，使用 `canvas --run task.json --resume`。已写出的帧具有计算身份、几何身份和逐行摘要。输入改变或记录损坏时应先另建输出目录，检查变化来源。不要改写历史摘要。

在 `examples/database_Ar/` 中用 `canvas --run task.json` 检索已保存的帧数。查看唯一命中行的 `pointer`，沿此路径回到 `frame-summary.json` 可以读出 2。归档能读、权重仍可用、结果得到独立验证是三个不同的条件。摘要中缺少模型证据时应保持未知。可以用 Python 为其他回执生成索引。

```python
import json
from pathlib import Path

from canvas.database import build_receipt_index, query_receipts

doc = build_receipt_index(".", [
    {"path": "frame-summary.json", "formula": "Ar"},
])
Path("new-index.json").write_text(json.dumps(doc, indent=2))
print(query_receipts("new-index.json", property_name="frame_count"))
```

## 从结构编辑追溯到能量

先核对所用的几何接口。旧的 `builder.create_supercell` 和 `builder.redefine_cell` 会重置固定原子和选择状态。需要保留这两项时，使用 `builder.apply_transformation` 和整数变换矩阵。工作流还应核对编辑前后每个原子的 ID、周期边界和固定方向。

在 `examples/workflow_profile_Ar/` 的干净副本中执行两条命令。

```bash
canvas --run task.json --result-file receipt.json
canvas --run task.json --resume --result-file reuse.json
```

先查结构，再看数值。非对角扩胞把 2 个原子变成 4 个，删除一个后剩下 3 个。固定第一个原子的 $z$ 分量，沿 $x$ 方向拉伸晶胞 2%，保持笛卡尔位置不变，再将所有原子平移 $(0.3,-0.1,0.5)$ Å。逐步检查原子标识和约束掩码，确认冻结方向随原子保留。

这个斜胞中，截断球内只有一对原子。取 $\epsilon=0.01032$ eV、$\sigma=3.405$ Å 和 $r_c=5.5$ Å。枚举相邻晶胞找到最短距离 $r$，令 $u(r)=(\sigma/r)^6$。以截断点为能量零点，预期能量为

$$
E=4\epsilon\left[u(r)^2-u(r)-u(r_c)^2+u(r_c)\right].
$$

计算得 $-0.007646155549655828$ eV，与独立枚举的差约为 $2.60\times10^{-18}$ eV。查看 `reuse.json` 中 `data.nodes` 的七个 `reused` 字段，输入不变时应全部为真。报告中未计算的热力学量会列出跳过原因。

## 用轨迹区分整体运动与扩散

`examples/md_analysis/controls/` 下每个子目录都能单独复制。进入具体子目录，运行 `canvas --run task.json --result-file receipt.json`，打开 `out.json` 查看 `result`。也可选择 `python run.py`、`canvas --run task.in`，或使用各例 README 中的命令行参数。例子只读输入轨迹，不调用力场。

| 子目录 | 应先检查的数值 | 解释 |
| --- | --- | --- |
| `trajectory_quality`、`trajectory_export` | 原 AgI 片段包含 500、510、520、530 fs 四帧，选出 510 和 530 fs | 保留 16 个原子的 ID。导出时检查丢失字段 |
| `pcdat` | 0、0.5、1 Å 三个位置的 RDF 为 1、3、5 | 统计表不能恢复逐帧原子坐标 |
| `msd`、`atomic_msd` | 用初始晶胞重构后总体和逐原子 MSD 都为零 | 晶胞膨胀时原子分数坐标不变 |
| `diffusion_diagnostics`、`diffusion_tensor` | 扩散系数留空，给定窗口的张量分量绝对值小于 $10^{-23}$ cm²/s | 前者判断能否拟合，后者仅演示指定窗口的斜率 |
| `layer_profile` | 随第一颗原子平移的分区中首层密度为 0.008 Å⁻³，其余为零 | 跨越周期边界时追踪连续坐标 |
| `local_temperature` | 两个分区的有效自由度分别为 3 和 0 | 扣除共同平移后，第一区约为 0 K，第二区温度未定义 |
| `ion_hopping` | 3 次同步交换，4 次可判断的跳跃中有 2 次短时返回 | 右端被截断的事件不能算作没有返回 |
| `onsager` | 两种离子的迁移数各为 0.5 | 检查分项张量之和是否还原总电荷输运 |
| `slab_rdf` | 配对计数 8，理想计数约 0.402124 | 参考密度使用可达厚度，避免将真空计入体积 |
| `current_spectrum` | 纵向 10 THz，横向 20 THz | 两个正弦信号用来检查分解方向和频率单位 |
| `whole_molecules`、`hydrogen_bonds` | 跨胞氢原子的 $x$ 坐标为 10.6 Å，末端连续和间歇相关分别为 0、1 | 分子经历一次断开和恢复 |
| `reactive_analysis` | 断开与复合各一次，首次断开确认时间 8 fs | 连续两帧满足阈值才确认，距离阈值不能确定键级 |
| `four_point_structure` | 三个延迟的有效时间原点数为 11、7、1 | 只有一个原点时，无法从样本方差推断相关长度 |
| `cascade_damage` | 1.5 fs 内空位数依次为 0、1、1、0 | 人工占位变化只检验计数，未模拟真实辐照 |
| `shear_viscosity` | 128 个压力张量，采样间隔 3 fs | 使用真实 LJ Ar 应力和原体积。文件中的单个占位原子只承载张量，不能拿来算结构量 |

初始晶胞参考系下，行向量晶格矩阵记为 $A(t)$，连续分数坐标记为 $s_i(t)$。用 $s_i(t)A(0)$ 计算位移，可以去除均匀变胞产生的仿射部分。若均方位移只形成平台，应查看扩散诊断的 `not_identified` 状态。此时扩散系数应留空。

## 模式耦合、声速与发光

### 两个冻结振动模式

在 `examples/mode_coupling_Ar/` 中运行 `canvas --run task.json`。文件 `modes.json` 给出与原子顺序一致的正交模式，去除了整体平移。对原子 $i$ 的位移为

$$
\Delta\mathbf r_i=\sum_{s=1,2} Q_s\mathbf e_{si}/\sqrt{m_i}.
$$

$Q_s$ 使用 $\sqrt{\mathrm{u}}$ Å。5 × 5 网格上每个应变条件都以该应变下的 $(0,0)$ 为能量零点。沿不同 $Q_2$ 截面读取 $Q_1$ 的能量曲线，保留负值。只有当两种变号对称性有依据时，才采用示例的偶次多项式。两个等价横向模式的二次系数都约为 $3.524\times10^{-5}$ eV/(u Å²)。两个系数相等只能验证对称性，拟合范围还要查看留出的能量和广义力。

### 体声波与表面波

`examples/acoustics_isotropic/` 给出弹性、质量密度和传播方向。在样例目录内执行 `canvas --run task.in`。体声速平方为声学矩阵 $C_{ijkl} n_j n_l/\rho$ 的本征值，需使用 Pa 和 kg/m³。样例两条横波均为 3162.28 m/s，纵波为 5477.23 m/s，短路表面波约为 2907.40 m/s。阻抗为 $\rho v$。不同切向的模序不能自动解释成同一物理分支。表面根没有满足向内衰减条件时，保留未解状态。

### 位移谐振子的发光谱

在 `examples/vibronic_oscillator/` 中执行 `python run.py`。输入给出两条等曲率势能面、质量和共同频率。单模零温近似下，$n$ 个声子的谱线权重为

$$
w_n=\exp(-S)S^n/n!,\qquad E_n=E_{\rm ZPL}-nh\nu .
$$

零声子线为 2 eV，$S=0.1978713$，零声子线权重为 0.8204754，相邻峰相差约 0.08271 eV。用 $w_1/w_0$ 检查 $S$。另查 `omitted_tail` 及非正光子能量的权重。不要把剩余峰重新归一化。势能面与跃迁能来自输入，不能用基态原子间势凭空预测激发能。

## 占位、跃迁与缺陷

以下目录均位于 `examples/`，分别在各自副本里运行 `canvas --run task.json`。

| 示例 | 核对量 | 如何解释 |
|---|---|---|
| `cluster_expansion` | 拟合系数 0.1、0.2、0.3 eV/atom | 四位点环依次拟合常数、平均自旋和相邻对关联。轨道由输入指定。按组留出，检查外推标记 |
| `markov` | 0.5 ps 的转移计数两行为 (6,4)、(4,6) | 按行归一化后两态平衡概率各为 0.5。平均首达时间为 1.25 ps。独立留出最大偏差为 0.2，样本不足以确认慢过程已收敛 |
| `microkinetics` | 4 s 时吸附位覆盖度约 0.750000 | 用 $d\theta/dt=3(1-\theta)-\theta$ 和初值 0 得到 $0.75(1-\exp(-4t))$，同时检查正反通量及位点守恒 |
| `hydrogen` | 600 K 下陷阱平均占位率 0.0727308 | 5 个陷阱平均容纳 0.363654 个 H，其余进入 1000 个普通位点。平均粒子数可以是分数，总数仍为 2 |
| `dislocation` | 样本势垒 0.04 eV/Å | 比较两种尺寸的单位线长能量。检查端点闭合和离散路径，不把抽样最大斜率当作已收敛的临界应力 |

## 材料算例的证据范围

- **压电响应**。AlN、ZnO 采用同一 MACE-Field 模型和 `pt_head`。应变幅度 0.0025、0.005，参考电场 0.00025、0.0005 V/Å。AlN 的正逆压电最大差分别约为 0.01678、0.01095 pm/V。较小场下，某些对称禁戒分量的误差反而增大。检查这些分量再决定能否解释微弱响应。
- **拉曼响应**。对中心差分 $D(h)$ 保留两档原始导数，显式外推 $[4D(h)-D(2h)]/3$ 可以消去光滑响应的二阶截断项。AlN 的原始平移残差未通过，外推后的残差约为 $8.76\times10^{-10}$ Å²。两种结果须分别报告。保持原先的 $10^{-6}$ Å² 阈值，使用同一份 IFC 和模型，将位移改为 0.0000625 和 0.000125 Å 后，未外推的平移残差分别约为 $6.11\times10^{-8}$ 和 $2.44\times10^{-7}$ Å²。独立求解广义本征值问题并对 9 个光学模按简并组求和，红外与拉曼相对强度的最大绝对差分别为 $1.78\times10^{-15}$、$8.02\times10^{-18}$。这只验证给定模型和力常数下的数值实现。其他模型需要分别检查微小位移下的数值噪声。
- **液态 Ar 黏度**。对两份独立 NVE 轨迹核对原始剪切应力、自相关与积分。实测温度约为 126.27 K 和 112.00 K，剪切分量最大与最小估计值的比均超过 2。积分程序的交叉检查不保证各向同性平台已经形成。
- **Al 空位**。同一批 32、108、256 原子参考结构按原子数修正完美晶体的能量。归档结构再求值与 LAMMPS 形成能的最大差约为 $5.6\times10^{-8}$ eV。这组数据不能验证未计算的不同超胞形状下的迁移势垒。

## 图件与复现

用 `plot.in` 或 `plot.json` 指定画幅、线型和输出格式。默认按物性分图。需要组合图时显式设置 `separate_figures = false`。带回执运行后，从图件记录中找到对应的 `.plot.json` 和数组文件，保留相对路径。将下面命令中的文件名替换为实际归档名。

```bash
canvas --plot-only --plot-data figure.pdf.plot.json --plot-receipt receipt.json
```

若提示数据摘要不符，先恢复原始图件、数组及配对回执。重绘只检查已有数据的呈现。计算能否复现还要核对势函数、结构、边界、输入与软件版本。

## 从同一份分析请求复算数据

进入 `examples/analysis_controls/`。每个子目录包含同一算例的
`task.in` 和 `task.json`，由共用的 `run.py` 按目录名选择。
`expected.json` 给出检查字段、目标值、绝对容差和相对容差。
这些小输入用于核对公式、单位和边界条件。换用实验或模拟数据时，先确认物理定义一致。

### 两个散射中心的占位权重

```bash
python run.py debye_cluster
canvas --run debye_cluster/task.in --result-file cluster-ini.json
canvas --run debye_cluster/task.json --result-file cluster-json.json
```

两个中心相距 2 Å，散射长度分别为 2 和 1 fm，独立占位概率均为 0.5。
对角项使用占位指示量的二阶矩。指示量只取 0 或 1，因此其二阶矩等于占位概率。
不同中心的交叉项在独立占位假设下取两个概率的乘积。

$$
I(q)=\sum_i p_i b_i^2+
2\sum_{i<j}p_i p_j b_i b_j\,\frac{\sin(q r_{ij})}{q r_{ij}} .
$$

在 $q=0$ 处用极限 1，强度为 3.5 fm²。在 $q=\pi/2$ Å⁻¹ 处交叉项为零，
强度为 2.5 fm²。检查回执中的 `data.result.intensity_fm2`。若占位相关，
需要联合占位概率，不能照用本例的独立占位公式。

### 从载荷路径读取静态滑移阻力

```bash
python run.py loaded_paths
python run.py saddle_graph
```

`spacing_a` 是采样层间距。能量表每行对应一个滑移点，每列对应一个层间距。
法向压强 $P$ 以 GPa 计，压缩取正。沿给定路径弧长 $s$，先对层间距最小化，
再沿路径求导。能量面密度用 mJ/m²，长度用 Å。

$$
g(s;P)=\min_h\left[\gamma(s,h)+100Ph\right],\qquad
\tau(s)=-0.01\,\frac{\mathrm{d}g}{\mathrm{d}s}\;\mathrm{GPa}.
$$

解析输入在 0 和 1 GPa 下的正向阻力分别为 0.2 和 0.3 GPa。若最小值落在采样边缘，
先补齐法向采样。路径上的插值峰需要两侧直接计算点支持。示例的第三条边不满足这一条件，
`supported` 为假。该检验只涉及给定路径，不能推出整个势能面的全局最小势垒或动摩擦系数。

### 拉伸失稳、简并模与留出点

```bash
python run.py event_windows
python run.py mode_continuity
```

沿同一结构分支寻找应力峰、Γ 点曲率过零和有限波矢失稳的区间。若离散区间仍重叠，
报告不确定的先后关系。应力曲线提前终止时不能把末点当作峰值。
对固定波矢处的最低本征子空间，用正交基 $U,V$ 计算
$\lVert U^\dagger V\rVert_F^2/\max(\mathrm{rank}(U),\mathrm{rank}(V))$。
这个值在简并子空间内旋转基矢时不变。示例子空间维数为 1、2、1，
相邻重叠均为 0.5。比较的前提是原子顺序、质量加权和坐标基底一致。

在 [Al 拉伸](../../examples/tensile_stability_Al_vasp/README.md) 的固定横向晶胞档案中，
从应变间隔 0.04 的子集出发，回填留出的 0.26、0.30、0.34 三点。
有限波矢失稳落在 0.26–0.28，Γ 点最低曲率过零落在 0.32–0.34，
应力峰的包围区间为 0.32–0.36。后两个区间重叠。这里只考察档案中的离散波矢。
逆序读取同一档案仅验证遍历方向，不能据此判断材料卸载滞回。

## 堆垛与面外极化

在 [分析算例目录](../../examples/analysis_controls/README.md) 运行
`python run.py stacking_texture`。输入给出 6×6 个配准点的面外极化，
来自零外场、层间距 3.33 Å 的刚性双层 h-BN。MACE-Field 的权重哈希保存在
[输入](../../examples/analysis_controls/stacking_texture/task.json) 的 source 字段中。

把两个分数坐标按周期折回原胞，再取四个相邻点双线性插值。
$(1/3,2/3)$ 与 $(2/3,1/3)$ 分别给出 $+0.136010$ 和 $-0.136010$ pC/m。
把第一个点沿晶格方向移一个周期，数值保持不变。示例四点里有一对周期等价点，
所以不能用这四点的简单平均代表整个莫尔胞的面积平均。
这里检验给定极化表的局域配准近似。自发极化和可翻转性还需要独立证据。

## 固定氢含量与固定化学势下的分离功

运行 `python run.py separation_work`。在固定氢含量时用分离前后自由能之差
除以断裂截面积 $A$。固定化学势时对两个状态分别最小化
$\Omega=F-\mu_\mathrm{H} N_\mathrm{H}$，再计算
$W=(\Omega_\mathrm{cleaved}-\Omega_\mathrm{joined})/A$。
程序使用 $1\ \mathrm{eV}/\mathrm{Å}^2=16.02176634\ \mathrm{J}/\mathrm{m}^2$。
[示例](../../examples/analysis_controls/separation_work/task.json)
中无氢分离功为 3.204353268 J/m²，固定含量时为 2.5634826144 J/m²。

另一个 Fe–H 对照复用了八次 MACE 单点能量。在 500 K、四个等价位点的模型中，
固定一个氢原子时得到 3.79895443 J/m²。把化学势设在结合态与分离态插入能的
中点时，得到 3.38957764 J/m²。两个值采用不同的氢交换条件，不能直接用其差量
判断材料的氢脆敏感性。

## 扩展 NEP4 元素表后如何验算

运行 `python run.py extend_nep4` 可检查
[最小参数表](../../examples/analysis_controls/extend_nep4/task.json)
中从 Si 初始化 Ge 时，有向元素对的排列是否正确。复制参数只给出初值。
另一次 Si–C 参数扩展试验仅更新新增块，检查旧元素的能量、力和应力保持不变。
一步训练后，Ge–Ge 和 Ge–C 留出样本的能量绝对误差分别从 0.020 和
0.010 eV 降到 0.01590 和 0.00797 eV。这是合成标签上的更新方向检查。
实际使用还需覆盖目标元素的结构和能量范围。

## 四点能量与零声子线

[金刚石 NV⁻ 示例](https://abinit.github.io/abipy/flow_gallery/run_lumi_NV_center.html)
提供两种电子态和两个平衡几何组合成的四个能量。用 $g,e$ 表示基态和激发态，
$Q_g,Q_e$ 表示相应平衡构型。先核对电子数、占据、自旋和原子顺序，再求

$$
E_{\rm abs}=E_e(Q_g)-E_g(Q_g),\quad
E_{\rm em}=E_e(Q_e)-E_g(Q_e).
$$

竖直吸收与发射能量分别为 2.047324 和 1.779024 eV。二者相减得到
Stokes 位移 0.268299 eV。两个势能面极小值之差为 1.899109 eV，
加入有效模零点能差 0.003446 eV 后，零声子线为 1.902555 eV。
原始档案的 10 Ha 截断用于演示，四点数据只确定一维有效构型坐标。
数据身份和复现脚本 (本地归档 `benchmark/roadmap-20261229/r2/a/optical-sources.md`)
记录了四个文件的校验方法。用普通基态势无法补出激发态能量。

## 冲击波速度吻合时仍需检查能量

用初态和冲击后状态的内能 $E$、单原子体积 $V$ 与压缩为正的法向压力 $P$
检查 $H=E-E_0-(P+P_0)(V_0-V)/2$。求内能要扣除平均流速的动能，
压力与体积乘积须换算到相同的单原子能量单位。
在 Al 受驱动波前算例 (本地归档 `benchmark/roadmap-20261229/r2/b/shock06/README.md`)
中，4,320 和 5,184 个原子的两组样品都给出约 6914.6 m/s 的波前速度。
平均内能增量为 0.092439 eV/原子，压缩功为 0.089508 eV/原子。
差额约为 0.002931 eV/原子。时间分块仍有趋势，不能把这组数据作为
已达到稳态的 Hugoniot 终态，也不能从两组速度相同就推断材料发生了相变。

## 如何复现有限温响应与耦合物性

进入 [examples/analysis_controls](../../examples/analysis_controls/README.md)。
每个子目录都包含可独立使用的 `task.in` 和 `task.json`。
以有限温弹性为例，任选一种方式运行。Python 驱动还会检查示例的预期值。

```bash
python run.py thermoelastic_tensor
canvas --run thermoelastic_tensor/task.in --result-file elastic-ini.json
canvas --run thermoelastic_tensor/task.json --result-file elastic-json.json
```

### 从应变自由能得到两种弹性张量

[输入](../../examples/analysis_controls/thermoelastic_tensor/task.json)按温度和应变点排列每个原胞的自由能。
用同一参考晶胞，按 $xx,yy,zz,yz,xz,xy$ 顺序填写 Green 应变，后三个分量为工程剪切。
计算程序拟合二次曲面并检查极小值是否处于采样范围内部。
输出的 `expansion_per_k` 为平衡应变对温度的导数，使用参考构型的坐标。
本例前三个分量分别为 10、20 和 −10 μK⁻¹，第三个方向随温度升高而收缩。

令 $b=C_T\,d\eta/dT$。零外应力下，$C_S-C_T=T b b^T/(C_\eta/V_0)$。
分母中的热容取平衡构型的**固定应变热容**，用 eV/(原胞·K) 输入。
示例的等温 $C_{11}$ 为 120 GPa，300 K 的绝热值约为 120.501 GPa。可检查绝热修正矩阵是否半正定。
单独一条体积扫描不能确定全部剪切和混合分量。

[质心自由能](../../examples/analysis_controls/centroid_stability/task.json)使用同一组内部位移，
对每个温度和每条独立副本分别拟合。三个副本给出最低曲率过零位置约 225 K，
删一副本标准误约 5.77 K。这个数值表示给定局部极小值失稳的位置。
要确定一级相变的平衡温度，还需比较竞争相的自由能。只给一条副本时，标准误返回空值。

### 区分谱峰、散射事件与光学跃迁

| 示例 | 如何判断 |
| --- | --- |
| [节点搜索](../../examples/analysis_controls/locate_nodes/task.json) | 本例在倒空间分数坐标 0.25、0.75 处能隙闭合。拓扑荷需要另算。 |
| [表面声子](../../examples/analysis_controls/surface_spectrum/task.json) | 比较相同展宽的体内层和表面层。横坐标保留虚频符号，谱密度按频率平方计。只有 `certified_bulk_gap` 为真时才确认排除体模。 |
| [热输运](../../examples/analysis_controls/event_transport/task.json) | 对三、四声子可逆事件各录入一次单向平衡通量。控制例的 $\kappa_{xx}$ 约为 1.131 W/(m·K)。不要把线宽作为单向通量输入。 |
| [有限温发光](../../examples/analysis_controls/thermal_emission/task.json) | 两套振动模式必须映射到相同原子和内部子空间。300 K 示例截断后漏掉的总权重约为 $6.04\times10^{-7}$，保留线强不再归一。 |

### 从受约束弛豫到裂纹与氢

先用[两原子控制](../../examples/analysis_controls/relax_core_lj/task.json)核对冻结远场。
最小值的原子间距为 $2^{1/6}\sigma$。对斜晶胞，允许的分数坐标方向随晶格转动。
实际位错结构还要检查弛豫后的拓扑、尺寸和[滑移路径闭合](../../examples/dislocation/README.md)。
[迁移率](../../examples/analysis_controls/glide_mobility/task.json)需要已展开的位错线位置。
1–3 ps 内两条轨迹的速度分别为 −100 和 200 m/s。由多组剪应力拟合速度斜率，
再结合 Burgers 矢量长度得到拖曳系数。

[裂纹前沿](../../examples/analysis_controls/crack_front/task.json)将起裂位置作为种子。
最远的一处先发生孤立损伤，因此前两帧裂尖仍在 0 和 1 Å。第三帧连通后才到 3 Å。
[氢的应力响应](../../examples/analysis_controls/stressed_separation/task.json)取拉应力为正，
按 $-\sigma:\Omega$ 移动插入态与鞍点的能量。固定氢总量时给 `h_total`。
改为氢库边界时删去该键并指定 `mu_ev`。两个系综下，分离前后的氢量约束不同。

### 畴壁能垒与脉冲翻转

在示例根目录执行 `python run.py wall_kinetics`。
[五幅图像的能量](../../examples/analysis_controls/wall_kinetics/task.json)取自
PbTiO₃ 双畴壁记录 (本地归档 `benchmark/validation_runs/wall-ci-1798522485907/REPORT.zh.md`)。
正向与反向势垒均约为 3.159 meV，指该模拟胞中一对畴壁的这次移动。
两者之差由两个端点的能量差决定。畴壁形成能和单位面积迁移势垒要分别读取。

给 `pinned_ev` 时，应保持移动面积、端点类型和运动方向一致。每条路径独立扣除能量零点。
非零电场还需要对应的连续分支偶极矩。各脉冲内用正反向 Arrhenius 速率推进末态占比。
本例的尝试频率是演示参数，不能据此给出真实材料的翻转时间。
若中间存在另一个稳定态，应改用多步跃迁网络。

### 电边界、辐射和双层重构

[旋转压电张量](../../examples/analysis_controls/rotated_response/task.json)使用从晶体到实验室的旋转。
固定三分量电位移得到 $C_D=C_E+e^T\epsilon^{-1}e$。开路传播的平面波仅约束
波矢方向的电位移，需用原有体声波入口。
[二阶介电响应](../../examples/analysis_controls/nonlinear_dielectric/task.json)要求沿同一极化分支取样。
混合项 $E_x E_z$ 出现两次，读取对称张量分量时应使用二阶导数的一半。

[分层声学](../../examples/analysis_controls/layered_sh/task.json)的基底剪切波速为 4000 m/s。
低于该速度检查衰减，高于该速度检查向基底的能流。示例只给三个速度点，
找多阶根时须用能分辨不同根的速度网格。带电极负载的加密扫描在本例找到两个束缚模。
复速度极点给出实波数下的时间衰减率。

在示例根目录执行下面的对照。保持总膜厚和波长不变，把膜分成两个相同的子层。
无负载时得到 2599.51 m/s。加上面密度为 $10^{-4}$ kg/m² 的电极后，
两个解分别为 2215.44 和 3985.82 m/s。第一个根不能代表整个速度区间。

```python
import json
from pathlib import Path

import numpy as np

from canvas.acoustics.layers import layered_sh

data = json.loads(Path("layered_sh/task.json").read_text())["payload"]
film = data["layers"][0]
half = dict(film, thickness_m=film["thickness_m"] / 2)
data["layers"] = [half, half]
data["speeds_m_s"] = np.linspace(1900, 4800, 151)
for mass in (0.0, 1e-4):
    data["electrode_kg_m2"] = mass
    print(mass, layered_sh(**data)["bound_m_s"])
```

[配准场](../../examples/analysis_controls/relax_registry/task.json)把每个节点的局域黏附能与邻点弹性能相加。
直接原子对照必须保持相同胞、同一相对位移定义和节点顺序。对 61 和 85 原子的
LJ 控制，位移的原始均方根差分别为 0.1074 和 0.4106 Å。另行扣除整层平均相对
平移后，局部差分别为 0.00209 和 0.00395 Å。整层滑移本身有物理含义，不能用后者
替代原始差。详见联合验收记录 (本地归档 `benchmark/response34-20261229-1843/REPORT.md`)。

## 从非平衡轨迹到批量复核

从 [22 项可执行示例](../../examples/analysis_controls/README.md#dynamics-and-campaigns)
开始。下面的命令在 CANVAS 项目根目录执行，读取随例子保存的输入。
示例中重复受力使用 LJ，真实材料的定量预测需要独立评估模型和采样。

```bash
python examples/analysis_controls/run.py interface_windows
python examples/analysis_controls/run.py cooperative_hops
python examples/analysis_controls/run.py surface_diffusion
python examples/analysis_controls/run.py run_campaign
```

### 温度梯度、界面温度跳跃和长度效应

热端输入记为正，冷端移出记为负。设累计热量斜率为
$\dot Q_h$ 和 $\dot Q_c$，传热面积为 $A$，等价热流通道数为 $n$，
则 $J=(\dot Q_h-\dot Q_c)/(2nA)$。检查两个热浴的能量收支及分块斜率，
再对界面两侧的体相温度分别拟合。跳跃取两条直线在同一界面处的截距差。
[示例](../../examples/analysis_controls/interface_windows/task.json)中两侧梯度
分别为 1 和 2 K/Å，跳跃为 10 K。热流密度为 $1.60218\times10^{12}$ W/m²，
界面热导 $G=J/\Delta T$，热阻 $R=1/G$。改变拟合区间后检查
`relative_span`。若跳跃不可分辨，程序不给出无限大的热导。

[长度扫描](../../examples/analysis_controls/heat_size_scan/task.json)在相同材料顺序下
比较正反温差，将 $1/\kappa$ 对 $1/L$ 拟合，解析例子的截距为 0.1 m·K/W。
截距的倒数给出 10 W/(m·K)。应确认尺度区间适合这一外推。
本轮两条短热浴轨迹只检查能量账本，未用于该拟合。

### 受驱动体系的时间、速度和空间分组

- [自适应步长](../../examples/analysis_controls/adaptive_lj/task.json)对比一步与两次半步。
  使用返回的 `time_fs`，不要把帧数乘以初始步长。速度以 m/s 输入、输出。
  [辐照](../../examples/analysis_controls/irradiation_lj/task.json)在相同时刻按参考位点
  计数。每个方向从无残留到有残留只发生一次转换时才给出能量区间。
  短程排斥检查不能证明 LJ 适合真实辐照。
- [活塞](../../examples/analysis_controls/piston_lj/task.json)检查外功与能量变化。
  [波前](../../examples/analysis_controls/shock_balance/task.json)要求每帧有唯一的
  向下穿越，速度由展开坐标对时间拟合。下游用扣除流动后的内能和压缩为正的法向压力。
  `mean_state_residual_ev` 先平均状态再计算残差。直接平均逐帧残差时，
  压力与体积的协方差会影响结果。[受约束终态](../../examples/analysis_controls/hugoniostat_lj/task.json)
  固定压缩体积，计入速度缩放对动压的影响。它不能认证显式波已稳态。
- [沉积](../../examples/analysis_controls/deposit_lj/task.json)按各原子入射后的年龄比较位移。
  要算表面扩散，在基底参考系截取共同时间段，仅保留整个区间都驻留在高度窗内的原子。
  [表面扩散](../../examples/analysis_controls/surface_diffusion/task.json)沿正交面内基
  拟合 $\mathrm{MSD}_{\parallel}=4Dt+b$。短轨迹或弹道运动的 `diffusion_m2_s` 为空。
- [剪切驱动](../../examples/analysis_controls/shear_lj/task.json)使用反向运动的刚性壁。
  [流变分析](../../examples/analysis_controls/shear_response/task.json)逐次拟合速度梯度，
  按拉应力为正的约定计算 $\eta=\sigma_{xy}/(\partial v_x/\partial y)$。
  例中三个不同剪切速率给出 0.01 Pa·s。瞬态壁面牵引不能直接当成稳态体相黏度。
- [空间分箱](../../examples/analysis_controls/spatial_fields/task.json)扣除分箱内质心速度。
  势应力输入为拉应力乘体积，热流输入预先扣除对流。只有一个原子的分箱不报告温度。

### 离子、缺陷与增强采样

[跳跃网络](../../examples/analysis_controls/cooperative_hops/task.json)使用整数位点和
未折回坐标。同帧跳跃按共享位点分组。集体均方位移
$M_c=\langle|\sum_i\Delta\mathbf r_i|^2\rangle/N$，减去自项就是包含两种次序的交叉项。
α‑AgI 归档仅用来检验上述分解，示范网格标签不代表真实晶格位点。
[缺陷历史](../../examples/analysis_controls/defect_evolution/task.json)按最近参考位点
统计空位与多占位，位错线和晶界位置需预先识别。
[滞回](../../examples/analysis_controls/hysteresis/task.json)返回给定升降温程序下的
交叉温度。中点不能直接当作平衡临界温度。

[副本交换](../../examples/analysis_controls/replica_sampling/task.json)在有界的一维势能表上采样。
使用 `hills` 时先累积偏置，冻结后额外平衡，再按 $\exp(B/k_BT)$ 修正冷端样本。
续算时传回完整 `checkpoint`，`steps` 表示本次追加的步数。权重有效样本数未扣除时间相关性。

### 从预检到续算

[预设](../../examples/analysis_controls/scan_plan/task.json)依次展开 3、4、5 组候选值。
`parameters` 保留显式设置，`trials` 对应各行观测量。候选平台还须检查截断范围、
实际求导分支和独立副本数。[异常诊断](../../examples/analysis_controls/diagnose_run/task.json)
对多次计算均出现的同一负频模式建议沿本征矢弛豫。这个信号本身不能证明结构失稳。

```python
import json
from pathlib import Path
from canvas.analysis_tools import analyze

path = Path("examples/analysis_controls/run_campaign/task.json")
payload = json.loads(path.read_text())["payload"]
plan = analyze("run_campaign", dict(payload, plan_only=True))["result"]
first = analyze("run_campaign", payload)["result"]
rest = analyze("run_campaign", dict(payload, archive=first["archive"]))["result"]
print([job["status"] for job in first["jobs"]])
print(rest["attempts"])
```

第一次的状态依次为 `completed`、`deferred`、`reused`、`deferred`。
第二次只需执行 1 项。每批结束保存返回的 `archive`。若需要在进程意外中断时恢复已完成节点，
使用已有工作流检查点。输入、结构、模型、环境或代码身份变化后重新核对复用资格。
[查询](../../examples/analysis_controls/campaign_report/task.json)按记录条件精确匹配，
[报告](../../examples/analysis_controls/research_report/task.json)保留量纲、公式、误差和证据。
[单项核对](../../examples/analysis_controls/cross_verify/task.json)和批量核对共用
[首批 15 项对照量](../../src/validation/README.md#check-a-batch)与
[其余 175 项核对规则](../../src/validation/checks/README.md)。剪切黏度、
界面温度跳跃和集体位移的原始证据见第五、六阶段记录 (本地归档 `benchmark/dynamics56-20261229-1921/REPORT.md`)。

### 怎样判断一项核对能证明什么

打开[混合示例](../../examples/analysis_controls/verify_campaign/extended.json)，
在副本中执行 `canvas --run extended.json --result-file mixed.json`。
也可以使用同目录下的 [extended.in](../../examples/analysis_controls/verify_campaign/extended.in)。
在 `data.result.checks` 中查看每一行的 `evidence_type`、观测量和原始数组。

| 工具 | 示例结果 | 核对依据 |
| --- | --- | --- |
| `fit_size_dependence` | 外推截距为 2.0 × 10⁻⁵ cm²/s | 从同一组尺寸和扩散系数独立拟合截距 |
| `hysteresis` | 回滞宽度为 100 K | 用升温和降温交点 250 K、150 K 核对差值，交点本身仍来自原计算 |
| `defect_cycles` | 第一段新增、消失、保留数依次为 1、0、1 | 对相邻两组缺陷编号取差集和交集，计数须完全相等 |
| `compare_settings` | 检出混用能量参考 | 核对程序和能量参考标志，不能据此比较绝对能量 |

这四类证据分别对应同输入独立归约、结果内部关系、离散检查与接口契约。
同一个工具的其他输出需要另行验证。尤其要区分分析公式和材料本身的采样质量。
例如冲击算例中，按前沿位置拟合传播速度可以通过核对，但原始 155 项的铝冲击稳态
判据仍未通过。复核旧批次时，单独传入 `archive` 只覆盖已有结果。如果还要查看
原计算的失败与暂缓记录，须传入完整的 `campaign` 回执。

### 怎样一次核对不同模块的计算结果

把[示例目录](../../examples/analysis_controls/verify_campaign/README.md)复制到空目录，
在副本中运行下面的命令。示例只用已有数字，不需要准备势函数或运行分子动力学。

```sh
canvas --run task.json --result-file receipt.json
```

从回执提取 Markdown 报告，并在终端查看每个观测量。

```python
import json
from pathlib import Path

result = json.loads(Path("receipt.json").read_text())["data"]["result"]
Path("report.md").write_text(result["markdown"], encoding="utf-8")
for row in result["checks"]:
    print(row["tool"], row["status"], row.get("actual"), row.get("unit"))
```

| 分析 | 本例中的数值 | 如何判断结果 |
| --- | --- | --- |
| 有限团簇的德拜散射 | 3.5 和 2.5 fm² | 零波数时相干交叉项为 1 fm²，第二个波数满足 $Qr=\pi$，交叉项消失 |
| 薄片弯曲刚度 | 2 eV | 正负曲率的能量先扣除膜内贡献，偶次部分满足 $\Delta E=DA\kappa^2/2$ |
| AKMC 势阱逃逸 | 两个出口各 0.5 | 连续时间速率矩阵与离散跳跃链给出的出口概率一致 |

本例返回 `counts = {"passed": 3}`。执行成功只说明已生成报告。
验收还要看 `passed` 及每行的 `status`。各工具分别指定与观测量同单位的
`atol` 和无量纲的 `rtol`。对第 $i$ 个数，CANVAS 值 $x_i$ 和对照值 $r_i$ 应满足
$|x_i-r_i|\leq\mathrm{atol}+\mathrm{rtol}\,|r_i|$。相对误差统计只纳入
$|r_i|>\mathrm{atol}$ 的项。最大绝对误差所在位置 `worst_index` 从零开始。

若某行出现 `missing_tolerance`，请在 `payload.tolerances` 下按工具名补齐两个限值。
`unsupported` 表示没有登记可比的参考方法，`deferred` 表示本轮预算不足。
两者均未运行该项分析。`outside_tolerance` 表示已得到可比数值，但存在超差。
可以在 `checks` 中查看两组数组、单位和超差元素个数。

### 复核旧批次并保留失败记录

[两节点工作流](../../examples/analysis_controls/verify_campaign/workflow.json)把
`@batch.result` 接到 `verify_campaign` 的 `campaign` 输入。复核节点
读取原有结果，`attempts` 为 0。若手头已有 `run_campaign` 的完整回执，
也可将其中的 `data.result` 原样传给 `campaign`。这样可以保留失败、
暂缓以及重复请求的顺序。只提供 `archive` 时，报告仅覆盖已存档结果。

要继续运行曾暂缓的请求，请在原请求中保留 `requests` 和 `tolerances`，
补入 `archive` 并设置新的 `budget`。只有输入、条件和运行环境等身份全部匹配时
才复用已有结果。验收实例 (本地归档 `benchmark/crosscheck-20261229-2013/REPORT.md`)
展示了数据损坏、数值超差和正常回放的区别。上述检查共享输入数据，
不能单独证明轨迹已采样充分或势函数能准确预测材料性质。
