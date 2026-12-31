# 自适应动力学蒙特卡洛（AKMC）

[教程目录](README.md) · [Dimer 与已知跃迁网络](reaction_paths.md) · [CI-NEB](07_neb.md) · [离子输运](ionic_transport.md)

<!-- Use the tutorial's existing section numbers in the printed chapter. -->
```{raw} latex
\setcounter{secnumdepth}{0}
```

## 1. 功能用途

把两个 Ar 原子固定在一条直线上，第三个 Ar 原子只能沿这条直线移动。
它靠近右侧原子时，往左移动需要越过多高的势垒？如果只给出右侧的初始构型，
能否找到左侧的稳定位置，并估计第一次跃迁要等多久？

自适应动力学蒙特卡洛（`akmc`）从一个初态出发，固定晶胞，逐个搜索当前
局部极小值通往其他极小值的路径。它在每次跃迁前检查已找到的出边，
在需要时补充搜索。这里的出边指从当前状态出发、经一个确定鞍点的有向跃迁。
本例只需初始结构和 Lennard–Jones（LJ）势，读者可以用几何对称性预判鞍点，
再检查一次实际运行的跃迁顺序、等待时间和原子位移。

若已知一对初末态且目标是精确求解这条路径，先看 [NEB](07_neb.md)。
若已知所有跳跃的速率和晶格平移，可直接使用 [diffusion](reaction_paths.md)。
研究格点占位变化及相平衡时，见 [MC](14_mc.md)。

## 2. 算法原理

### 2.1 从极小值建立事件目录

程序先弛豫活动坐标，检查剩余力与允许子空间的曲率。随后在该极小值附近
扰动原子，用 Dimer 搜索鞍点。候选构型必须在消去适用的刚体零模后恰有
一个负曲率方向。沿这个方向向两侧微移并分别弛豫，两端都要通过极小值检查，
其中一端必须能返回出发状态。若仅仅回到同一构型、同一周期镜像，净位移为零，
这条候选就不能推进时钟。

状态匹配保留原子标签。判定两个构型等价时允许周期平移，计算迁移距离时
保留原子的**展开位移**。因此，回到同一状态编号但跨过晶胞边界的跃迁仍可能
贡献扩散。程序为每个新鞍点建立正反向通道。重复发现已有通道只增加命中次数，
不会重复计入速率。两个极小值之间经过不同鞍点的平行通道则各自贡献速率。

### 2.2 从势垒抽取通道和等待时间

记出发极小值的总能量为 $E_i$，通道 $a$ 的鞍点能量为 $E_a^\ddagger$，
单位均为 eV。$T$ 为绝对温度，$k_{\mathrm B}$ 为玻尔兹曼常数。
该通道的势垒与速率为

$$
\Delta E_a=E_a^\ddagger-E_i,\qquad
k_a=\nu_a\exp\!\left(-\frac{\Delta E_a}{k_{\mathrm B}T}\right).
$$

这里的 $\nu_a$ 以 Hz 计。本例用 `prefactor_mode = constant` 给所有通道
指定同一尝试频率。选用 `vineyard` 时，程序取出发极小值所有稳定模普通频率的
乘积，除以鞍点稳定模普通频率的乘积。两者必须使用一致的约束和零模处理。
反向势垒以另一端极小值为能量零点，前因子也取反向出发态的振动谱。

当前总逃逸速率 $K_i$ 的单位为 $\mathrm{s}^{-1}$。在已经找到的出边中，
通道概率和等待时间分别为

$$
K_i=\sum_a k_a,\qquad
P(a\mid i)=\frac{k_a}{K_i},\qquad
\Delta t=-\frac{\ln u}{K_i},\quad 0<u<1.
$$

$u$ 为均匀随机数。即便某个状态只有一个出口，每次抽到的等待时间也会不同。
若遗漏了一条快速通道，$K_i$ 会偏小，平均等待时间 $1/K_i$ 会偏大。
搜索花费的计算机时间和失败尝试次数都不计入物理时间。

## 3. 操作步骤

### 3.1 准备初态

从仓库根目录把算例复制到一个新的可写目录。下文提供四种直接调用方式和一种智能体调用方式。
要比较不同入口，请为每次运行准备独立副本，以免读到前一次的检查点。

```bash
cp -R examples/akmc_Ar work_akmc_Ar
cd work_akmc_Ar
canvas --describe akmc
```

```{literalinclude} ../../examples/akmc_Ar/POSCAR
:language: text
:caption: POSCAR
```

第 1、2 号原子的 $x$ 坐标为 3.40 和 6.60 Å。第 3 号原子从 5.47 Å
出发，只有 $x$ 方向可以移动。势能关于 $x=5.00$ Å 对称，因而中心是
一个候选驻点。它究竟是极小值还是鞍点，仍需检查曲率。
`select_atoms = all` 保留输入中的冻结约束。

### 3.2 INI 调用

```{literalinclude} ../../examples/akmc_Ar/task.in
:language: ini
:caption: task.in
```

```bash
canvas task.in --validate-only
canvas task.in
```

本例用 $\sigma=1.00$ Å、$\epsilon=0.20$ eV、截断半径 3.00 Å 构造一维双势阱。
600.00 K 用来把势垒换算为速率。这里的 Ar 只提供原子种类和质量，势参数
用于演示双势阱跃迁，不宜拿来推断真实固态氩在该温度下的性质。

```{tabularcolumns} \X{32}{100}\X{68}{100}
```

| 参数 | 如何影响本例 |
| --- | --- |
| `initial_displacement` | 每次尝试从极小值扰动 0.20 Å，帮助 Dimer 离开谷底。该值不代表最终跳跃距离。 |
| `force_tol`、`max_iters` | 局部优化的力阈值为 $1.00\times10^{-5}$ eV/Å，单次迭代预算为 100。收敛后还需检查曲率和两侧终点。 |
| `min_searches` | 每个状态至少要有 2 次有效命中。命中数可以大于不同通道数。 |
| `repeat_window` | 连续 1 次重新发现已有通道即可满足本例的重复窗口。还须覆盖各活动原子中心。 |
| `max_searches` | 每个状态最多尝试 24 次，失败也占预算。若到达上限仍未满足条件，程序不抽取下一跳。 |
| `kmc_steps`、`random_seed` | 最多提交 3 次跃迁。种子 4 决定搜索扰动与事件时钟各自的随机数流。 |

### 3.3 直接命令行

```bash
canvas --task akmc \
  --system.input-structure POSCAR --system.lattice-dim 3D \
  --system.output-prefix akmc --potential.potential-type lj \
  --potential.lj-sigma 1.0 --potential.lj-epsilon 0.2 \
  --potential.lj-cutoff 3.0 --execution.cpu-threads 1 \
  --execution.num-workers 1 --akmc.output-dir results \
  --akmc.temperature-k 600.0 --akmc.kmc-steps 3 \
  --akmc.random-seed 4 --akmc.select-atoms all \
  --akmc.initial-displacement 0.2 --akmc.force-tol 1e-05 \
  --akmc.max-iters 100 --akmc.min-searches 2 \
  --akmc.repeat-window 1 --akmc.max-searches 24 \
  --akmc.prefactor-mode constant \
  --akmc.attempt-frequency 10000000000000.0 \
  --akmc.single-vacancy false --akmc.auto-plot false \
  --result-file receipt.json
```

### 3.4 JSON 调用

```{literalinclude} ../../examples/akmc_Ar/task.json
:language: json
:caption: task.json
```

```bash
canvas --run task.json
```

### 3.5 Python 调用

随例的 `run.py` 读取同目录的 `task.json`，将各节参数交给统一的任务入口。
`main()` 返回运行回执。以下命令执行一次任务并打开本例的科学结果。

```{literalinclude} ../../examples/akmc_Ar/run.py
:language: python
:caption: run.py
```

```bash
python - <<'PY'
import json
from pathlib import Path
from run import main

receipt = main()
report = json.loads(Path("results/akmc_report.json").read_text())
print(receipt["status"], report["status"])
print(report["steps"], report["time_s"], report["state_residence_s"])
print(report["transport"]["status"])
PY
```

若已有 CANVAS 结构和势函数对象，可直接运行
`AKMCEngine(structure, potential, params).run()`。这里的 `params` 是扁平的
计算参数字典。返回的 `AKMCResult` 提供 `events`、`catalog`、`transport`
及 `final_structure`。例如，`result.displacements[j, i]` 是第 $j$ 次
跃迁后第 $i$ 个数组元素对应的原子相对初态的累计位移，单位为 Å，
其中 `j=0` 为初态，`i=0` 对应输入的第一个原子。

### 3.6 使用智能体的 MCP 调用

从仓库根目录准备独立副本，并为本地 MCP 客户端指定工作根目录。
下列命令通过标准输入输出启动服务，仅授权执行 `akmc` 任务。

```bash
mkdir -p work_akmc_mcp/examples
cp -R examples/akmc_Ar work_akmc_mcp/examples/mcp
python -m canvas.mcp --root work_akmc_mcp \
  --allow-execute --allow-operation akmc
```

客户端调用 `execute_request` 时，将第 3.4 节的完整 JSON 对象作为 `request`，
将 `workdir` 设为 `examples/mcp`，使用独立的 `request_id`。
客户端在服务端根目录下解析输入，结果写入 `examples/mcp/results/`。
本例的完整请求 (本地归档 `benchmark/akmc-validation/installed/wheel01/routes-Ar/examples/mcp/request.jsonl`)
包含初始化消息和执行参数。工作流还可以通过
有向图输入 (本地归档 `benchmark/akmc-validation/installed/wheel01/routes-Ar/examples/workflow/workflow.json`)
分别取得末态结构和结果记录。

### 3.7 进阶算例：寻找四势阱中容易漏掉的出口

如果两个鞍点通往同一个势阱，应该把它们算作几条出口？在
[四势阱算例](../../examples/akmc_Ar_four_well/README.md)中，
[四个固定原子](../../examples/akmc_Ar_four_well/POSCAR)围住第 5 个 Ar 原子。
它可以沿三个方向移动，既可以从笼内跨过低势垒，也可以穿过周期边界进入相邻晶胞。
先预测哪一类跃迁更常见，再用第 5.4 节的事件目录检验。

从仓库根目录另开工作副本，使用随例的
[task.in](../../examples/akmc_Ar_four_well/task.in) 运行。

```bash
cp -R examples/akmc_Ar_four_well work_akmc_four_well
cd work_akmc_four_well
canvas task.in --validate-only
canvas task.in
```

也可在独立副本中选择 `canvas --run task.json` 或 `python run.py`。
[JSON 输入](../../examples/akmc_Ar_four_well/task.json)与
[Python 脚本](../../examples/akmc_Ar_four_well/run.py)共用相同配置。
本例的立方晶胞边长为 10.00 Å，三维周期。沿用双势阱的 LJ 能量和长度参数，
把截断半径改为 4.00 Å，在 600.00 K 下使用 Vineyard 前因子。每次优化最多
2400 步，以便在边界鞍点附近的平坦区域继续下降。

```{tabularcolumns} \X{31}{100}\X{69}{100}
```

| `[akmc]` 设置 | 如何选择和核查 |
| --- | --- |
| `periodic_seeds` | 默认关闭。本例开启后，先将活动原子沿允许的周期方向移动半个晶格矢量，在允许的自由度内寻找驻点。这些尝试占用 `max_searches`，不计入随机重复命中次数。 |
| `branch_angle_deg` | 不指定时沿负模下降。显式取值须大于 0° 且小于 90°。本例取 7.00°，同时探测正负偏角及其半角，自动启用双距离复核。 |
| `verify_connectivity` | 可单独开启。沿每条测试轴向两侧分别释放 0.05 Å 和 0.025 Å，核对初始降能、端点曲率、返回侧和展开位移。 |
| `search_confidence` | 重复命中 $R$ 次时，$R>1$ 的分数为 $1-1/R$，否则为零。本例设为 0.80，最近一次新增出口后，至少要有 5 次有效重复命中，且每个活动中心都要有重复命中。仍须满足最少命中数和重复窗口。 |
| `max_barrier_ev` | 本例不设上限。若设置能垒窗口，正反向任一势垒超过上限，整对通道都会被排除。第 5.4 节说明这种筛选可能遗漏多少速率。 |

更改上述搜索条件时使用新目录。若只需扩大搜索预算，可保留原检查点并增加
`max_searches`。

## 4. 输出文件

先打开 `results/akmc_report.json`，确认 `status`、`steps` 和 `time_s`。
命令执行成功只表示已取得一份结果。搜索预算用尽等情况也会保留已经完成的部分。

```{tabularcolumns} \X{34}{100}\X{66}{100}
```

| `results/` 下的文件 | 读法 |
| --- | --- |
| akmc_report.json (本地归档 `benchmark/documentation/akmc/akmc_report.json`) | `search_statistics` 列出各状态的尝试、有效命中、通道数、总速率和停止原因。`state_residence_s` 为各状态累计停留时间。 |
| akmc_catalog.json (本地归档 `benchmark/documentation/akmc/akmc_catalog.json`) | `states` 保存极小值及搜索历史，`channels` 保存鞍点、反向通道、势垒、速率和周期镜像。 |
| akmc_events.dat (本地归档 `benchmark/documentation/akmc/akmc_events.dat`) | 每行一次已提交跃迁。第 5 列为抽样时的目录版本，第 6 至 8 列为总速率、等待时间和累计时间。 |
| akmc_trajectory.extxyz (本地归档 `benchmark/documentation/akmc/akmc_trajectory.extxyz`) | 初态和每次跃迁后的展开坐标。`id` 标记原子身份，`akmc_displacement` 为累计位移，`time_s` 为帧时间。 |
| `checkpoint.json` 和 `checkpoint.json.akmc/` | 前者指向最后一次提交，后者保存校验过的目录快照和事件链。复制续算目录时两者需一起保留。 |

### 4.1 绘图与回放

本例默认 `auto_plot = false`。若已在 Python 中取得 `result`，直接调用
`result.plot_all("results", "akmc", export_plot_data=True)` 即可输出图和回放档案。
返回的 `saved` 和 `skipped` 分别记录已输出的图片和缺少数据的原因。
在配置文件中启用绘图时，把 `task.in` 的 `[akmc]` 节改为 `auto_plot = true`，
再在本例目录的 `plot.in` 中写入

```ini
figure_format = pdf
separate_figures = true
export_plot_data = true
```

程序按性质分别绘制能量、势垒、速率、等待时间、搜索历史、位移和输运等结果。
在跃迁网络图中，纵轴是出发状态，横轴是目标状态，色条为同一对状态之间各通道
速率之和。下列命令只读取已有图的归档和伴随的 NPZ 数组，不再调用势函数。

```bash
canvas --plot-only --plot-data results/akmc_network.pdf.plot.json \
  --output network.svg
```

## 5. 结果分析

### 5.1 三次跃迁为什么用了不同的时间

本例的移动原子弛豫到 $x=5.48$ Å，搜索找到位于 $x=5.00$ Å 的鞍点和
$x=4.52$ Å 的另一个稳定位置。回到右侧状态时，程序复用了已建立的事件目录。
两侧能量相同，正反向势垒均为 0.12 eV。独立复核 (本地归档 `benchmark/akmc-validation/search/argon-trial-1/argon.json`)
用两项 LJ 势之和求导，并用 ASE Dimer 另找鞍点。两种参考与本次搜索的
势垒差均小于 $1.00\times10^{-10}$ eV。

```{tabularcolumns} \X{14}{100}\X{25}{100}\X{31}{100}\X{30}{100}
```

| 步号 | 通道 | 等待时间（ps） | 累计时间（ps） |
| --- | --- | --- | --- |
| 1 | `c0` | 0.02 | 0.02 |
| 2 | `c1` | 1.97 | 1.99 |
| 3 | `c0` | 0.32 | 2.31 |

```{figure} /_static/results/akmc_Ar/ar_jumps.*
:width: 92%
:alt: 第三个 Ar 原子的横坐标在两个稳定位置间切换，第二次等待最长。

三原子 LJ 模型中第 3 号原子的横坐标。横轴为物理时间，标记给出各次跳跃完成的时刻。图由归档的事件表和轨迹重绘。
```

第一行表示在 `s0` 等待约 0.02 ps 后沿 `c0` 到达 `s1`。图中最长的水平段
对应此前到达的 `s1`，到 1.99 ps 才沿 `c1` 返回。两态总逃逸速率均为
$9.78\times10^{11}$ s$^{-1}$，理论平均等待时间约 1.02 ps。图中的单次间隔
由随机抽样决定。两个状态的能量几乎完全相同，单看能量曲线很难发现原子换了位置。

三次跳跃只能说明该受限模型可以往返跃迁。由于原子始终停留在两个位置之间，
即使延长本算例也不能由往返次数推断体扩散率。原始命令参数 (本地归档 `benchmark/documentation/akmc/argv.json`)、
绘图脚本 (本地归档 `benchmark/documentation/akmc/publish.py`)和五种调用方式及工作流的对照记录 (本地归档 `benchmark/akmc-validation/installed/wheel01/routes-Ar/checks.json`)
可供核查。

### 5.2 用受限 Al 空位核对一条路径

[Al 空位输入](../../examples/akmc_Al_vacancy/task.in)使用
`models/mace-mh-1.model` 和 `omat_pbe` 模型头，固定前两个原子，
只有第三个原子可以移动。保持仓库中的相对路径。先从初态搜索，再与
[同一约束下的 CI-NEB 路径](../../examples/neb_Al_vacancy/README.md)核对，
尤其要确认原子标签和周期镜像一致。

一次独立搜索记录 (本地归档 `benchmark/akmc-validation/remote/probe1/log`)使用
单次搜索种子 5 和初始扰动 0.60 Å，得到势垒 0.93 eV，与同通道 CI-NEB
完整精度基准 (本地归档 `benchmark/akmc-validation/installed/wheel01/Al-CI-NEB.json`)相差约 $9.42\times10^{-10}$ eV。该记录的搜索参数与随例任务中的
整段轨迹种子不同。这个三原子周期模型冻结了周围原子，结果只验证受限路径，
不能用来预测稀空位极限下的迁移率。

**如何判断第一次抽到的时间能否代表材料？** 可以先看每一步抽样时可用的通道，
再检查后续搜索是否给同一初态增加了出口。以随例任务在 600 K 下执行一次 `canvas --run task.json`，
保留检查点，将 `task.json` 中的 `kmc_steps` 增至 4，保持搜索分布及势函数不变，
执行 `canvas --run task.json --resume`。本次算例在扩展时使用两个 CPU 工作进程。
以下数值来自实际事件文件 (本地归档 `benchmark/akmc-validation/remote/restart/Al/wheel01-more-recover/results/akmc_events.dat`)，
各步目录见独立回放 (本地归档 `benchmark/akmc-validation/installed/wheel01/journal-extended.json`)。

| 跃迁 | 抽样起点 | 事件表版本 | 当时的出口数 | 总逃逸速率（s⁻¹） | 累计物理时间（μs） |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | s0 | 1 | 1 | 167757.26 | 7.302605 |
| 2 | s1 | 3 | 4 | 335514.51 | 8.954456 |
| 3 | s0 | 4 | 3 | 503271.76 | 9.458338 |
| 4 | s1 | 5 | 6 | 671029.02 | 9.772543 |

最终目录里 s0 有四条出口。若用相同前因子和温度重新估计平均等待时间，
$1/\sum_j k_{0j}$ 将从约 5.96 μs 降到 1.49 μs。表中的 7.30 μs 是第一次
随机抽到的等待时间。程序在 `revisions` 中标记受新增通道影响的历史步，
保留原始抽样时钟。读者可借此识别早期搜索不充分造成的偏差。
短轨迹足以核对通道、抽样与续算，仍不足以给出收敛的材料扩散系数。

### 5.3 从不等间隔轨迹估计输运

对观测时长 $t_{\rm obs}$ 和延迟 $\tau$，每个时间原点 $t$ 的位移为
$\Delta\mathbf r_i=\mathbf r_i(t+\tau)-\mathbf r_i(t)$。
程序在分段常值轨迹的全部有效时间原点上积分。以 $N$ 个活动原子为例，
示踪位移张量为

$$
M_{\rm tr}(\tau)=\frac{1}{N(t_{\rm obs}-\tau)}
\int_0^{t_{\rm obs}-\tau}\sum_{i=1}^{N}
\Delta\mathbf r_i\,\Delta\mathbf r_i^{\mathsf T}\,{\rm d}t .
$$

`transport.moments_A2` 中的 `tracer` 保存该量。`collective` 先将原子位移
求和再取外积，仍除以 $N$，因此保留原子间交叉项。例如两个原子沿相反方向
等距离交换位置，示踪量非零，集体位移为零。这里没有引入电荷权重，
计算电导率时应参阅[离子输运](ionic_transport.md)。

只有模型确实包含一个可跟踪的空位，且原子和空位满足位点守恒时，才应开启
`single_vacancy`。此时程序用原子总位移的相反数估计空位位移。协同跳跃中的
所有原子共用一个时间戳。如果 `max_time_s` 在下一跳之前截断轨迹，最后一个
状态的停留时间累计至截止时刻，程序不会为这段等待额外写入一次跳跃。

扩散区间内，以时间为秒、位移为 Å，周期子空间内的张量拟合满足

$$
D_{\alpha\beta}=\frac{10^{-20}}{2}
\frac{{\rm d}M_{\alpha\beta}}{{\rm d}\tau}
\quad(\mathrm{m}^2/\mathrm{s}).
$$

[二维 Li 跳跃模型](../../examples/diffusion_Li_2D/task.in)提供一个可解析的
对照。沿 $x$ 和 $y$ 的单次步长分别为 2.00 与 3.00 Å，各正反方向速率均为
$1.00\times10^{12}$ s$^{-1}$。每轴都有两条有向边，因此 $D_{xx}$ 和 $D_{yy}$
的解析值分别为 $4.00\times10^{-8}$ 和 $9.00\times10^{-8}$ m$^2$/s。
八次独立抽样 (本地归档 `benchmark/akmc-validation/outputs/wheel01-li/statistics.json`)
每次 4096 跳，平均估计分别为 $4.02\times10^{-8}$ 和
$9.09\times10^{-8}$ m$^2$/s。该对照使用已给定的完整网络，验证周期位移、
时间加权和张量计算。它没有检验鞍点搜索能否找到所有通道。

### 5.4 四势阱中，为什么高势垒路径反而主导跃迁？

在第 3.7 节的工作目录打开
搜索报告 (本地归档 `benchmark/akmc-validation/eon-r3/production/eon03b/Cage/results/akmc_report.json`)。
找到 `search_statistics` 下的 `s0`。这次搜索尝试了 21 次，得到 12 次有效命中，
最终只有 4 条不同的出口。`split_attempts` 和 `recovered_attempts` 都列出
`[0, 1]`，说明前两次搜索发现了分叉，并通过偏离负模的方向找回了连接。

**先判断路径是否连接初态。** 打开 `results/checkpoint.json.akmc/searches/s0/0/`
下的 directions.json (本地归档 `benchmark/akmc-validation/eon-r3/production/eon03b/Cage/results/checkpoint.json.akmc/searches/s0/0/directions.json`)。
从零开始数，`direction_checks` 的第 0 项是负模方向。其余 8 项来自两条
横向对角方向，每条分别测试正负全角和半角。图中只画第一组方向的全角与轴向结果。

```{figure} /_static/results/akmc_Ar_four_well/descent.*
:width: 96%
:alt: 同一边界鞍点两侧的下降轨迹。轴向停在两个叉号处，负偏角连接 s0 和 s1，正偏角连接 s3 和 s2。

从边界鞍点（菱形）两侧释放 0.05 Å 后，第 5 个原子的弛豫轨迹在展开的
$xy$ 平面上的投影。竖虚线是晶胞边界，圆点是极小值，叉号是仍有两个负曲率方向的驻点。
```

沿灰线下降时，即使剩余力很小，两个叉号处仍有不稳定方向，记录为 `wrong_index`。
橙色虚线两端都是极小值，但没有一端返回 `s0`，所以对这次搜索是 `disconnected`。
蓝线连接 `s0` 和 `s1`。在 −7.00° 和 −3.50° 下，两种释放距离都确认了这条路径，
因此 `selected_direction` 为 3。`bifurcation = true` 表示鞍点同一侧能进入不同势阱。
这些优化轨迹用于判断连通性，不能由各颜色的条数估计动力学分支概率。
制图脚本 (本地归档 `benchmark/documentation/akmc/four-well/plot_descent.py`)直接读取每个方向的 `branches.json`。

**再判断哪些速率应该相加。** 在四势阱工作目录运行以下命令，读取
事件目录 (本地归档 `benchmark/akmc-validation/eon-r3/production/eon03b/Cage/results/akmc_catalog.json`)
中 `s0` 的出边。最后一列是第 5 个原子的展开位移，单位为 Å。

```bash
python - <<'PY'
import json
from math import fsum
from pathlib import Path

data = json.loads(Path("results/akmc_catalog.json").read_text())
ids = data["states"]["s0"]["outgoing"]
edges = [data["channels"][key] for key in ids]
for edge in edges:
    jump = [round(x, 2) for x in edge["displacement"][4]]
    print(edge["id"], edge["target"], f'{edge["rate"]:.2e}', jump)
print("Total (1/s)", f'{fsum(edge["rate"] for edge in edges):.8e}')
PY
```

本次记录中，`c0` 和 `c2` 都从 `s0` 到达 `s1`，但前者沿 $x$ 跨胞，
后者沿 $y$ 跨胞。第 5 个原子的面内位移分别为 $(9.05,-0.95)$ Å 和
$(-0.95,9.05)$ Å，对应不同的鞍点。两条通道各计一次。同一条通道在多个
释放方向上得到确认时，仍只计一次。

| 路径 | 条数 | 势垒（meV） | 前因子（Hz） | 单条速率（s⁻¹） |
| --- | ---: | ---: | ---: | ---: |
| 笼内 | 2 | 94.65 | $3.51\times10^{12}$ | $5.62\times10^{11}$ |
| 跨周期边界 | 2 | 420.62 | $1.55\times10^{16}$ | $4.55\times10^{12}$ |

把表中两行代入第 2.2 节的速率公式。跨胞通道虽然势垒更高，振动前因子却大了
约四千倍，因此贡献了初态总逃逸速率的 **89.00%**。若只保留笼内通道，
平均等待时间就会从约 97.88 fs 增至 889.72 fs。这个例子也说明了为什么要
在比较目录时同时核对势垒、前因子和出口数。

### 5.5 用 EON 独立核对四个势阱

两套程序使用相同的初始笼形结构、冻结约束、LJ 参数和温度，各自搜索鞍点。
CANVAS 用 0.001 Å 中心差分，EON 用 0.00001 Å 单边差分计算振动谱，
Ar 质量分别为 39.948 和 39.95 u。先按原子标签和周期最小镜像匹配极小值，
再逐条核对鞍点位置和跨胞方向。
这里按活动原子折回晶胞后相对中心的
$x$、$y$ 坐标符号标记各势阱，状态编号取自本次 CANVAS 运行。

EON 首次运行只从 3 个势阱出发，记录了 10 条有向通道，其中 `s3` 只有 2 条。
随后分别从 `s2` 和 `s3` 独立补查，各找到 4 条。去掉跨表重复的 2 条后，
EON 和 CANVAS 都观察到 16 条有向通道。下表每行使用对应出发态的一份完整记录。
相对差取两者总速率之差的绝对值除以 CANVAS 总速率，按未舍入数据计算。

| 出发态 | CANVAS（$10^9$ s⁻¹） | EON（$10^9$ s⁻¹） | 相对差（$10^{-6}$） |
| --- | ---: | ---: | ---: |
| `s0`（+，+） | 10216.12 | 10217.35 | 120.60 |
| `s1`（−，−） | 10216.10 | 10214.38 | 168.38 |
| `s2`（−，+） | 10216.10 | 10216.15 | 5.22 |
| `s3`（+，−） | 10216.10 | 10216.16 | 5.92 |

总速率最大相对差为 **0.01684%**，低于预设的 0.10%。正反向势垒最大绝对差为
$9.61\times10^{-11}$ eV，单通道速率最大相对差为 0.01780%。
逐通道数据 (本地归档 `benchmark/akmc-validation/eon-r3/comparison.json`)保留了首次 EON 搜索缺失的出口。

**换一个释放角度，还能找到相同的出口吗？** 在初态的两次定向复核中，
把 7.00° 改为 5.00° 后，
两个边界候选在半角下都未能确认，程序以 `angle_sensitive` 拒绝收录。
若同一初态、同一鞍点出现多个相互冲突的合格产物，`branch_ambiguous`
表示不能直接分配速率。出现这两种情况时，先查看两端曲率及释放距离，
再比较不同角度下的出口和总速率。

同起点下降复核 (本地归档 `benchmark/akmc-validation/eon-r3/REPORT.md`)还发现，
48 次局部下降中有 36 次直接得到一致的极小值，另 12 次 EON 在二阶驻点附近
满足了力停止条件。收紧停止条件后有 11 次通过，最后一次从原终点重启后通过。
因此，目录吻合只说明本算例已观察到的通道一致。`repeat_score = 0.80`
也不能解释成已找到 80% 的通道或总速率。

## 6. 注意事项

- **未找到出边。** `no_verified_event` 表示当前搜索预算内没有合格通道。
  检查活动原子、初始扰动、负曲率和两侧弛豫记录。不能据此把跃迁速率设为零。
- **搜索尚不充分。** `search_incomplete` 表示已有通道，但覆盖或重复条件尚未满足。
  固定初态、势和温度，用不同种子及更大的 `max_searches`、`repeat_window` 对比
  主导通道和总逃逸速率。若 `revisions` 非空，检查新增通道影响了哪些历史步。
- **中断续算。** 例如先在三原子双势阱的新副本中把 `kmc_steps` 改为 1，运行 `canvas task.in`。
  把步数恢复为 3，再执行 `canvas task.in --resume`。用 `akmc_events.dat`
  逐行对照第 5.1 节的三原子原始事件文件，检查首跳没有重复、累计时间没有重置。
  续算时保留原模型、结构、约束、温度和速率定义。
- **扩散窗口。** `lags_s` 接受至少三个递增的正时间点，单位为秒。留空时自动选取。
  当前实现要求该统计对象至少有 100 次非零位移事件，最大延迟不超过总时长的
  十分之一，张量迹的对数斜率在 0.75 至 1.25 之间，并检查扩散张量的本征值。
  `insufficient_sampling` 时不报告扩散张量。`finite_window_only` 仅表示
  某个统计对象得到了有限窗口估计，仍需逐项检查 `diagnostics`、独立副本和窗口敏感性。

```{raw} latex
\setcounter{secnumdepth}{2}
```
