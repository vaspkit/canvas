# 离线 MD 实算 · 原始日志、相关函数与输运

下面五个算例从已有轨迹、日志或统计表开始。命令均从 CANVAS 项目根目录执行。可复现输入位于 `examples/`。核对数据 (本地归档 `benchmark/documentation/tutorials/extended-real-runs/manifest.json`)给出输入、结果和校验值。

(pcdat-tutorial)=

## 本章导读与 5 项归档离线分析总览

很多时候你手头已经攒好了过去跑完的 **VASP `PCDAT` / `OSZICAR`**、**含氢水体系轨迹**，或是**多个独立种子与多个温度的扩散结果**，不想为了重算统计量再起一轮昂贵 MD。本章 5 个锚点教程（保留全部 `{ref}` 锚点供其他章直接跳转）演示如何直接消化这些历史资产：

```{tabularcolumns} \X{24}{100}\X{26}{100}\X{50}{100}
```

| 子操作 | 示例输入资产 | 核心输出与检验要点 |
| --- | --- | --- |
| `pcdat` | Si VASP `PCDAT` 文件 | 恢复径向分布函数 $g(r)$，检查头信息与箱宽 |
| `hydrogen_bonds` | 液态水含氢轨迹 | 供体–受体距离与角度双重判据下的间歇相关 |
| `trajectory_quality` | Si `OSZICAR` 日志 | 温度均值/方差与能量分块漂移体检 |
| `transport_pool` | 两条独立 $\alpha$-AgI 轨迹 | 按有效时间原点数加权池化自/集体输运统计 |
| `arrhenius` | 液态 Ar 多温度扩散表 | $\ln D$ vs $1/T$ 线性拟合活化能 $E_a$ 与前因子 |

## pcdat · 从 Si 的 VASP 文件恢复径向分布

<!-- tutorial-calls:start 0:examples/md_pcdat_Si/task.json -->

读取器取 PCDAT 的第一个数据块，用文件头中的采样点数 $n$ 及距离换算参数重建径向网格。

$$
r_j=j\,\frac{\texttt{increment}}{\texttt{unit}},\qquad j=0,\ldots,n-1
$$ (eq-pcdat)

$j=0$ 对应零距离。文件已给出归一化后的 $g(r)$，读取时直接保留数据列。

**运行与参数**：操作：`md.pcdat`；输入：[task.json](../../examples/md_pcdat_Si/task.json)；完整四入口模板：`canvas --template md.pcdat`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_pcdat_Si
canvas --run task.json --result-file receipt.json
```

**输出**：先打开 `result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

**对照。** 检查 `examples/md_pcdat_Si/result.json` 的 256 个半径和 $g(r)$ 值。最高峰在 2.3046875 Å，$g(r)=3.851$。两列逐点与 VASPKIT 输出核对，容差为 $5.10\times10^{-8}$。比较其他数据块、元素对或平衡区间时，需先核对 PCDAT 的实际输出设置。

<!-- practice-figure:pcdat -->

<!-- tutorial-calls:end -->

**准备。** `examples/md_pcdat_Si/` 包含归档的 Si `PCDAT` 和 VASPKIT 726 导出的 `reference.dat`。CANVAS 读取第一个 RDF 数据块，并用头部单位将网格转为 Å。

(hydrogen_bonds-tutorial)=
## hydrogen_bonds · 液态水氢键的间歇相关

<!-- tutorial-calls:start 1:examples/md_hbond_H2O/task.json -->

用距离和角度判据为每个供体、氢和受体组合定义占据变量 $h$。间歇相关只要求两端成键。

$$
C_{\mathrm{int}}(k)=\frac{\sum_{p,t}h_p(t)h_p(t+k)}{\sum_{p,t}h_p(t)}
$$ (eq-hb)

分母只包含还有第 $t+k$ 帧的起点。连续相关还要求中间各帧成键，见式 {eq}`eq-continuous`。

**运行与参数**：操作：`md.hydrogen_bonds`；输入：[task.json](../../examples/md_hbond_H2O/task.json)；完整四入口模板：`canvas --template md.hydrogen_bonds`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_hbond_H2O
canvas --run task.json --result-file receipt.json
```

**输出**：先打开 `result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

**对照。** `result.json` 中零滞后有效起点为 478，20.00 fs 的相关为 0.82，100.00 fs 时为 0.80。0–2.00 ps 的 101 个相关值与 VASPKIT 729 参考在 $5.00\times10^{-12}$ 内一致，有效起点计数逐点相同。这里跟踪一个供体–氢组合，推广到氢键寿命需取多个分子和独立轨迹。

<!-- practice-figure:hbond -->

<!-- tutorial-calls:end -->

**准备。** `examples/md_hbond_H2O/` 取自 16 分子水的归档 AIMD 轨迹。原轨迹步长 1.00 fs，每隔 20 帧取一帧，保留 600 帧和原始原子顺序。跟踪供体 O1、氢 H17 与全部氧受体，排除供体自身。供受体距离阈值 3.50 Å，$\mathrm{D-H\cdots A}$ 夹角至少 150.00°。间歇相关允许同一配对断开后重新形成。

(trajectory_quality-tutorial)=
## trajectory_quality · Si 的 OSZICAR 温度和能量漂移

<!-- tutorial-calls:start 2:examples/md_quality_Si/task.json -->

比较等间隔时间序列时，先将离子步号换算成实际时间，再检查分块均值是否持续偏移。

$$
\bar X_b=\frac1{n_b}\sum_{t\in b}X(t)
$$ (eq-block-mean)

不同块之间的差异用于判断漂移；单个时间步的波动不能代替块间比较。

**运行与参数**：操作：`md.trajectory_quality`；输入：[task.json](../../examples/md_quality_Si/task.json)；本例的关键设置为 `timestep_fs = 3.0`。；完整四入口模板：`canvas --template md.trajectory_quality`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_quality_Si
canvas --run task.json --result-file receipt.json
```

**输出**：先打开 `result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

**对照。** 打开 `result.json` 的 `statistics`。平均温度 2027.93 K，五块均值的样本标准差 1002.58 K，MD 总能的线性漂移为 0.10 eV/ps。三项与 VASPKIT 720 归档一致。温度大幅波动说明先要检查平衡区间。分析漂移时使用 MD 总能一列，电子自由能一列应按其自身物理意义解释。

<!-- practice-figure:quality -->

<!-- tutorial-calls:end -->

**准备。** `examples/md_quality_Si/` 中的 `OSZICAR` 有 100 条真实 Si 轨迹离子步记录，间隔 3.00 fs。本例每 20 帧形成一个完整统计块。

(transport_pool-tutorial)=
## transport_pool · 两条独立 α-AgI 轨迹的池化

<!-- tutorial-calls:start 3:examples/md_pool_AgI/task.json -->

每段轨迹单独构造位移，按该滞后的有效起点数合并同一原子组的统计量。

$$
M(k)=\frac{\sum_s(T_s-k)_+ M_s(k)}{\sum_s(T_s-k)_+}
$$ (eq-pool)

长度不足的轨迹不参与该滞后。直接把独立轨迹首尾相接会产生不存在的跨段位移。

**运行与参数**：操作：`md.transport_pool`；输入：[task.json](../../examples/md_pool_AgI/task.json)；本例的关键设置为 `temperature_k = 650.0`。；完整四入口模板：`canvas --template md.transport_pool`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_pool_AgI
canvas --run task.json --result-file receipt.json
```

**输出**：先打开 `result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

**对照。** 总体时间原点数为 $602-2k$，其中 $k$ 为滞后帧数。逐个滞后计算两条轨迹的位移与电流内积，再以有效时间原点数加权。Einstein 拟合窗为 0.25–0.90 ps，Green–Kubo 取 0.30–0.90 ps 的积分均值。

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 估计量 (S/m) | CANVAS 池化 | 直接积算 |
| --- | ---: | ---: |
| Nernst–Einstein | 321.53 | 321.53 |
| 集体 Einstein | 350.78 | 350.78 |
| Green–Kubo | 334.05 | 334.05 |

两条轨迹的集体 Einstein 值分别为 194.30 和 507.25 S/m。两条重复不足以给出本接口的跨重复 jackknife 标准误，增加重复数和轨迹长度后再解释材料电导率。

<!-- practice-figure:pool -->

<!-- tutorial-calls:end -->

**准备。** `examples/md_pool_AgI/` 附有两条 WSL2 NVT 轨迹。二者均以 16 原子 α-AgI 为初态，在 650.00 K 下以 5.00 fs 积分。种子为 29541 和 29542，各保存 301 帧，间隔 10.00 fs。原轨迹复算见[算例说明](../../examples/md_pool_AgI/README.md)。分析采用 $\mathrm{Ag}^{+}$、$\mathrm{I}^{-}$ 的名义电荷。

(arrhenius-tutorial)=
## arrhenius · 液态 Ar 的多温度扩散

<!-- tutorial-calls:start 4:examples/md_arrhenius_Ar/task.json -->

对各温度下同单位的正扩散系数取自然对数，以绝对温度的倒数为横轴拟合。

$$
\ln D=\ln D_0-\frac{E_a}{k_B}\frac1T
$$ (eq-arrhenius)

斜率乘以 $-k_B$ 给出表观活化能。若不同温度采用了不同扩散机制，单一直线会掩盖这种变化。

**运行与参数**：操作：`md.arrhenius`；输入：[task.json](../../examples/md_arrhenius_Ar/task.json)；完整四入口模板：`canvas --template md.arrhenius`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_arrhenius_Ar
canvas --run task.json --result-file receipt.json
```

**输出**：先打开 `result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

**准备。** `examples/md_arrhenius_Ar/` 附有四个温度点的 MD 输入，以及从 WSL2 轨迹提取的扩散表。每个算例采用 108 原子等体积 LJ Ar，温度为 100、115、130、145.00 K，步长 5.00 fs，平衡 20.00 ps，采样 60.00 ps。轨迹每 50.00 fs 保存一次。用 4–16.00 ps 的 MSD 线性斜率和三维 Einstein 关系计算 $D$。

要从头生成表，分别在算例的四个温度目录执行 `canvas --run task.json`，再从项目根目录运行 `python examples/md_arrhenius_Ar/collect_diffusion.py`。脚本生成 `diffusion.dat` 后，重新运行上面的拟合命令。

```{tabularcolumns} \X{32}{100}\X{68}{100}
```

| 温度 (K) | $D$ (cm²/s) |
| ---: | ---: |
| 100 | $2.40\times10^{-5}$ |
| 115 | $3.09\times10^{-5}$ |
| 130 | $3.31\times10^{-5}$ |
| 145 | $3.25\times10^{-5}$ |

**对照。** 逐滞后直接计算 MSD，再对 $\ln D$ 和 $1/T$ 作独立线性回归，得到同样的表观活化能 0.01 eV，$R^2=0.82$。145.00 K 下两个子窗口的 $D$ 分别为 $3.52\times10^{-5}$ 与 $2.99\times10^{-5}$ cm²/s，说明本次拟合仍受时间窗和统计波动影响。该值可复现这批短轨迹的温度拟合。

<!-- practice-figure:arrhenius -->

<!-- tutorial-calls:end -->

## 常见问题排查

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 直接改法 |
| --- | --- | --- |
| `hydrogen_bonds` 几乎检不出任何氢键 | 轨迹缺少显式 H 原子，或供体–受体截断/角度过严 | 确认含 H 且 PBC 解卷正确，按常规水体系设 `D–A ~ 3.5 Å`、`angle >= 150°` 复查 |
| `trajectory_quality` 分块均值波动很大 | 切块过小导致相邻块仍强烈自相关 | 增大块长度或先确认前段热化区已切除 |
| `transport_pool` 混入不同温度轨迹出错/失真 | 把不同条件的数据误放进了同一个池 | 只池化温度、体积、势模型完全一致的独立副本 |

## 练习题

1. **分块平均为何比直接求标准差更诚实**\
   在 `trajectory_quality` 中，如果把 1000 帧高度相关的 MD 能量分成 10 块求块均值标准误，与直接算逐帧标准差除以 $\sqrt{1000}$ 相比，哪个更可靠？

   *验收思路*：MD 相邻帧高度相关，独立样本数远小于 1000；块平均通过拉开时间间隔削弱相关性，给出的误差棒更接近真实统计不确定度。

2. **核查氢键双重几何判据**\
   解释为什么 `hydrogen_bonds` 必须同时限制“供体–受体距离”和“供体–氢–受体键角”，只看距离会漏掉什么？

   *验收思路*：两个水分子靠得很近但 H 指向背离方向时并不构成氢键；只用距离会把非成键近邻误计入氢键网络，虚增寿命与数目。

3. **比较 `transport_pool` 等长与不等长加权**\
   当池化一条 `10 ps` 与一条 `30 ps` 的独立轨迹时，为什么按有效时间原点数加权比简单算术平均更合理？

   *验收思路*：更长轨迹拥有更多独立延迟采样，方差更低；等权平均会让噪声大的短轨迹拉偏估计值。

4. **检查 Arrhenius 线性区外推风险**\
   用液态 Ar 的高温扩散数据拟合得到活化能 $E_a$ 后，能否直接外推预测远低于熔点的固态 Ar 扩散系数？

   *验收思路*：不能；跨过固液相变后扩散机制从连续流体碰撞变为晶格空位/间隙跳跃，活化能发生阶跃变化。

## 参考文献

1. D. Frenkel and B. Smit, *Understanding Molecular Simulation: From Algorithms to Applications*, 2nd ed. (Academic Press, 2002).
2. A. Luzar and D. Chandler, "Hydrogen-bond kinetics in liquid water," *Nature* **379**, 55–57 (1996).
