# 材料性质进阶实算

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`) · [四入口统一指南](entry_points.md)

本章系统梳理 13 项进阶材料性质与数值诊断专题（Tier 2 · **Option B 高密度实操标准**），覆盖自由能、相平衡凸包、点缺陷与晶界、表面/界面/断裂、电池电压、多参数联合收敛、势导数核验与候选数据库检索。为了让读者把精力花在**物理建模与误差诊断**而非翻越几十页重复的样板 JSON，本章折叠了重复的四入口长配置与 480 行原始数组（需要 INI / CLI / JSON / Python 完整模板时统一运行 `canvas --template <task>` 或查阅 [entry_points.md](entry_points.md)），把篇幅集中留给每项任务的**物理直觉与核心方程、核对 `schema.py` 的关键参数对照表、手算体检、读图拆解与具体故障排错**。

从 CANVAS 项目根目录出发，进入各节指定的 `examples/` 子目录即可直接运行；做参数扫描或收敛对比时，请先复制到独立工作目录以保留原算例。Al 与 Cu–Ni 算例自带公开 EAM 势表，来源为 [LAMMPS Al 势表](https://github.com/lammps/lammps/blob/stable_29Aug2024/potentials/Al_zhou.eam.alloy) 与 [LAMMPS Cu–Ni 势表](https://github.com/lammps/lammps/blob/stable_29Aug2024/potentials/CuNi.eam.alloy)；归档输入与输出哈希清单见 manifest.json (本地归档 `benchmark/documentation/tutorials/extended-real-runs/manifest.json`)。

## 13 项进阶性质任务总选型表

```{tabularcolumns} \X{18}{100}\X{22}{100}\X{32}{100}\X{28}{100}
```

| 任务名 | 参考体系 | 核心回答的物理问题 | 主要输出文件 |
| --- | --- | --- | --- |
| `atomistic` | fcc Ar（4 原子） | 谐参考态到真实势的绝对自由能 | `result_atomistic.json` |
| `free_energy` | Ar 双窗口（30.00 K） | 带偏置采样重建平均力势（PMF） | `ar_free_energy.json` |
| `phase` | Cu–Au 二元有序相 | 形成焓、凸包距离与两相杠杆分解 | `cuau_phase.json` |
| `defect` | fcc Al（32 原子） | 双空位形成能、结合能与弹性偶极 | `result_defects.json` |
| `local_structure` | Cu Σ5 晶界（160 原子） | 自适应 CNA 分类与局域 Green–Lagrange 应变 | `result_local_structure.json` |
| `surface` | fcc Al 低指数晶面 | 对称板层表面能与 Wulff 平衡形貌 | `result_surface.json` |
| `interface` | Cu/Ni 定向板层 | 层间黏附功与面内平移堆垛能垒 | `result_interface.json` |
| `fracture` | Cu(001) 刚性开裂 | 解理功、UBER 拟合与峰值牵引应力 | `result_fracture.json` |
| `segregation` | Ni @ Cu Σ5 晶界 | 溶质相对体相参考位点的偏析能谱 | `result_segregation.json` |
| `battery` | FePO4/LiFePO4 | 嵌锂平均电压、比容量与体积膨胀 | `fepo4_battery.json` |
| `convergence` | fcc Ar（LJ SOEC） | 多参数联合收敛尾部与 FP32/FP64 配对 | `sample_convergence.json` |
| `validation` | fcc Ar（LJ） | 有限差分力/应力核对与 NVE 二阶收敛 | `out/validation_summary.json` |
| `database` | Al–Cu 搜索库 | 按模型/成分检索历史候选与哈希 | `records_database.json` |

---

(atomistic-tutorial)=
## atomistic · 固体 Ar 的热力学积分

<!-- tutorial-calls:start 0:examples/atomistic_Ar/task.json -->

### 物理直觉与核心方程

静态晶格能 $E_0$ 只回答 0.00 K 下谁更稳；要比较两个晶型在有限温度 $T$ 下的相对稳定性，必须拿到包含热振动与非谐效应的**绝对 Helmholtz 自由能** $F(V, T)$。直接通过单条 MD 轨迹算配分函数几乎不可能，**热力学积分**（TI / Frenkel–Ladd 路径）的巧思是搭一座可逆的桥：一端是自由能有解析解的 Einstein 独立谐振子晶格（弹簧刚度 $k_s$），另一端是真实的原子间势 $U_{\rm target}$。

沿线性耦合参数 $\lambda \in [0, 1]$ 定义混合势能 $U_\lambda = (1-\lambda) U_{\rm ref} + \lambda U_{\rm target}$，求导后恰好得到同一构型上两套势的能量差：

$$
\frac{\partial U_\lambda}{\partial\lambda}=U_{\mathrm{target}}-U_{\mathrm{ref}}
$$ (eq-ti-diff)

分别在各耦合点 $\lambda_k$ 处做独立平衡与正则采样，得到系综平均 $\langle U_{\rm target} - U_{\rm ref}\rangle_{\lambda_k}$ 后，按式 {eq}`eq-ti-grid` 做数值积分得到 $\Delta F$。报告**绝对自由能**时，必须同时加回谐参考晶格的解析自由能 $F_{\rm Ein}$ 以及消除晶胞整体质心漂移的锚定修正项（`anchor_correction`）。

### 关键参数与模式对照（核对 `src/atomistic/schema.py`）

```{tabularcolumns} \X{25}{100}\X{18}{100}\X{19}{100}\X{38}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `method` | `""`（必填） | `"ti"` | 还支持 `umbrella`、`metadynamics`、`well_tempered`、`abf`、`fep`、`bar`、`mbar`、`pimd` 等 |
| `spring_ev_a2` | `0.0` | `0.35` | Einstein 弹簧刚度（eV/Å²）；过软易碰撞漂移，过硬导致 $\lambda \to 0$ 处被积函数陡峭 |
| `lambda_grid` | `[]` | `[0.0, 0.5, 1.0]` | 严格递增的耦合网格；正式研究常加密到 9–17 点或用 Gauss–Legendre 节点 |
| `equilibration_steps` | `1000` | `40` | 每个 $\lambda$ 窗口丢弃的前期热化步数（本例仅为短演示） |
| `sampling_steps` | `5000` | `60` | 每个 $\lambda$ 窗口的生产采样步数 |
| `window_workers` / `window_cache` | `1` / `false` | 默认 | 并行跑独立耦合窗口，以及断点复用已完成的窗口 |

### 运行命令

完整配置见 [task.json](../../examples/atomistic_Ar/task.json)（4 原子 fcc Ar、`temperature_k = 5.0`、`timestep_fs = 2.0`、`lj_cutoff = 5.5` Å）。需要 INI / CLI / Python 模板时运行 `canvas --template atomistic`。

```bash
cd examples/atomistic_Ar
canvas --run task.json --result-file receipt.json
```

### 输出解读、手算体检与读图要点

打开 `result_atomistic.json` 后按三步核查：
1. **检查被积函数单调性与端点量级**：在 5.00 K 下，本例只取 $\lambda = 0.00, 0.50, 1.00$ 三个点，各自平衡 40 步并采样 60 步。用梯形法则对平均导数做面积积分得到 `delta_f_ev = -0.20 eV/晶胞`（折合 `-0.05 eV/atom`）。
2. **核对绝对自由能闭环**：将参考态谐自由能与锚定修正（钉住一个原子消除整体平动零模）加回后，总 Helmholtz 自由能为 **`-0.19 eV/晶胞`**。比较不同超胞尺寸 $N$ 时，务必按原子数归一化，因为锚定修正是 $O(\ln N / N)$ 的有限尺寸项。
3. **读图要点**：下图展示了固体 Ar 在 3 个实际耦合点上的采样数值。观察 $\lambda$ 从 0.00 走到 1.00 时 $\langle\partial U_\lambda/\partial\lambda\rangle$ 的变化幅度——如果两端斜率陡峭、而你只用了 3 个等距节点，梯形积分必然引入明显的离散误差。

<!-- tutorial-calls:end -->

<!-- practice-figure:atomistic -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| 改变 `spring_ev_a2` 后最终绝对自由能大幅漂移 | $\lambda$ 网格太稀或各窗口未充分平衡，导致正反路径不可逆 | 加密 $\lambda$ 网格（尤其 $\lambda < 0.2$ 区间），并把弹簧刚度调至与目标晶体均方位移匹配（$k_s \approx 3 k_{\rm B}T/\langle u^2\rangle$） |
| 高温下 $\lambda = 0.00$ 附近原子飞散或能量突变 | `timestep_fs` 相对弹簧本征频率过大 | 减小时间步长，或确认 Langevin 阻尼 `friction_per_fs`（默认 `0.01`）足够抑制数值共振 |
| 多晶型自由能差符号随种子翻转 | `sampling_steps = 60` 的统计噪声远大于相变自由能差（常为数 meV/atom） | 延长采样至数千步并开启 `bootstrap_replicates` 估计块平均误差棒 |

(free_energy-tutorial)=
## free_energy · Ar 双窗口伞形采样的 PMF

<!-- tutorial-calls:start 1:examples/free_energy_Ar/task.json -->

### 物理直觉与核心方程

无偏 MD 在势垒 $\Delta F^\ddagger \gg k_{\rm B}T$ 的体系里会把几乎全部时间耗在能量谷底，根本采不到过渡区。**伞形采样**（Umbrella Sampling）沿着选定的集体变量 $s$（如键长、配位数或扭转角）布设一系列谐振势偏置窗（中心 $s_j$、刚度 $k_j$），强行把系统“托举”进高能区：

$$
W_j(s)=\tfrac12 k_j(s-s_j)^2
$$ (eq-umbrella)

采样结束后，再把所有帧在每个窗口下的偏置能代入多态 Bennett 接受率方法（式 {eq}`eq-mbar`，MBAR / 重加权），扣除人工偏置、还原无偏概率密度 $p(s)$，即得平均力势（PMF）：

$$
F(s)=-k_BT\ln p(s)+C
$$ (eq-pmf)

零点常数 $C$ 可以任意平移（本程序默认将最低有限自由能箱置零），不影响势垒差。记住：对于**完全没有任何样本落入的空箱**，$p(s)=0$ 意味着 $\ln p(s)$ 发散，因此绝不能把空箱当作零自由能强行画进曲线。

### 关键参数与模式对照（核对 `src/free_energy/schema.py`）

```{tabularcolumns} \X{25}{100}\X{18}{100}\X{19}{100}\X{38}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `estimator` | `""`（必填） | `"umbrella"` | 另支持 `wham`、`mbar`、`bar`、`fep`、`ti`、`frenkel_ladd`、`metadynamics` |
| `temperature_k` | `0.0` | `30.0` | 所有偏置窗口必须共享同一温度（K） |
| `wham_measure` | `"coordinate"` | 默认 | 径向/立体角坐标需切至 `radial_2d`、`radial_3d` 或 `angle`，避免漏计雅可比熵项 |
| `bin_edges` | `[]` | `[0.0, 3.68, ..., 10.0]` | 严格递增且必须覆盖全部观测样本的分箱边界 |
| `block_size` / `bootstrap_replicates` | `1` / `0` | 默认 | 针对时间相关 MD 样本做分块自助法误差估计 |

### 运行命令

本例含 30.00 K 下两个真实采样窗口（偏置中心 `3.72 Å` 与 `3.86 Å`，刚度均为 `0.25 eV/Å²`，每窗 240 个距离样本；原始采样脚本见 `examples/atomistic/umbrella/task.in`）。完整文件见 [task.json](../../examples/free_energy_Ar/task.json) 与 [task.tutorial.in](../../examples/free_energy_Ar/task.tutorial.in)；其他入口运行 `canvas --template free_energy`。

```bash
cd examples/free_energy_Ar
canvas --run task.json --result-file receipt.json
```

### 输出解读、手算体检与读图要点

打开 `ar_free_energy.json` 后逐项核查：
1. **归一化与重叠诊断**：先确认全部有限分箱的重加权概率之和严格等于 `1.00`，再查看 `overlap_gap`。若重叠不足，自由能偏移会剧烈震荡。
2. **窗口偏移与有效样本数**：本次重加权得到两窗口自由能偏移 **`-2.09 meV`**（与独立求解两态 MBAR 标量方程吻合），但 480 个原始样本因时间自相关，折算后的**有效独立样本数约 `190`**——这就是为什么不能盲目按 $1/\sqrt{480}$ 低估误差棒。
3. **读图要点**：下图以离散散点画出每个距离箱对应的 PMF 取值（不强行连线掩盖分箱宽度）。检查两侧边缘箱是否因为样本稀疏而出现明显抖动，重点只信任窗口高度重叠的中间区间。

<!-- tutorial-calls:end -->

<!-- practice-figure:free_energy -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| 报错 `bin_edges` 未覆盖样本或自由能出现 `null` | 某帧距离越过首尾边界，或某个中间箱零计数 | 扩大 `bin_edges` 首尾范围；中间缺样时补加过渡偏置窗 |
| PMF 曲线在两窗交界处出现锯齿或台阶 | 谐偏置刚度太硬导致两窗分布像“两座孤岛”几乎不重叠 | 加密窗口间距或适度降低刚度 $k_j$，直到相邻直方图重叠面积充足 |
| 将三维原子间距离 $r$ 直接当作一维坐标 | 忽略了球壳体积元 $4\pi r^2$ 导致的熵贡献 | 切换到 `wham_measure = "radial_3d"` 或手动加上 $2 k_{\rm B}T \ln r$ 校正 |

(phase-tutorial)=
## phase · Cu–Au 形成焓与凸包

<!-- tutorial-calls:start 2:examples/phase_CuAu/task.json -->

### 物理直觉与核心方程

发现一个新有序化合物算出来形成焓是负值，**并不**意味着它在实验上能稳定合成——它还必须战胜所有竞争相的机械混合物！二元合金的热力学判据是**下凸包（lower convex hull）**。以相同计算条件下（同泛函、同截断、同 k 点密度、同压）的纯端元每原子能量 $e_A, e_B$ 为基准，形成焓定义为：

$$
\Delta e(x)=e(x)-(1-x)e_A-xe_B
$$ (eq-formation-mix)

连接两个相邻稳定相 $(x_1, e(x_1))$ 与 $(x_2, e(x_2))$ 的直线代表两相机械混合物的能量（tie-line）：

$$
e_{\mathrm{tie}}(x)=\frac{(x_2-x)e(x_1)+(x-x_1)e(x_2)}{x_2-x_1}
$$ (eq-tie)

推广到任意多元体系：设候选相 $s$ 的原子分数向量为 $\mathbf x_s$（各分量之和为 1）、每原子 Gibbs 自由能（0.00 K 静态计算用每原子能量 $e_s$ 或焓 $h_s$）为 $g_s$，给定总组分 $\mathbf x$ 时的平衡自由能是线性规划极小值：

$$
g_{\rm eq}(\mathbf x)=\min_{\substack{w_s\geq0\\\sum_s w_s\mathbf x_s=\mathbf x}}\ \sum_s w_s g_s
$$ (eq-phase-composition-hull)

对连续二元固溶体模型，两相平衡的切点 $x_a, x_b$ 由公切线方程决定：

$$
g'(x_a)=g'(x_b)=\frac{g(x_b)-g(x_a)}{x_b-x_a}.
$$ (eq-phase-common-tangent)

平衡两相的原子比例由杠杆定则给出（$w_b$ 为富溶质相份额）：

$$
w_b=\frac{x-x_a}{x_b-x_a},\qquad w_a=1-w_b
$$ (eq-phase-lever)

注意区分两相分解（binodal）与单相自发失稳（spinodal）：后者由二阶导数 $g''(x) < 0$ 判定，见式 {eq}`eq-spinodal`。

### 关键参数与模式对照（核对 `src/phase/schema.py`）

```{tabularcolumns} \X{25}{100}\X{18}{100}\X{19}{100}\X{38}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `phases` | `[]` | 5 个 DFT 相 | 每项包含 `name`、`composition`、`energy_ev` 及可选 `volume_a3` |
| `pressure_gpa` | `0.0` | `0.0` | 统一外压（GPa），非零时按焓 $H = E + PV$ 构建凸包 |
| `pressure_grid_gpa` | `[]` | 未设 | 固定体积近似下的多压力凸包扫描列表 |
| `metastable_limit_ev_atom` | `0.05` | 默认 | 输出“亚稳候选短名单”的最大高于凸包距离（eV/atom） |
| `solution_ev_atom` | `[]` | 未设 | 规则/亚规则二元固溶体交互参数 `[L0]` 或 `[L0, L1]` |
| `thermal_phases` / `temperatures_k` | `[]` | 未设 | 传入各相 $F(T, V)$ 矩阵，构建有限温度相图 |

### 运行命令

输入包含归档的 5 个 DFT 总能（Cu、Au、Cu₃Au、CuAu、CuAu₃，0.00 GPa），详见 [task.json](../../examples/phase_CuAu/task.json) 与 [task.tutorial.in](../../examples/phase_CuAu/task.tutorial.in)；其他入口模板运行 `canvas --template phase`。

```bash
cd examples/phase_CuAu
canvas --run task.json --result-file receipt.json
```

### 输出解读、手算体检与读图要点

打开 `cuau_phase.json` 后做一次心算复核：
1. **端元与 CuAu（$x_{\rm Au} = 0.50$）**：纯 Cu 单原子能 `-14.91 / 4 = -3.73 eV`，纯 Au 为 `-12.89 / 4 = -3.22 eV`，二者等比平均 `-3.48 eV`；CuAu 实际为 `-14.13 / 4 = -3.53 eV`，差值精确等于 **`-57.06 meV/atom`**。
2. **CuAu₃（$x_{\rm Au} = 0.75$）的“假稳定”预警**：它自身形成焓为 **`-25.74 meV/atom`**（相对纯金属是放热的），但在凸包连线上 CuAu（`-57.06`）与纯 Au（`0.00`）的等比混合可达 `-28.53 meV/atom`，因此 CuAu₃ 高出凸包 **`+2.79 meV/atom`**——在 0.00 K 静态下倾向于分解为 CuAu + Au。
3. **读图要点**：下图中实线折线即为 0.00 GPa 下凸包。紧贴折线顶点的相（Cu、Cu₃Au、CuAu、Au）处于凸包上（`hull_distance = 0.00`）；位于折线**上方**的 CuAu₃ 与折线之间的竖直距离，正是它的分解驱动力。

<!-- practice-figure:phase -->

<!-- tutorial-calls:end -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| 形成焓正负颠倒或整体偏出数 eV/atom | 某一个相的总能按不同晶胞/不同 DFT 泛函或不同势表算得 | 强制检查全部 `phases` 的能量参考基准与单位（每胞 vs 每原子） |
| 施加非零 `pressure_gpa` 时结果与 0.00 GPa 完全相同 | 输入条目的 `phases` 缺少 `volume_a3` 字段 | 为所有相补齐对应压力或平衡晶胞体积后再建高压焓凸包 |
| 算出的“稳定相”与实验相图矛盾 | 遗漏了关键竞争有序相，或忽略了高温构型熵与振动自由能 | 结合 `crystor` 补齐竞争结构，再传入 `thermal_phases` 算有限温相图 |

(defect-tutorial)=
## defect · fcc Al 最近邻双空位

<!-- tutorial-calls:start 3:examples/defect_Al/task.json -->

### 物理直觉与核心方程

点缺陷是决定金属蠕变、扩散与半导体掺杂的关键载体。计算缺陷形成能的第一条铁律是**严格配平原子储库**：设 $\Delta N_s$ 为“缺陷超胞减完美超胞”的元素 $s$ 原子数变化（挖走空位时 $\Delta N_s < 0$，插入间隙原子时 $\Delta N_s > 0$），中性缺陷形成能写为：

$$
E_f=E_{\mathrm{def}}-E_{\mathrm{host}}-\sum_s\Delta N_s\mu_s
$$ (eq-defect)

除了能量，点缺陷还会引起周围晶格畸变并产生弹性长程场。在固定晶胞体积 $V$ 且张应力为正的约定下，弹性偶极张量为：

$$
P=-V\,\operatorname{sym}\!\left(\sigma_{\rm def}-\sigma_{\rm host}\right).
$$ (eq-defect-dipole)

当应力用 eV/Å³ 计，偶极单位为 eV。把它与体相四阶弹性柔度 $S_{iikl}$ 收缩即得弛豫体积（若由 6×6 的 GPa 刚度矩阵求逆，须按工程剪切约定还原四阶柔度并乘 eV/Å³ 与 GPa 的换算因子），再扣除与储库交换的原子体积 $\Omega_s$ 得到形成体积：

$$
\Omega_{\rm rel}=\sum_{i,k,l}S_{iikl}P_{kl}
$$ (eq-defect-relax-volume)

$$
\Omega_{\rm f}=\Omega_{\rm rel}-\sum_s\Delta N_s\Omega_s
$$ (eq-defect-formation-volume)

若进一步传入振动自由能差 $\Delta F_{\rm vib}$ 与额外熵项 $\Delta S_{\rm add}$，有限温形成自由能与每位点稀释平衡浓度（无量纲，要求 $G_{\rm f} > 0$、$T > 0$ 且忽略缺陷间相互作用）为：

$$
G_{\rm f}=E_{\rm f}+\Delta F_{\rm vib}-T\Delta S_{\rm add}
$$ (eq-defect-formation-free)

$$
c_{\rm dilute}=\exp[-G_{\rm f}/(k_BT)]
$$ (eq-defect-dilute)

空位迁移的正反势垒按式 {eq}`eq-vac-rate` 转换为有向跃迁速率。对周期跳跃网络，设整数跨胞平移为 $s_{ab}$、遍历树累计位移为 $L_a$，环路缠绕向量为：

$$
\Delta L_{ab}=L_a+s_{ab}-L_b
$$ (eq-defect-winding)

这些整数向量的线性秩给出该连通分量能够周期贯通的独立扩散维度（0D 局部往返、1D 管道、2D 层内或 3D 体相）。

### 关键参数与模式对照（核对 `src/defect/schema.py`）

```{tabularcolumns} \X{25}{100}\X{18}{100}\X{19}{100}\X{38}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `defect_type` | `"vacancy"` | `"divacancy"` | 共 10 种：`vacancy`、`interstitial`、`substitution`、`antisite`、`divacancy`、`cluster`、`frenkel`、`schottky`、`dumbbell`、`migration` |
| `supercell` | `[1, 1, 1]` | `[2, 2, 2]` | 扩胞倍数；2×2×2 常规 fcc 胞含 32 原子 |
| `force_tol` | `0.001` | `0.0001` | 固定晶胞下局部原子弛豫的力收敛判据（eV/Å） |
| `pair_cutoff` | `0.0` | 默认 | `0.0` 自动选取最近邻双空位对（Å） |
| `chemical_potentials` | `""` | 默认（单质） | 多元化合物必填，格式如 `"Al=-3.36,O=-4.95"`（eV/atom） |
| `stiffness_file` | `""` | 未设 | 传入体相 SOEC（GPa）以自动计算弛豫体积与形成体积 |
| `kmc_steps` / `attempt_frequency_thz` | `0` / `0.0` | 默认 | 开启单空位迁移 KMC 模拟与速率估算 |

### 运行命令

完整配置见 [task.json](../../examples/defect_Al/task.json)（使用 `Al_zhou.eam.alloy`）；其他入口模板运行 `canvas --template defect`。

```bash
cd examples/defect_Al
canvas --run task.json --result-file receipt.json
```

### 输出解读与手算体检

打开 `result_defects.json`，先核对双空位最近邻间距为 **`2.89 Å`**（与 fcc Al 晶格常数 $a/\sqrt{2}$ 一致），再按**正值代表吸引结合**的约定验算结合能 $E_b = 2 E_f(1V) - E_f(2V)$：

```{tabularcolumns} \X{40}{100}\X{30}{100}\X{30}{100}
```

| 物理量 | CANVAS 结果 | LAMMPS 参考 |
| --- | ---: | ---: |
| 双空位形成能（eV） | 1.47 | 1.47 |
| 双空位结合能（eV） | 0.01 | 0.01 |

**量级敏感性提醒**：结合能仅约 **`10.00 meV`**（低于室温热能 $k_{\rm B}T \approx 25.85$ meV），远小于单空位形成能本身。判断两个空位是“倾向成对”还是“彼此排斥”时，对超胞大小与力收敛阈值极其敏感。

<!-- tutorial-calls:end -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| 32 原子超胞算出的结合能随构型微调反号 | 小超胞内双空位周期镜像间距太短，弹性相互作用互相叠加 | 将 `supercell` 扩大到 `3×3×3`（108 原子）或 `4×4×4`（256 原子）做收敛曲线 |
| 多元晶体算出的空位形成能异常偏负 | 漏填 `chemical_potentials` 或取错了富金属/富非金属化学势边界 | 显式传入与相图边界一致的元素化学势字典 |
| `defect_type = "dumbbell"` 弛豫塌缩回原位 | 初始 `split_distance`（默认 `1.5` Å）太小或方向不对称 | 按实际晶体对称性调整 `dumbbell_axis` 与 `split_distance` |

(local_structure-tutorial)=
## local_structure · Cu Σ5 晶界的局域应变

<!-- tutorial-calls:start 4:examples/local_structure_Cu/task.json -->

### 物理直觉与核心方程

多晶材料发生塑性变形或晶界迁移时，全局应力–应变曲线只是几千个原子的平均结果；真正发生重排的往往只占晶界核心或位错线附近的少数原子层。**自适应公共近邻分析**（a-CNA）无需手动试凑固定截断半径，直接考察相连原子对 $(i, j)$ 共享的邻居集合，并根据拓扑连接特征给每个位点贴上晶体类型标签（`FCC`/`BCC`/`HCP`/`Other`）：

$$
\mathcal C_{ij}=\mathcal N_i\cap\mathcal N_j
$$ (eq-common)

各拓扑类型的原子分数定义为：

$$
f_\alpha=\frac{N_\alpha}{N}
$$ (eq-local-fraction)

如果同时提供变形前的参考构型（`reference_structure`），程序会为每个原子在局域邻域内做最小二乘仿射变形梯度拟合 $\mathbf F_i$，进而提取 **Green–Lagrange 有限应变张量** $\mathbf E = \frac{1}{2}(\mathbf F^\mathsf{T}\mathbf F - \mathbf I)$ 以及衡量原子是否发生局部滑移/非仿射重排的残差 $D^2_{\min}$。

### 关键参数与模式对照（核对 `src/local_structure/schema.py`）

```{tabularcolumns} \X{26}{100}\X{16}{100}\X{18}{100}\X{40}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `adaptive_cna` | `true` | `true` | 自动按局部密度缩放键长阈值；比固定半径更能容忍热涨落 |
| `neighbor_cutoff` | `4.0` | `3.2` | 局域搜索截断半径（Å），须包住第一近邻壳层 |
| `neighbor_count` | `12` | `12` | 键取向序参量与中心对称参数所用的最近邻数（fcc 取 12） |
| `reference_structure` | `None` | `"reference.vasp"` | 开启原子级应变与 $D^2_{\min}$ 拟合的参考构型（原子顺序须对齐） |
| `calculate_ptm` / `calculate_dxa` | `false` | `false` | 需 OVITO 环境；分别用于多面体模板匹配与位错线提取 |
| `calculate_grains` / `min_grain_size` | `false` / `100` | `false` / `20` | 基于 PTM 取向分割晶粒，过滤少于阈值的碎片 |

### 运行命令

完整配置见 [task.json](../../examples/local_structure_Cu/task.json)（160 原子 Cu Σ5 晶界，保持原子顺序沿第 3 晶格矢量均匀拉伸 1.00%）；其他入口模板运行 `canvas --template local_structure`。

```bash
cd examples/local_structure_Cu
canvas --run task.json --result-file receipt.json
```

### 输出解读与手算体检

打开 `result_local_structure.json` 后按三项核对：
1. **拓扑分类占比**：160 个原子中精确分为 **`120` 个 `FCC`（75.00%）** 与 **`40` 个 `Other`（25.00%）**，对应完美晶粒区与 Σ5 晶界核心层；拟合失败数为 `0`。
2. **解析应变心算**：对沿 $z$ 方向均匀拉伸 `1.00%`（伸长比 `1.01`）的变形梯度，理论 Green–Lagrange 应变为：

   $$
   E_{zz}=\frac{1.01^2-1}{2}\approx0.01
   $$ (eq-local-strain)

   160 个位点的法向应变均落在 `0.01`（精确值 `0.01005`）处，非仿射残差 $D^2_{\min}$ 处于机器零量级——证明当前变形是纯粹的均匀仿射拉伸，未发生晶界滑移。

<!-- tutorial-calls:end -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| 某些位点 `D2min` 暴涨且应变张量毫无规律 | `POSCAR` 与 `reference.vasp` 的原子顺序被打乱，或发生了跨周期边界未解卷 | 核对两帧原子索引严格一一对应，并检查跨胞最小镜像处理 |
| 把 `Other` 原子数误报为“缺陷/晶粒数量” | 表面原子、晶界层与高温热涨落原子都会落入 `Other` | 晶粒分割请开启 `calculate_grains = true` 与 PTM 取向聚类 |
| 含高温 MD 轨迹时大量晶粒内原子变成 `Other` | 热振动幅度偏大，超出了 CNA 的拓扑容差 | 改用 `calculate_ptm = true`（调整 `ptm_rmsd_cutoff`，默认 `0.1`）或先做能量淬火 |

(surface-tutorial)=
## surface · fcc Al 低指数表面和 Wulff 形貌

<!-- tutorial-calls:start 5:examples/surface_Al/task.json -->

### 物理直觉与核心方程

纳米颗粒在热力学平衡时会长成什么形状？答案由各晶面表面能 $\gamma_{hkl}$ 的相对大小共同决定。计算单面表面能时，先切出**上下两面等价的对称板层（slab）**，在真空层两侧隔离周期镜像，扣除同等原子数的体相化学势 $\mu$ 后除以**两个表面**的总面积 $2A$：

$$
\gamma=\frac{E_{\mathrm{slab}}-N\mu}{2A}
$$ (eq-surface)

获得一组晶面家族的表面能后，**Wulff 构造**把每个晶面放置在距原点 $h_{hkl}$ 的位置，切出所有半空间的内包络多面体：

$$
h_{hkl}=\lambda\gamma_{hkl}
$$ (eq-wulff)

其中共同比例因子 $\lambda > 0$ 只缩放晶粒的整体尺寸，不影响最终的几何纵横比与各晶面的面积占比——表面能越低的晶面离中心越近，暴露面积就越大。

### 关键参数与模式对照（核对 `src/surface/schema.py`）

```{tabularcolumns} \X{25}{100}\X{18}{100}\X{19}{100}\X{38}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `surface_type` | `"energy"` | `"wulff"` | 共 7 种：`energy`、`stress`、`cleavage`、`exfoliation`、`binding`、`wulff`、`convergence` |
| `layers` | `12` | `12` | 板层原子面数；过薄会导致上下两表面弹性/电子耦合 |
| `vacuum` | `15.0` | `15.0`（默认） | 周期盒总真空厚度（Å）；极性或带偶极板层常需增至 20 Å 以上 |
| `symmetric_only` / `fixed_layers` | `false` / `0` | 默认 | **schema 互斥**：固定底面原子会破坏上下对称，不能与 `symmetric_only = true` 同用 |
| `max_miller_index` | `1` | `1`（默认） | Wulff 枚举的最大密勒指数绝对值（`1` 对应 `{100}`、`{110}`、`{111}`） |
| `layer_counts` / `vacuum_widths` | `[8,12,16]` / `[10,15,20]` | 默认 | 配合 `surface_type = "convergence"` 自动检验 `convergence_tol`（默认 `0.005` J/m²） |

### 运行命令

完整配置见 [task.json](../../examples/surface_Al/task.json)（`Al_zhou.eam.alloy`、`force_tol = 1e-05` eV/Å）；其他入口模板运行 `canvas --template surface`。

```bash
cd examples/surface_Al
canvas --run task.json --result-file receipt.json
```

### 输出解读、手算体检与读图要点

打开 `result_surface.json` 中的 `gamma_j_m2` 与 Wulff 面积比：

```{tabularcolumns} \X{28}{100}\X{36}{100}\X{36}{100}
```

| 晶面族 | 单面表面能（J/m²） | Wulff 面积占比 |
| --- | ---: | ---: |
| `{111}` | 0.83 | 55.90% |
| `{110}` | 0.95 | 10.41% |
| `{100}` | 0.86 | 33.69% |

1. **物理趋势核对**：fcc 金属中 `{111}` 密排面每个表面原子损失的最近邻键数最少（仅 3/12），因此表面能最低（`0.83 J/m²`）；`{110}` 最开放、断键最多，表面能最高（`0.95 J/m²`），恰好符合经典断键模型排序。
2. **面积守恒体检**：三个晶面占比相加 `55.90% + 10.41% + 33.69% = 100.00%`，形貌呈现典型的**截角八面体**特征。
3. **读图要点**：下图同时对比了三种晶面的表面能数值与独立 LAMMPS 同势同几何计算结果（条形/散点完全重合），直观体现从“单面能排序”到“Wulff 曝光面主导性”的对应关系。

<!-- tutorial-calls:end -->

<!-- practice-figure:surface -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| 报错不能同时设 `fixed_layers` 与 `symmetric_only` | 固定底层会打破上下两表面等价性 | 算绝对表面能请设 `fixed_layers = 0`；做吸附模拟需固定底层时关闭 `symmetric_only` |
| 增加板层厚度时表面能线性发散或剧烈抖动 | 扣除的体相化学势 $\mu$ 与板层使用了不同的势/截断/晶格常数 | 用同一套势与同一晶格先算体相每原子能量，避免经典的“Fiorentini–Methfessel 线性漂移” |
| 真实纳米颗粒出现高指数台阶面 | 默认 `max_miller_index = 1` 仅扫描了 3 个低指数面族 | 适当提高 `max_miller_index` 至 `2` 或 `3`，并提前跑 `convergence` 核实层厚 |

(interface-tutorial)=
## interface · Cu/Ni 的层间黏附

<!-- tutorial-calls:start 6:examples/interface_CuNi/task.json -->

### 物理直觉与核心方程

异质薄膜会不会从衬底上起皮脱落，核心判据是**理想黏附功** $W_{\rm ad}$——把两块紧密贴合的材料沿着界面可逆地拉开到彼此无相互作用时，单位界面面积上消耗的能量：

$$
W_{\mathrm{ad}}=\frac{E_A+E_B-E_{AB}}{n_{\mathrm{int}}A}
$$ (eq-adhesion)

这里 $n_{\rm int}$ 是超胞中实际包含的界面数（带真空层的单接触板层为 `1`；上下首尾相连、无真空层的双界面周期超胞为 `2`）。**符号约定**：$W_{\rm ad} > 0$ 表示接触状态能量更低、界面具有结合力；数值越大结合越牢。

### 关键参数与模式对照（核对 `src/interface/schema.py`）

```{tabularcolumns} \X{25}{100}\X{18}{100}\X{19}{100}\X{38}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `interface_type` | `"adhesion"` | `"adhesion"` | 可选 `adhesion`、`formation`、`grain_boundary`（晶界模式禁止传 `upper_structure`） |
| `upper_structure` | `""` | `"Ni.vasp"` | 上层晶体或板层文件（`adhesion`/`formation` 必填） |
| `gap` | `2.0` | `1.95` | 接触界面两外层原子面之间的初始法向间隙（Å） |
| `translation_grid` | `[1, 1]` | `[2, 2]` | 面内均匀刚性平移扫描网格（`[nx, ny]`），用于寻找低能堆垛 |
| `max_strain` / `max_area_multiple` | `0.04` / `25` | 默认 | 自动共格晶格匹配允许的最大主应变与扩胞面积倍数 |
| `relax_atoms` / `force_tol` | `false` / `0.001` | `false` | 固定面内堆垛时是否允许原子沿法向弛豫 |

### 运行命令

完整配置见 [task.json](../../examples/interface_CuNi/task.json)（`Cu.vasp` + `Ni.vasp`、`CuNi.eam.alloy`、固定间隙 `1.95 Å`）；其他入口模板运行 `canvas --template interface`。

```bash
cd examples/interface_CuNi
canvas --run task.json --result-file receipt.json
```

### 输出解读与手算体检

打开 `result_interface.json`，逐点检查 `shift`（分数平移）与 `value_j_m2`：
- **高对称零平移位 `[0.00, 0.00]`**：黏附功高达 **`5.01 J/m²`**（化学键合顺畅衔接）；
- **单方向半格矢平移位**：黏附功骤降至 **`1.16 J/m²`**——足足下降超过 75.00%！这是因为顶位对顶位（on-top）使界面原子正面对撞排斥，大幅抬高了界面总能 $E_{AB}$。

**面积归一检查**：把 `1 J/m²` 换算为常用单位 `0.0624 eV/Å²`；若直接用原始 `eV` 差除以界面面积 $A$（Å²）再乘 `16.02`，即可手工反验 `value_j_m2`。

<!-- tutorial-calls:end -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| `grain_boundary` 模式报错拒绝 `upper_structure` | 晶界模式要求上下两半晶粒源自同一输入晶体 | 清空 `upper_structure`，改用 `twist_angle` 与密勒指数构造晶界 |
| 黏附功偏低甚至混入了额外应变能 | 孤立参考板层 $E_A$、$E_B$ 释放了面内晶格失配应变 | 务必维持孤立板层与接触超胞**完全相同的面内晶胞尺寸** |
| 固定间隙 1.95 Å 无法反映真实平衡间距 | 刚性扫描没有让界面层法向弛豫 | 找到低能平移位后，开启 `relax_atoms = true` 或扫描 `gap` 曲线找极小值 |

(fracture-tutorial)=
## fracture · Cu(001) 的解理功和峰值牵引

<!-- tutorial-calls:start 7:examples/fracture_Cu/task.json -->

### 物理直觉与核心方程

黏附功只告诉我们“彻底拉开要花多少总能量”（面积）；而在工程断裂力学里，同样关键的是“**拉到哪一步抵抗力最大、最大能扛住多少 GPa**”（斜率峰值）。沿晶面法向逐点增大刚性张开位移 $\delta$，单位断面面积的分离能曲线定义为：

$$
G(\delta)=\frac{E(\delta)-E(0)}{n_{\mathrm{cut}}A}
$$ (eq-opening)

若扫描范围完整括住了平衡零点与牵引峰，刚性开裂分支会进一步拟合 Rose 等人提出的**通用结合能关系（UBER）**（令 $x = \delta / \ell$，$W$ 为分离功，$\ell$ 为特征结合长度）：

$$
G_{\rm UBER}(\delta)=W[1-(1+x)e^{-x}]
$$ (eq-fracture-uber)

对张开位移求导即得理论牵引–开口曲线（在 $x = 1$ 即 $\delta = \ell$ 处达到峰值）：

$$
T_{\max}=W/(e\ell).
$$ (eq-fracture-uber-peak)

**单位换算提醒**：当 $W$ 用 `J/m²`、$\ell$ 用 `Å` 时，因为 $1\ (\mathrm{J/m^2})/\mathrm{\AA} = 10^{10}\ \mathrm{Pa} = 10\ \mathrm{GPa}$，右侧须乘 **`10`** 得到 GPa。离散数据本身的一阶数值导数给出实际牵引应力：

$$
T_n(\delta)=\frac{dG}{d\delta}
$$ (eq-traction-opening)

### 关键参数与模式对照（核对 `src/fracture/schema.py`）

```{tabularcolumns} \X{25}{100}\X{18}{100}\X{19}{100}\X{38}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `fracture_type` | `"cleavage"` | `"cleavage"` | 可选 `cleavage`（体相切面）、`interface` 或 `grain_boundary` |
| `separation_range` | `[-0.4, 8.0]` | `[-0.4, 8.0]` | 必须同时覆盖压缩侧（`<= 0`）与拉伸平台侧（`> 0`） |
| `separation_step` | `0.05` | `0.05` | 张开位移最大步长（Å）；峰值处对步长敏感 |
| `relax_atoms` / `adaptive_step` | `false` / `false` | `false` | `adaptive_step` 依赖 `relax_atoms = true`，用于自动加密失稳跳变区 |
| `fixed_layers` | `1` | 默认 | 弛豫模式下两侧夹持固定的外层原子面数 |
| `dopant` / `solute_sites` | `""` / `[]` | 未设 | 用于 Rice–Wang 脆化势能分析，两者**必须成对给出** |

### 运行命令

完整配置见 [task.json](../../examples/fracture_Cu/task.json)（Cu(001)、`CuNi.eam.alloy`）；其他入口模板运行 `canvas --template fracture`。

```bash
cd examples/fracture_Cu
canvas --run task.json --result-file receipt.json
```

### 输出解读、手算体检与读图要点

打开 `result_clean_fracture.dat` 与 `result_fracture.json`，先确认末端 `δ = 8.00 Å` 处分离能进入平坦平台、残余牵引逼近零：

```{tabularcolumns} \X{36}{100}\X{32}{100}\X{32}{100}
```

| 物理量 | CANVAS 结果 | LAMMPS 参考 |
| --- | ---: | ---: |
| 解理功（J/m²） | 4.01 | 4.01 |
| 峰值牵引（GPa） | 20.42 | 20.42 |
| 临界开口（Å） | 0.77 | 0.77 |

1. **UBER 峰值心算**：将 $W = 4.01$ J/m² 与 $\ell = 0.77$ Å 代入式 {eq}`eq-fracture-uber-peak`，得 $T_{\max} = 10 \times 4.01 / (2.718 \times 0.77) \approx 19.16\ \mathrm{GPa}$——与离散曲线实测峰值 **`20.42 GPa`** 量级完全相符（细微差别来自真实 EAM 截断形状与理想指数 UBER 的偏差）。
2. **读图要点**：下图描绘了 Cu(001) 牵引应力随开口距离 $\delta$ 的典型“先陡升、达峰、后缓降至零”曲线。关注峰值左侧的近线性斜率（反映理想法向刚度）以及右侧尾端在约 `5.00–6.00 Å` 处归零（说明 EAM 截断范围已被 `8.00 Å` 充分覆盖）。

<!-- tutorial-calls:end -->

<!-- practice-figure:fracture -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| `separation_range` 被 schema 拒绝 | 范围下限大于 0，未包含平衡闭合点 | 将下限设为负值（如 `-0.4` Å）以稳妥括住牵引零点 |
| 开启 `adaptive_step = true` 直接报错 | 未同时启用 `relax_atoms = true` | 若需捕捉失稳跳跃请同时打开 `relax_atoms` |
| 算出的峰值牵引远高于实验拉伸强度 | 刚性解理代表无裂纹、无位错发射的**理论上限** | 与宏观断裂韧性对比前须引入裂尖应力场与塑性松弛机制 |

(segregation-tutorial)=
## segregation · Ni 在 Cu Σ5 晶界的偏析

<!-- tutorial-calls:start 8:examples/segregation_CuNi/task.json -->

### 物理直觉与核心方程

为什么微量杂质（如晶界偏析的 Bi、S 或 Ni）就能彻底改变合金的强韧性与抗腐蚀性？关键在于比较**溶质原子待在晶界 vs 待在体相的能量差**。在严格保持总原子数、化学成分与晶胞边界条件不变的前提下，把同一个溶质原子从体相参考位点 $i_{\rm ref}$ 移到晶界目标位点 $i$：

$$
E_{\mathrm{seg}}(i)=E(i)-E(i_{\mathrm{ref}})
$$ (eq-seg)

**符号约定**：$E_{\rm seg}(i) < 0$ 表示溶质倾向于**富集**在晶界位点 $i$；$E_{\rm seg}(i) > 0$ 表示晶界排斥该溶质（能量代价高于留在体相）。同一晶界内不同原子层位的配位体积与应力状态迥异，因此必须扫描一组位点画出完整的**偏析能谱**。

### 关键参数与模式对照（核对 `src/segregation/schema.py`）

```{tabularcolumns} \X{25}{100}\X{18}{100}\X{19}{100}\X{38}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `reference_site` | `1` | `31` | 1-based 体相参考位点编号（其偏析能严格定义为 `0.00`） |
| `dopant` | `""` | `"Ni"` | 溶质元素；留空则自动切换为**空位偏析**扫描 |
| `defect_sites` | `[]` | 18 个位点 | 1-based 目标扫描清单；留空时扫描所有同类宿主位点 |
| `vacancy_site` | `0` | `0` | 非零时计算溶质–空位结合能（不得与 `reference_site` 或 `defect_sites` 重合） |
| `relax_atoms` / `force_tol` | `false` / `0.001` | `false` / `0.0001` | 固定几何便于核对位点势差；正式研究务必开启弛豫 |
| `layer_tol` | `0.1` | 默认 | 合并同一晶界原子层的法向高度容差（Å） |

### 运行命令

完整配置见 [task.json](../../examples/segregation_CuNi/task.json)（160 原子 Cu Σ5 晶界、`CuNi.eam.alloy`）；其他入口模板运行 `canvas --template segregation`。

```bash
cd examples/segregation_CuNi
canvas --run task.json --result-file receipt.json
```

### 输出解读、手算体检与读图要点

打开 `result_segregation.json` 中的 `segregation_ev` 字段：
1. **零点自检**：参考位点 `31` 自身对应的 `segregation_ev` 必须精确等于 `0.00 eV`。
2. **第 1 号位点判读**：本例未弛豫几何下第 `1` 号位点给出 **`+0.19 eV`**，表示 Ni 若强行取代这个偏压/配位不同的晶界位点，系统能量会升高约 190.00 meV。
3. **读图要点**：下图以体相参考位点为零基线，展示 18 个位点的固定几何替换能分布。水平虚线即零偏析基准——越靠下（负值越深）的位点越容易“捕获”溶质原子，远离晶界核心层的位点应逐渐回归零线附近。

<!-- tutorial-calls:end -->

<!-- practice-figure:segregation -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| `vacancy_site` 设置后直接报错 | 固定空位编号与参考位点或目标扫描列表冲突 | 确保三者互不重叠且 `dopant` 非空 |
| 刚性算出的偏析能全为正值，与实验富集矛盾 | 大尺寸失配溶质未释放局部晶格排斥应变 | 打开 `relax_atoms = true`，并对参考态与目标态施加完全相同的弛豫判据 |
| 远处“体相位点”偏析能仍波动超过 0.02 eV | 晶界模型沿法向太薄，两个晶界彼此弹性干扰 | 加长垂直晶界的超胞尺寸，确认远离晶界处存在平坦零能平台 |

(battery-tutorial)=
## battery · FePO4/LiFePO4 的嵌锂电压

<!-- tutorial-calls:start 9:examples/battery_FePO4/task.json -->

### 物理直觉与核心方程

正极材料的充放电平台电压本质上是锂离子在“正极宿主”与“金属负极”之间搬运时的化学势差。设 $x_1 < x_2$ 为归一到同一宿主化学式单位的嵌锂量，以金属 Li 化学势 $\mu_{\rm Li}$ 为参考，平均开路电压为：

$$
\bar V=-\frac{E(x_2)-E(x_1)-(x_2-x_1)\mu_{\mathrm{Li}}}{(x_2-x_1)e}
$$ (eq-battery)

理论比容量（单位 mAh/g）取决于每公式单位转移的电子数及参考摩尔质量 $M$（g/mol）：

$$
Q=\frac{(x_2-x_1)F_{\mathrm{Faraday}}}{3.60 M}
$$ (eq-capacity)

推广到每工作离子转移 $z$ 个电子的多价态体系（如 Mg、Zn 或 Ca 电池），以上述相图凸包中相邻稳定相 $x_a, x_b$ 作为平台端点（能量以 eV 计）：

$$
V_{ab}=-\frac{[E(x_b)-E(x_a)]/(x_b-x_a)-\mu_{\rm ion}}{z}.
$$ (eq-battery-charge-voltage)

容量增量的分子相应乘以 $z$，分母 $M$ 按 `mass_basis` 明确取脱锂宿主（`"host"`）或满嵌锂态（`"loaded"`）质量。对本例仅含两个端态的 FePO4/LiFePO4 简化式：

$$
V=-\frac{E_{\mathrm{LiFePO_4}}-E_{\mathrm{FePO_4}}-\mu_{\mathrm{Li}}}{e}
$$ (eq-voltage)

### 关键参数与模式对照（核对 `src/battery/schema.py`）

```{tabularcolumns} \X{25}{100}\X{18}{100}\X{19}{100}\X{38}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `working_ion` | `""` | `"Li"` | 显式工作离子种类（`"Li"` 或 `"Na"` 等） |
| `metal_energy_ev` | `None` | `-2.09`（简写） | 金属参考态每原子总能（eV）；输入文件保留完整精度 `-2.08530309` |
| `electrons_per_ion` | `1` | `1`（默认） | 每个工作离子转移的电子数 $z$ |
| `host_mass_g_mol` | `None` | `150.81`（简写） | 脱锂空宿主的摩尔质量（g/mol） |
| `mass_basis` | `"loaded"` | `"loaded"` | 比容量分母口径：`"loaded"`（满嵌锂态）或 `"host"`（空宿主） |
| `insertion_states` | `[]` | 2 个端态 | 统一宿主口径的 `{x, energy_ev, volume_a3}` 列表 |

### 运行命令

完整配置见 [task.json](../../examples/battery_FePO4/task.json) 与 [task.tutorial.in](../../examples/battery_FePO4/task.tutorial.in)；其他入口模板运行 `canvas --template battery`。

```bash
cd examples/battery_FePO4
canvas --run task.json --result-file receipt.json
```

### 输出解读与手算体检

打开 `fepo4_battery.json`，直接用手算验证三项核心电化学指标：
1. **平均电压**：$-(-49.33 - (-43.32) - (-2.09)) = \mathbf{3.93\ \mathrm{V}}$（与橄榄石 FePO4 常见实验平台 ~3.45 V 同一量级，差异主要来自 DFT 泛函对 Fe 3d 局域电子的描述）；
2. **理论比容量（`loaded` 口径）**：满载质量 $150.81 + 6.94 = 157.75$ g/mol，得 $Q = 96485.33 / (3.60 \times 157.75) \approx \mathbf{169.89\ \mathrm{mAh/g}}$；
3. **充放电体积膨胀率**：$(73.19 - 68.01) / 68.01 \times 100\% \approx \mathbf{7.61\%}$。

<!-- tutorial-calls:end -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| 算出的电压差了 0.5–1.0 V | 金属 Li 参考能与正极 DFT 计算使用了不同泛函、截断能或 U 值修正 | 确保 $\mu_{\rm Li}$ 与正极态来自**同一套**电子结构设置 |
| 比容量跟文献对不上约 4.60% | 混淆了 `mass_basis = "loaded"` 与 `"host"` 两种归一化分母 | 汇报比容量时务必标注口径（`host` 口径为 `177.71 mAh/g`） |
| 只有一条平直线，看不到中间电压台阶 | 仅提供了 $x = 0$ 与 $x = 1$ 两个端态 | 在 `insertion_states` 中补入中间组分（如 $x = 0.25, 0.50, 0.75$）有序相 |

(convergence-tutorial)=
## convergence · Ar 的联合应变扫描

<!-- tutorial-calls:start 10:examples/convergence_joint_Ar/task.json -->

### 物理直觉与核心方程

做参数收敛测试时，很多人习惯“先固定点数扫应变幅度，再固定应变幅度扫点数”。当两个数值参数存在耦合时，单轴扫描很容易掉进伪收敛陷阱。`convergence` 先定义相邻两档的相对变化（两者全为零时取 0）：

$$
\delta_i=\frac{|\bar x_i-\bar x_{i-1}|}{\max(|\bar x_i|,|\bar x_{i-1}|)}
$$ (eq-scan)

含统计置信半宽 $h_i$ 时，一组候选点上的总不确定跨度为：

$$
S=\max_i(\bar x_i+h_i)-\min_i(\bar x_i-h_i)
$$ (eq-span)

**联合二维/多维收敛**要求从某个起始索引组合 $\mathbf j$ 开始，所有参数**同时更细**的整个矩形尾部 $\mathcal R_{\mathbf j}$ 都必须落在容差之内：

$$
S_{\mathcal R}\le a_{\rm tol}
+r_{\rm tol}\max_{i\in\mathcal R}|\bar x_i|
$$ (eq-convergence-joint)

此外，若开启 `compare_precision = true`，程序会对同一组设置分别跑 FP32 与 FP64，计算逐点绝对差与容差预算：

$$
\delta_i=|x_i^{32}-x_i^{64}|
$$ (eq-precision-pair-difference)

$$
\epsilon_i=a_{\rm tol}+r_{\rm tol}\max(|x_i^{32}|,|x_i^{64}|)
$$ (eq-precision-pair-budget)

只有当 FP64 自身先达收敛、且两者在共同稳定尾部逐点满足 $\delta_i \le \epsilon_i$ 时，才会推荐降精度使用 FP32。能量与最大力的配对差定义如下（单位 eV/atom 与 eV/Å）：

$$
\delta_E=\frac{|E^{32}-E^{64}|}{N},
\qquad
\delta_F=\max_i\|\mathbf F_i^{32}-\mathbf F_i^{64}\|_2 .
$$ (eq-precision-pair-observables)

### 关键参数与模式对照（核对 `src/convergence/schema.py`）

```{tabularcolumns} \X{25}{100}\X{18}{100}\X{19}{100}\X{38}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `scan_task` / `scan_parameter` | `"soec"` / `"strain_range"` | 默认 | 指定被扫描的目标任务与主控制参数 |
| `scan_values` | `[0.002, 0.001, 0.0005]` | `[0.003, 0.001]` | 严格按**从粗到细**排序的主轴取值 |
| `scan_axes` | `{}` | `{"num_points": [4, 6]}` | 附加联合扫描轴（同样须从粗到细） |
| `stable_steps` | `2` | `1` | 判稳所需的连续稳定区间数 |
| `relative_tolerance` | `0.01` | 默认（1.00%） | 联合尾部跨度的相对容差 $r_{\rm tol}$ |
| `reuse_trials` / `export_settings` | `false` / `false` | `true` / `true` | 复用已完成试算并导出最省算力的推荐 INI 配置 |

### 运行命令

完整配置见 [task.json](../../examples/convergence_joint_Ar/task.json)（fcc Ar LJ SOEC 联合扫描）；其他入口模板运行 `canvas --template convergence`。

```bash
cd examples/convergence_joint_Ar
canvas --run task.json --result-file receipt.json
```

### 输出解读、手算体检与读图要点

打开 `sample_convergence.json` 与自动导出的 `sample_recommended.in`：
1. **数据读数**：四个 `(strain_range, num_points)` 组合给出的纵向弹性常数 $C_{11}$ 均为 **`3.32 GPa`**，矩形尾部跨度几乎为零。
2. **读图要点**：下图以四个离散点展示四组设置下的 $C_{11}$ 拟合值。在真实 DFT 或 ML 势计算中，左侧粗网格点往往会出现显著翘起或波动；只有当右侧连续数个细网格点拉出一条平坦水平带时，才能把带左端的设置写入 `sample_recommended.in`。

<!-- tutorial-calls:end -->

<!-- practice-figure:convergence -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| 扫描建议选出了最粗而不是最细的设置 | 把 `scan_values` 或 `scan_axes` 按从细到粗倒序填写了 | 严格确认每一轴均按计算精细度**递增**排列 |
| FP32 推荐结果始终显示未定 | FP64 基准自身还没有收敛，无法作为参照 | 先加密扫描轴使 FP64 通过尾部判稳，再开启 `compare_precision` |
| 单次确定性扫描没有误差棒 | `scan_replicas = 1` 时无法估算样本方差 | 对含随机采样的 MD/MC 扫描调大 `scan_replicas` |

(validation-tutorial)=
## validation · Ar 势的导数与能量守恒

<!-- tutorial-calls:start 11:examples/validation_Ar/task.json -->

### 物理直觉与核心方程

当你自己接入新势函数、微调了机器学习势或改动了求力代码后，**不要**立刻去跑几百皮秒的 MD——先花几秒钟做一次 `validation` 体检。第一关是用中心有限差分独立检验解析力是否确实等于势能负梯度：

$$
F_{i\alpha}^{\mathrm{FD}}=-\frac{E(r_{i\alpha}+h)-E(r_{i\alpha}-h)}{2h}
$$ (eq-fd-force)

这里微扰步长 $h$ 存在经典折中：太小会被浮点舍入误差吞没（`float64` 常取 $10^{-4}$–$10^{-5}$ Å，`float32` 需更宽）；太大则会混入 $O(h^2)$ 截断误差。第二关是在**同一初始状态与相同总物理时长**下跑两段步长差一倍的 NVE 轨迹——对于二阶 Velocity-Verlet 积分器，步长减半时最大能量漂移应该缩减到约 **1/4**。

### 关键参数与模式对照（核对 `src/validation/schema.py`）

```{tabularcolumns} \X{25}{100}\X{18}{100}\X{19}{100}\X{38}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `check_forces` / `check_stress` | `true` / `false` | `true` / `true` | 分别核对笛卡尔力与 6 个均匀应变应力分量 |
| `check_symmetry` | `true` | 默认 | 核对刚体平移、旋转与同类原子置换不变性 |
| `check_nve` | `false` | `true` | 开启双步长（$\Delta t$ 与 $\Delta t/2$）NVE 能量守恒阶数对比 |
| `temperature` / `time_step` | `300.0` / `1.0` | `10` / `1` | 初始动能温度（K）与较粗 Verlet 步长（fs） |
| `md_steps` | `100` | `20` | 粗步长轨迹步数（细步长自动翻倍保持总时长一致） |
| `volume_scales` | `[]` | `[0.97, 1.0, 1.03]` | 可选静态体积缩放点，核对 EOS 能量–体积响应 |

### 运行命令

完整配置见 [task.json](../../examples/validation_Ar/task.json)（fcc Ar LJ）；其他入口模板运行 `canvas --template validation`。

```bash
cd examples/validation_Ar
canvas --run task.json --result-file receipt.json
```

### 输出解读、手算体检与读图要点

打开 `out/validation_summary.json` 按顺序查看三项指标：
1. **导数差值**：解析力与中心差分的最大偏差仅 **`1.04 × 10^-9 eV/Å`**，应力偏差仅 **`1.18 × 10^-13 eV/Å³`**，处于双精度舍入噪声量级，说明求力与求应力内核完全自洽。
2. **NVE 步长收敛比**：步长由 `1.00 fs` 减半为 `0.50 fs` 时，最大总能偏差由 **`6.42 × 10^-10`** 降至 **`1.60 × 10^-10 eV/atom`**，比值 **`6.42 / 1.60 = 4.01 ≈ 4.00`**——教科书级的二阶积分器 $O(\Delta t^2)$ 行为！
3. **读图要点**：下图在相同的 `0.02 ps` 极短时间窗内叠绘了 `1.00 fs` 与 `0.50 fs` 两条总能偏差曲线。由于总时长仅 20 个粗步（远短于多个晶格振动周期），两条曲线都呈单调下偏，其中 `0.50 fs` 曲线的末端偏差约为 `1.00 fs` 曲线的 1/4（`-0.16` vs `-0.64 neV/atom`），清晰展示了二阶 Velocity-Verlet 的 $O(\Delta t^2)$ 误差缩减。若要进一步确认长程无线性漂移，需把 `md_steps` 延长至数百个振动周期并观察能量是否围绕零点有界振荡。

<!-- tutorial-calls:end -->

<!-- practice-figure:validation -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| `float32` 机器学习势的有限差分力偏差高达 `1e-2` eV/Å | 单精度能量舍入噪声除以小 $h$ 被剧烈放大 | 切换 `tensor_dtype = "float64"` 复核导数，或通过 `force_steps` 指定更宽微扰步长 |
| NVE 能量曲线呈单调直线上升 | 势函数存在非光滑截断跳变、力与能量不自洽或步长过大 | 先查 `check_forces` 是否过关，再扩大截断/改用光滑切换函数 |
| 只想改对比图样式不想重跑所有计算 | 每次重跑浪费算力 | 设 `replot_only = true` 仅从已保存摘要重新出图 |

(database-tutorial)=
## database · 查询归档的 Al–Cu 候选结构

<!-- tutorial-calls:start 12:examples/database_AlCu/task.json -->

### 物理直觉与核心方程

高通量结构预测（如 `crystor` 多组成、多种子搜索）很容易产出成百上千个候选文件；一旦散落在几十个文件夹里，极易把不同势模型版本或不同参考能基准的结果混在一起排序。`database` 任务用 SQLite 把每个候选的**结构快照、势标识 `model_id`、几何哈希 `geometry_hash`、状态与计算属性**原子化地绑定在一起。横向检索与筛选时，务必先锁定同一成分、势模型与参考能，再按原子数归一化比较（见式 {eq}`eq-label-energy`）。

### 关键参数与模式对照（核对 `src/database/schema.py`）

```{tabularcolumns} \X{25}{100}\X{18}{100}\X{19}{100}\X{38}{100}
```

| 参数 | schema 默认值 | 本例值 | 选择与物理含义 |
| --- | --- | --- | --- |
| `database_file` | `"materials.sqlite"` | `"materials.sqlite"` | 由 `crystor`（`save_database = true`）生成的数据库路径 |
| `property_name` | `""` | `""` | 仅筛选包含指定性质/阶段标签的记录（留空返回全部） |
| `max_hull_ev_atom` | `-1.0` | `-1.0` | 按凸包距离上限筛选（eV/atom）；`-1.0` 表示关闭过滤 |
| `record_id` | `""` | `""` | 精确拉取某一条记录的完整快照及其启动输入 |
| `output_prefix` | `"materials"` | `"records"` | 查询导出 JSON 文件名前缀 |

### 运行命令

完整配置见 [task.json](../../examples/database_AlCu/task.json)（随附真实 Al–Cu 搜索数据库 `materials.sqlite`）；其他入口模板运行 `canvas --template database`。

```bash
cd examples/database_AlCu
canvas --run task.json --result-file receipt.json
```

### 输出解读与手算体检

打开 `records_database.json` 后检查三项核心字段：
1. **记录总数**：默认无过滤查询共返回 **`17`** 条 Al–Cu 候选记录；
2. **版本与状态体检**：逐条核对 `model_id`、`geometry_hash` 与 `status`，据此区分已完整收敛的保留结构与筛选未完成/淘汰的中间记录；
3. **可追溯性**：用 `record_id` 单独提取某一条最优候选时，输出的启动输入快照可直接供下游做声子或弹性常数精算，防止手动拷贝错结构。

<!-- tutorial-calls:end -->

### 常见报错与研究级升级建议

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 改法与升级方向 |
| --- | --- | --- |
| 过滤 `max_hull_ev_atom = 0.05` 后返回空列表 | 对应记录尚未跑完凸包距离阶段，或所有候选均高于 0.05 eV/atom | 先置回 `-1.0` 确认字段存在，再放宽阈值复查 |
| 按 `record_id` 恢复重算得到不同能量 | 本地势文件版本或软件版本与入库时不一致 | 核对 `model_id` 哈希与原计算环境，避免跨模型混比绝对能量 |

---

## 综合练习题

1. **Cu–Au 凸包距离手算复核**\
   使用 `examples/phase_CuAu/task.json` 中的 5 个 DFT 总能，手动计算 CuAu₃（$x_{\rm Au} = 0.75$）相对 CuAu 与纯 Au 两相连线（式 {eq}`eq-tie`）的凸包高度，验证是否等于 `2.79 meV/atom`。

   *验收思路*：CuAu 单原子形成能为 `-57.06 meV/atom`，纯 Au 为 `0.00 meV/atom`，在 $x = 0.75$ 处 tie-line 高度为 `(-57.06 + 0.00)/2 = -28.53 meV/atom`；用 CuAu₃ 的 `-25.74` 减去 `-28.53` 得 `+2.79 meV/atom`。

2. **电池质量基准切换的影响**\
   把 `examples/battery_FePO4/task.json` 复制到新目录，只将 `mass_basis` 由 `"loaded"` 改为 `"host"` 重跑，对比电压、比容量与体积膨胀率哪些变了、哪些没变。

   *验收思路*：电压（`3.93 V`）与体积膨胀率（`7.61%`）与参考质量无关、保持不变；比容量分母由 `157.75` 变为 `150.81 g/mol`，理论比容量升高至约 `177.71 mAh/g`。

3. **用 UBER 公式反推理论峰值牵引**\
   在 `fracture_Cu` 中，假设另一种金属解理功为 `2.50 J/m²`、特征长度 $\ell = 0.65$ Å。用式 {eq}`eq-fracture-uber-peak` 估算其理想峰值牵引（GPa），并说明单位换算因子 `10` 的来源。

   *验收思路*：$1\ \mathrm{J/m^2} / 1\ \mathrm{\AA} = 1\ \mathrm{N/m} / 10^{-10}\ \mathrm{m} = 10^{10}\ \mathrm{Pa} = 10\ \mathrm{GPa}$；代入得 $T_{\max} = 10 \times 2.50 / (e \times 0.65) \approx 14.15$ GPa。

4. **双空位结合能符号判断**\
   若另一套势给出的 Al 单空位形成能为 `0.70 eV`，最近邻双空位形成能为 `1.45 eV`，按本章约定计算结合能 $E_b = 2 E_f(1V) - E_f(2V)$，并判断两个空位倾向吸引还是排斥。

   *验收思路*：$E_b = 1.40 - 1.45 = -0.05\ \mathrm{eV}$；在本章正值代表吸引的约定下，负值表示该势认为两个近邻空位相互排斥、倾向拆散。

5. **NVE 积分阶数诊断**\
   在 `validation_Ar` 副本中把时间步长再减半到 `0.25 fs`（同时把 `md_steps` 翻倍至 `80` 保持总物理时长不变），预测最大能量漂移应降至多少。

   *验收思路*：二阶积分器误差按 $\Delta t^2$ 缩放，从 `0.50 fs` 的 `1.60 × 10^-10` 再减半步长应降至约 `4.00 × 10^-11 eV/atom`（降低 4 倍）。

6. **FP32 vs FP64 精度配对判据**\
   为什么 `convergence` 的精度配对分支要求“FP64 自身先收敛”之后，才允许判定 FP32 推荐成功？

   *验收思路*：如果连双精度基准都还没在扫描尾部进入收敛平台，FP32 与 FP64 “差值很小”可能只是两者同时停在同一个未收敛的错误设置上，并不代表计算结果可靠。

## 参考文献

1. D. Frenkel and B. Smit, *Understanding Molecular Simulation: From Algorithms to Applications*, 2nd ed. (Academic Press, 2002).
2. M. R. Shirts and J. D. Chodera, "Statistically optimal analysis of samples from multiple equilibrium states," *J. Chem. Phys.* **129**, 124105 (2008).
3. J. H. Rose, J. R. Smith, and J. Ferrante, "Universal features of bonding in metals," *Phys. Rev. B* **28**, 1835–1845 (1983).
4. M. K. Aydinol, A. F. Kohan, G. Ceder, K. Cho, and J. Joannopoulos, "Ab initio study of lithium intercalation in metal oxides and metal dichalcogenides," *Phys. Rev. B* **56**, 1354–1365 (1997).
5. A. Stukowski, "Structure identification methods for atomistic simulations of crystalline materials," *Modell. Simul. Mater. Sci. Eng.* **20**, 045021 (2012).
