# 已归档的计算模式实操

[直接 CLI、JSON 与 Python API](entry_points.md)给出同一算例的三种调用。

从项目根目录运行下表对应目录中的 `canvas --run task.json`。每个目录含原运行使用的结构、参数及绘图设置，部分案例引用同一目录树下的共享模型。复制整棵算例树可保留模型相对路径。

表中展示解码后匹配的 JSON 与 INI 结果。档案同时保留两份回执、原始日志和可用的数值表。模式的入口一致性只涉及本次计算条件。

逐模式数值档案 (本地归档 `benchmark/documentation/tutorials/mode-runs/mode-comparisons.json`)

::: {note}
**Tier 3 归档说明**：本章汇编了 60 个已归档计算模式回放，完整保留核心物理方程（55 个公式标签）、运行命令与实测读数。重复的 INI / CLI / JSON / Python 四入口样板已折叠；如需任一模式的完整四入口模板，请运行 `canvas --template <task>` 或参阅 [entry_points.md](entry_points.md)。
:::

```{tabularcolumns} \X{36}{100}\X{64}{100}
```

| 归档领域 | 代表覆盖范围 |
| --- | --- |
| 分子动力学（恒温/恒压/变胞） | `md_nph_pr`（isotropic/aniso/flexible/normal）、`md_npt_berendsen`、Bussi/NHC/Andersen |
| 蒙特卡洛与结构搜索 | `mc_canonical`、`sgcmc`、`pt`、`ga`、`kmc`、`wang_landau`、`crystor` 多策略 |
| 优化、弹性、拉伸、滑移与过渡态 | 多优化器、热弹性、单轴/双轴/剪切、GSFE、NEB 变体 |
| 声子、反折叠与有限温力常数 | 群速度、投影、ADP、TDEP、反折叠分支 |
| 微调与固液共存 | 势微调与共存补充读数 |

## 分子动力学 · 恒温、恒压与变胞

算例使用小型周期晶胞和 LJ 势。系综由 `ensemble_type` 选择，`cell_mode` 决定晶胞自由度。恒温算例首先核对温度范围。恒压或等焓算例从轨迹检查体积和各晶格矢量。法向模式只允许沿前两根晶格矢量的法向调整晶胞。短运行用于核对积分与输出。

打开 `result_trajectory.extxyz` 和 `result_summary.txt`。下表取保存的温度范围和最大体积，对照同一输入的 INI。

```{tabularcolumns} \X{43}{100}\X{57}{100}
```

| `examples/calculation_modes/` 下的目录 | 已核对的读数 |
| --- | --- |
| `md_nph_pr` | 温度 20.55–20.63 K，最大体积 1158.62 Å³ |
| `md_nph_pr-aniso` | 温度 20.55–20.63 K，最大体积 1158.62 Å³ |
| `md_nph_pr-flexible` | 温度 20.55–20.63 K，最大体积 1158.62 Å³ |
| `md_nph_pr-normal` | 温度 20.56–20.63 K，最大体积 1157.96 Å³ |
| `md_npt_berendsen` | 温度 20.63–21.11 K，最大体积 1157.63 Å³ |
| `md_npt_mtk` | 温度 20.58–20.63 K，最大体积 1158.62 Å³ |
| `md_npt_mtk-aniso` | 温度 20.58–20.63 K，最大体积 1158.62 Å³ |
| `md_npt_mtk-flexible` | 温度 20.58–20.63 K，最大体积 1158.62 Å³ |
| `md_npt_mtk-normal` | 温度 20.58–20.63 K，最大体积 1157.96 Å³ |
| `md_nvt_andersen` | 温度 18.90–20.63 K，最大体积 1157.63 Å³ |
| `md_nvt_berendsen` | 温度 20.63–21.11 K，最大体积 1157.63 Å³ |
| `md_nvt_bussi` | 温度 19.10–20.68 K，最大体积 1157.63 Å³ |
| `md_nvt_langevin` | 温度 20.63–26.99 K，最大体积 1157.63 Å³ |
| `md_nvt_nhc` | 温度 20.59–20.63 K，最大体积 1157.63 Å³ |

<!-- tutorial-calls:start 18:examples/calculation_modes/md_nph_pr-aniso/task.json -->

### md_nph_pr-aniso

各向异性 NPH 在正交晶胞的三个轴向独立响应压力。以单位轴 $\mathbf a_j$ 为基，允许的形变速率为

$$
G=\sum_{j=1}^3 g_j\,\mathbf a_j\mathbf a_j^{\mathsf T}
$$ (eq-aniso-rate)

轴长可以分别改变，轴间夹角保持不变。没有热浴时温度由能量交换决定。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_nph_pr-aniso/task.json)；本例的关键设置为 `ensemble_type = "nph_pr"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_nph_pr-aniso
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 20.55–20.63 K，最大体积 1158.62 Å³。

从短轨迹同时读温度、体积和允许变化的晶格分量。等焓积分质量还需要核对焓时间序列。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 19:examples/calculation_modes/md_nph_pr-flexible/task.json -->

### md_nph_pr-flexible

柔性晶胞保留对称形变速率的六个分量。采用行晶格矢量时，速率恒定的变胞子步满足

$$
G=G^{\mathsf T},\qquad H'=H\exp(\Delta t\,G)
$$ (eq-flex-cell)

非对角分量允许剪切。对称约束排除独立的刚体转动自由度。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_nph_pr-flexible/task.json)；本例的关键设置为 `ensemble_type = "nph_pr"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_nph_pr-flexible
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 20.55–20.63 K，最大体积 1158.62 Å³。

从短轨迹同时读温度、体积和允许变化的晶格分量。等焓积分质量还需要核对焓时间序列。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 20:examples/calculation_modes/md_nph_pr-normal/task.json -->

### md_nph_pr-normal

前两条晶格矢量确定单位法向 $\mathbf n$，第三条轴须与其平行。

$$
G=g\,\mathbf n\mathbf n^{\mathsf T}
$$ (eq-normal-cell)

代入式 {eq}`eq-flex-cell` 可见面内面积不变。法向压力控制厚度，面内应力可以不等于目标压力。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_nph_pr-normal/task.json)；本例的关键设置为 `ensemble_type = "nph_pr"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_nph_pr-normal
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 20.56–20.63 K，最大体积 1157.96 Å³。

从短轨迹同时读温度、体积和允许变化的晶格分量。等焓积分质量还需要核对焓时间序列。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 21:examples/calculation_modes/md_nph_pr/task.json -->

### md_nph_pr

各向同性变胞只有一个膨胀速率 $g$。

$$
H'=e^{g\Delta t}H,\qquad V'=e^{3g\Delta t}V
$$ (eq-iso-cell)

各轴同比伸缩，晶胞形状固定。检查守恒性时应把压强做功和压浴自由度的动能一并计入。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_nph_pr/task.json)；本例的关键设置为 `ensemble_type = "nph_pr"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_nph_pr
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 20.55–20.63 K，最大体积 1158.62 Å³。

从短轨迹同时读温度、体积和允许变化的晶格分量。等焓积分质量还需要核对焓时间序列。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 22:examples/calculation_modes/md_npt_berendsen/task.json -->

### md_npt_berendsen

Berendsen 压浴用瞬时压力差调节体积。$\beta_T$ 为压缩系数，$\tau_P$ 为耦合时间。

$$
\frac{V'}V=1+\frac{\Delta t}{\tau_P}\beta_T(P-P_0)
$$ (eq-weak-pressure)

晶格长度按体积比的立方根缩放。弱耦合会改变涨落幅度，用它统计压缩系数需谨慎。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_npt_berendsen/task.json)；本例的关键设置为 `ensemble_type = "npt_berendsen"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_npt_berendsen
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 20.63–21.11 K，最大体积 1157.63 Å³。

从轨迹看哪些晶格分量实际变化。有限步数内的最大体积是采样读数，平衡体积还需更长轨迹。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 23:examples/calculation_modes/md_npt_mtk-aniso/task.json -->

### md_npt_mtk-aniso

采用式 {eq}`eq-aniso-rate` 的轴向自由度，热浴同时作用于粒子和压浴。MTK 变胞对速度的贡献含迹修正，其中 $d_f$ 为粒子自由度数。

$$
\left.\dot{\mathbf v}_i\right|_{\rm cell}=-\left(G+\frac{\operatorname{tr}G}{d_f}I\right)\mathbf v_i
$$ (eq-mtk-drag)

三个轴向压力可分别驱动晶格响应。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_npt_mtk-aniso/task.json)；本例的关键设置为 `ensemble_type = "npt_mtk"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_npt_mtk-aniso
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 20.58–20.63 K，最大体积 1158.62 Å³。

从轨迹看哪些晶格分量实际变化。有限步数内的最大体积是采样读数，平衡体积还需更长轨迹。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 24:examples/calculation_modes/md_npt_mtk-flexible/task.json -->

### md_npt_mtk-flexible

柔性 MTK 将压力差投影到六个对称应变方向。对单位基张量 $B_a$，压力做功对应的广义驱动力为

$$
Q_a^{(P)}=V\,B_a:(P-P_0 I)
$$ (eq-stress-drive)

$\{B_a\}$ 是正交归一的对称应变基底。张量压浴的实际动量驱动还含粒子动能修正，$K$ 为粒子动能，$d_f$ 为活动自由度数。

$$
\dot p_a=B_a:\left[V(P-P_0I)+\frac{2K}{d_f}I\right]
$$ (eq-md-baro-drive)

张量压浴从粒子速度和势函数应力构造压缩为正的压力张量。$\sigma_{\rm cfg}$ 为张应力取正的构型 Cauchy 应力。

$$
P_{\alpha\beta}=\frac{1}{V}\sum_i m_iv_{i\alpha}v_{i\beta}
-\sigma_{{\rm cfg},\alpha\beta}
$$ (eq-md-config-pressure)

在内部质量和速度单位下，$m_i v_{i\alpha}v_{i\beta}$ 以 eV 计，故 $P$ 以 eV/Å³ 计。式中的动能压力已经包含在驱动的 $P$ 中。

此处 $P$ 为压缩正、包含动能张量的压力，见 {eq}`eq-md-config-pressure`。$P$ 与 $P_0$ 在程序内均用 eV/Å³。$2K/d_f$ 是额外的迹修正。张量分支投影到正交的对称应变基底，各向同性分支另用标量体积动量。 半步更新压浴动量后构造 $G=\sum_a p_aB_a/W$。冻结该速率的漂移子步使用行向量 $\mathbf r$ 与半步速度 $\mathbf v_*$。

$$
\mathbf r'=\mathbf r\,e^{G\Delta t}+\Delta t\,\mathbf v_*\,\varphi_1(G\Delta t)
$$ (eq-md-affine-drift)

$\varphi_1$ 对 $G\Delta t$ 的各本征值作用，标量形式取如下定义。

$$
\varphi_1(z)=\frac{e^z-1}{z},\qquad \varphi_1(0)=1
$$ (eq-md-phi-one)

NPH 的扩展焓包含压浴动能 $K_b$。对于张量分支，$K_b=\sum_a p_a^2/(2W)$。各向同性分支用独立的体积动量和惯性参数。

$$
\mathcal H_{\rm NPH}=K+U+P_0V+K_b
$$ (eq-md-nph-energy)

扩展焓以 eV 计。各向同性的压浴动能为 $p_{\epsilon}^2/(2W_{\rm iso})$，其他模式使用张量压浴的动量与惯性。有限步长与质心处理可能带来小幅漂移。 MTK NPT 在物理子步前后同时传播粒子和压浴的 Nosé–Hoover 链。设链坐标为 $\eta_j$、$\xi_j$，相应动量为 $p_{\eta j}$、$p_{\xi j}$，惯性为 $Q_j$、$R_j$，压浴自由度数为 $d_b$。链的能量项还进入输出的扩展守恒量。

$$
\begin{aligned}
\mathcal H_{\rm MTK}={}&\mathcal H_{\rm NPH}
+\sum_j\left(\frac{p_{\eta j}^2}{2Q_j}+\frac{p_{\xi j}^2}{2R_j}\right)\\
&+k_BT_0\left[d_f\eta_1+d_b\xi_1+
\sum_{j>1}(\eta_j+\xi_j)\right].
\end{aligned}
$$ (eq-md-npt-chains)

两套链的求和各自遍历其活动索引。扩展能单位 eV，只适用于此 MTK 模式。Berendsen 弱耦合不采用这套扩展能。

再计入动能修正和热浴耦合，按式 {eq}`eq-flex-cell` 更新晶胞。剪切压力可改变晶格夹角。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_npt_mtk-flexible/task.json)；本例的关键设置为 `ensemble_type = "npt_mtk"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_npt_mtk-flexible
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 20.58–20.63 K，最大体积 1158.62 Å³。

从轨迹看哪些晶格分量实际变化。有限步数内的最大体积是采样读数，平衡体积还需更长轨迹。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 25:examples/calculation_modes/md_npt_mtk-normal/task.json -->

### md_npt_mtk-normal

仅保留式 {eq}`eq-normal-cell` 的形变方向。压力张量在该方向的分量为

$$
P_n=\mathbf n^{\mathsf T}P\mathbf n
$$ (eq-normal-pressure)

热浴调节温度，压浴响应 $P_n-P_0$。面内晶格受限时静水压力平均值可以偏离目标值。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_npt_mtk-normal/task.json)；本例的关键设置为 `ensemble_type = "npt_mtk"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_npt_mtk-normal
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 20.58–20.63 K，最大体积 1157.96 Å³。

从轨迹看哪些晶格分量实际变化。有限步数内的最大体积是采样读数，平衡体积还需更长轨迹。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 26:examples/calculation_modes/md_npt_mtk/task.json -->

### md_npt_mtk

各向同性 MTK 只保留体积自由度。驱动量为压力张量的球形部分。

$$
P_{\rm iso}=\tfrac13\operatorname{tr}P
$$ (eq-mean-pressure)

按式 {eq}`eq-iso-cell` 同比改变三轴长度，粒子速度还接受式 {eq}`eq-mtk-drag` 的修正。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_npt_mtk/task.json)；本例的关键设置为 `ensemble_type = "npt_mtk"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_npt_mtk
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 20.58–20.63 K，最大体积 1158.62 Å³。

从轨迹看哪些晶格分量实际变化。有限步数内的最大体积是采样读数，平衡体积还需更长轨迹。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 27:examples/calculation_modes/md_nvt_andersen/task.json -->

### md_nvt_andersen

Andersen 热浴每步按给定碰撞概率选取原子，为选中原子重新抽取各速度分量。

$$
v_{i\alpha}'=\sqrt{k_BT_0/m_i}\,\xi_{i\alpha},\qquad \xi_{i\alpha}\sim\mathcal N(0,1)
$$ (eq-andersen)

质量越小，速度分布越宽。碰撞会中断速度相关，输运结果依赖碰撞频率。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_nvt_andersen/task.json)；本例的关键设置为 `ensemble_type = "nvt_andersen"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_nvt_andersen
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 18.90–20.63 K，最大体积 1157.63 Å³。

保持晶胞固定并检查温度时间序列。温度是否采样到目标分布需要独立的长时统计。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 28:examples/calculation_modes/md_nvt_berendsen/task.json -->

### md_nvt_berendsen

用式 {eq}`eq-kinetic-temp` 求瞬时温度 $T$，再统一缩放速度。

$$
\lambda=\sqrt{1+\frac{\Delta t}{\tau_T}\left(\frac{T_0}{T}-1\right)}
$$ (eq-weak-temp)

弱耦合使温度趋近目标值，同时压低温度涨落。缩短耦合时间会加强这种影响。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_nvt_berendsen/task.json)；本例的关键设置为 `ensemble_type = "nvt_berendsen"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_nvt_berendsen
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 20.63–21.11 K，最大体积 1157.63 Å³。

保持晶胞固定并检查温度时间序列。温度是否采样到目标分布需要独立的长时统计。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 29:examples/calculation_modes/md_nvt_bussi/task.json -->

### md_nvt_bussi

Bussi 热浴对动能 $K$ 进行随机重标度。设 $c=e^{-\Delta t/\tau_T}$，$a=(1-c)K_0/(d_fK)$，$K_0$ 为目标平均动能，$R_i$ 为独立标准正态数。

$$
\lambda^2=c+a\sum_{i=1}^{d_f}R_i^2+2R_1\sqrt{ca}
$$ (eq-bussi)

同一步所有速度共用一个缩放因子，随机项使总动能保留热涨落。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_nvt_bussi/task.json)；本例的关键设置为 `ensemble_type = "nvt_bussi"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_nvt_bussi
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 19.10–20.68 K，最大体积 1157.63 Å³。

保持晶胞固定并检查温度时间序列。温度是否采样到目标分布需要独立的长时统计。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 30:examples/calculation_modes/md_nvt_langevin/task.json -->

### md_nvt_langevin

在保守力推进之间插入式 {eq}`eq-langevin` 的热浴子步。速度记忆随摩擦率增大而缩短，随机力按原子质量分别缩放。平衡温度一致的轨迹仍可能给出不同的速度相关时间。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_nvt_langevin/task.json)；本例的关键设置为 `ensemble_type = "nvt_langevin"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_nvt_langevin
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 20.63–26.99 K，最大体积 1157.63 Å³。

保持晶胞固定并检查温度时间序列。温度是否采样到目标分布需要独立的长时统计。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 31:examples/calculation_modes/md_nvt_nhc/task.json -->

### md_nvt_nhc

Nosé–Hoover 链的第一个热浴变量 $\xi_1$ 直接调节粒子速度，其余变量调节前一级热浴。

$$
\left.\dot{\mathbf v}_i\right|_{\rm bath}=-\xi_1\mathbf v_i
$$ (eq-nhc)

$$
Q_1\dot\xi_1=2K-d_fk_BT_0-Q_1\xi_1\xi_2
$$ (eq-nhc-drive)

单级热浴取 $\xi_2=0$。热浴质量 $Q_1$ 决定温度反馈的时间尺度。

**运行与参数**：操作：`md`；输入：[task.json](../../examples/calculation_modes/md_nvt_nhc/task.json)；本例的关键设置为 `ensemble_type = "nvt_nhc"`、`temperature_k = 30.0`、`timestep_fs = 0.5`、`total_steps = 12`。；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/md_nvt_nhc
canvas --run task.json --result-file receipt.json
```

**输出**：打开 ExtXYZ 轨迹及热力学时间序列，核对保存间隔、第一帧和最后一帧。

**结果与判读**：

归档读数为温度 20.59–20.63 K，最大体积 1157.63 Å³。

保持晶胞固定并检查温度时间序列。温度是否采样到目标分布需要独立的长时统计。

<!-- tutorial-calls:end -->

## 蒙特卡洛和搜索

MC 用 `mc_mode` 选统计采样、搜索或事件动力学。记录最低能量、组分及其统计过程。交换 KMC 的物理时间读取事件时钟。Wang–Landau 短算例复现直方图随访问增长，需读取 `converged` 判定平坦化是否完成。Crystor 的 0D、1D、2D 算例用 `lattice_dim` 限定周期边界，进入排名前核对收敛及候选数量。

MC 读回执能量，能量以 eV/模拟胞给出。Crystor 从 `result_csp_summary.txt` 核对排名和初始对称性标签。

```{tabularcolumns} \X{43}{100}\X{57}{100}
```

| `examples/calculation_modes/` 下的目录 | 已核对的读数 |
| --- | --- |
| `mc_kmc` | `final_energy` = -13.97 |
| `mc_ga` | `final_energy` = -111.78 |
| `crystor_0D` | `dimension` = 0D，`target_count` = 1 |
| `crystor_1D` | `dimension` = 1D，`target_count` = 1 |
| `crystor_2D-quench` | `dimension` = 2D，`target_count` = 1 |
| `crystor_airss_basin_hopping` | `dimension` = 0D，`target_count` = 4 |
| `crystor_airss_staged_basin_hopping` | `dimension` = 0D，`target_count` = 4 |
| `mc_canonical` | `final_energy` = -111.78 |
| `mc_pt` | `final_energy` = -111.78，`pt_round_trips` = 0 |
| `mc_sgcmc` | `final_energy` = -112.34 |
| `mc_wang_landau` | `final_energy` = -109.99，`total_steps` = 6，`converged` = false |

<!-- tutorial-calls:start 2:examples/calculation_modes/crystor_0D/task.json -->

### crystor_0D

孤立团簇各方向均不复制。最小间距直接按笛卡尔距离检查。

$$
d_{ij}=\|\mathbf r_i-\mathbf r_j\|
$$ (eq-cluster-distance)

外接盒仅容纳团簇，改变留白体积不应改变同组成团簇的能量排序。

**运行与参数**：操作：`crystor`；输入：[task.json](../../examples/calculation_modes/crystor_0D/task.json)；完整四入口模板：`canvas --template crystor`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/crystor_0D
canvas --run task.json --result-file receipt.json
```

**输出**：从搜索摘要核对失败数、有效结构和排序，再打开实际导出的 ExtXYZ 或 POSCAR。

**结果与判读**：

归档读数为`dimension` = 0D，`target_count` = 1。

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 3:examples/calculation_modes/crystor_1D/task.json -->

### crystor_1D

一维结构只有周期轴 $\mathbf a$ 产生镜像。

$$
d_{ij}=\min_{n\in\mathbb Z}\|\mathbf r_i-\mathbf r_j+n\mathbf a\|
$$ (eq-wire-distance)

轴向边界两侧的原子可能互为近邻。横向真空不参与周期距离的最小化。

**运行与参数**：操作：`crystor`；输入：[task.json](../../examples/calculation_modes/crystor_1D/task.json)；完整四入口模板：`canvas --template crystor`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/crystor_1D
canvas --run task.json --result-file receipt.json
```

**输出**：从搜索摘要核对失败数、有效结构和排序，再打开实际导出的 ExtXYZ 或 POSCAR。

**结果与判读**：

归档读数为`dimension` = 1D，`target_count` = 1。

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 4:examples/calculation_modes/crystor_2D-quench/task.json -->

### crystor_2D-quench

二维候选仅在面内复制，弛豫时保持真空方向。用每原子面积比较面内密度。

$$
a_{\rm at}=\frac{\|\mathbf a\times\mathbf b\|}{N}
$$ (eq-area-atom)

能量接近时还需比较原子配位和层间排列。初始层群不能代替弛豫后的对称性鉴定。

**运行与参数**：操作：`crystor`；输入：[task.json](../../examples/calculation_modes/crystor_2D-quench/task.json)；本例的关键设置为 `force_tol = 0.07`。；完整四入口模板：`canvas --template crystor`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/crystor_2D-quench
canvas --run task.json --result-file receipt.json
```

**输出**：从搜索摘要核对失败数、有效结构和排序，再打开实际导出的 ExtXYZ 或 POSCAR。

**结果与判读**：

归档读数为`dimension` = 2D，`target_count` = 1。

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 5:examples/calculation_modes/crystor_airss_basin_hopping/task.json -->

### crystor_airss_basin_hopping

先扰动母体，再局部优化到相邻极小值。令 $\Delta$ 为优化后评分的增量，$\Theta>0$ 为搜索的能量尺度。

$$
p_{\rm acc}=\min(1,e^{-\Delta/\Theta})
$$ (eq-basin)

上坡接受使搜索有机会离开当前势阱。搜索温度只控制接受率。

**运行与参数**：操作：`crystor`；输入：[task.json](../../examples/calculation_modes/crystor_airss_basin_hopping/task.json)；本例的关键设置为 `search_strategy = "airss_basin_hopping"`、`force_tol = 0.02`。；完整四入口模板：`canvas --template crystor`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/crystor_airss_basin_hopping
canvas --run task.json --result-file receipt.json
```

**输出**：从搜索摘要核对失败数、有效结构和排序，再打开实际导出的 ExtXYZ 或 POSCAR。

**结果与判读**：

归档读数为`dimension` = 0D，`target_count` = 4。

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 6:examples/calculation_modes/crystor_airss_genetic/task.json -->

### crystor_airss_genetic

从已保留的候选中选择亲本，通过交叉与变异组合局部结构。子代先通过组分和距离筛选，再弛豫并按式 {eq}`eq-rank-h` 比较同组分结果。重复构型的多次出现不能当作多个独立极小值。

**运行与参数**：操作：`crystor`；输入：[task.json](../../examples/calculation_modes/crystor_airss_genetic/task.json)；本例的关键设置为 `search_strategy = "airss_genetic"`、`force_tol = 0.02`。；完整四入口模板：`canvas --template crystor`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/crystor_airss_genetic
canvas --run task.json --result-file receipt.json
```

**输出**：从搜索摘要核对失败数、有效结构和排序，再打开实际导出的 ExtXYZ 或 POSCAR。

**结果与判读**：

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 7:examples/calculation_modes/crystor_airss_pso/task.json -->

### crystor_airss_pso

对组成与原子数相容的候选，先建立原子对应，再按式 {eq}`eq-pso` 合成惯性、个体历史和群体引导三项。控制试探位移后重新弛豫，以新评分决定是否替换历史最优。

**运行与参数**：操作：`crystor`；输入：[task.json](../../examples/calculation_modes/crystor_airss_pso/task.json)；本例的关键设置为 `search_strategy = "airss_pso"`、`force_tol = 0.02`。；完整四入口模板：`canvas --template crystor`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/crystor_airss_pso
canvas --run task.json --result-file receipt.json
```

**输出**：从搜索摘要核对失败数、有效结构和排序，再打开实际导出的 ExtXYZ 或 POSCAR。

**结果与判读**：

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 8:examples/calculation_modes/crystor_airss_staged_basin_hopping/task.json -->

### crystor_airss_staged_basin_hopping

分阶段搜索先用较低代价的设置筛选候选，再以后一阶段的弛豫条件复核。式 {eq}`eq-basin` 控制势阱间移动。跨阶段排序须使用同一精度下的最终评分。

**运行与参数**：操作：`crystor`；输入：[task.json](../../examples/calculation_modes/crystor_airss_staged_basin_hopping/task.json)；本例的关键设置为 `search_strategy = "airss_staged_basin_hopping"`、`force_tol = 0.02`。；完整四入口模板：`canvas --template crystor`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/crystor_airss_staged_basin_hopping
canvas --run task.json --result-file receipt.json
```

**输出**：从搜索摘要核对失败数、有效结构和排序，再打开实际导出的 ExtXYZ 或 POSCAR。

**结果与判读**：

归档读数为`dimension` = 0D，`target_count` = 4。

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 11:examples/calculation_modes/mc_canonical/task.json -->

### mc_canonical

固定各元素数目，通过交换位点改变构型。对称提议时按式 {eq}`eq-acceptance` 接受试探，使平衡权重满足式 {eq}`eq-boltzmann`。被拒绝的步保留原构型，统计时仍占一步。

**运行与参数**：操作：`mc`；输入：[task.json](../../examples/calculation_modes/mc_canonical/task.json)；本例的关键设置为 `mc_mode = "canonical"`、`temperature_k = 600.0`、`total_steps = 6`。；完整四入口模板：`canvas --template mc`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/mc_canonical
canvas --run task.json --result-file receipt.json
```

**输出**：查看状态序列和能量或组分统计。KMC 另核对事件数及累计物理时间。

**结果与判读**：

归档读数为`final_energy` = -111.78。

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 12:examples/calculation_modes/mc_ga/task.json -->

### mc_ga

将各位点的元素占据编码成个体。固定组分时，每种元素 $s$ 的占据数满足

$$
\sum_i\mathbf1[c_i=s]=N_s
$$ (eq-ga-count)

交叉和变异后检查计数，再按能量择优保留。种群中出现的频率不代表正则系综概率。

**运行与参数**：操作：`mc`；输入：[task.json](../../examples/calculation_modes/mc_ga/task.json)；本例的关键设置为 `mc_mode = "ga"`、`temperature_k = 600.0`、`total_steps = 6`。；完整四入口模板：`canvas --template mc`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/mc_ga
canvas --run task.json --result-file receipt.json
```

**输出**：查看状态序列和能量或组分统计。KMC 另核对事件数及累计物理时间。

**结果与判读**：

归档读数为`final_energy` = -111.78。

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 13:examples/calculation_modes/mc_kmc-vacancy/task.json -->

### mc_kmc-vacancy

只在空位与允许的邻近原子间构造跳跃。热激活模型中，尝试频率 $\nu_i$ 与势垒 $E_i^\ddagger$ 决定速率。

$$
k_i=\nu_i\exp[-E_i^\ddagger/(k_BT)]
$$ (eq-vac-rate)

对前后状态的能差 $\Delta E=E_{\rm after}-E_{\rm before}$，代码采用共享过渡态能量的 BEP 近似。$E_0$ 为基准势垒，$a$ 为 BEP 参数，$E_{\min}=0.01$ eV。

$$
\begin{aligned}
E^\ddagger(\Delta E)=\max\big[&
E_{\min}+\max(0,\Delta E),\\
&E_0+\tfrac12\Delta E+(a-\tfrac12)|\Delta E|\big].
\end{aligned}
$$ (eq-kmc-bep-barrier)

相同尝试频率下，两方向速率比只取决于状态能差。

$$
\frac{k(\Delta E)}{k(-\Delta E)}=e^{-\Delta E/(k_BT)}
$$ (eq-kmc-detailed-balance)

这是当前经验事件模型的速率。已有可信迁移势垒时，按所选事件接口直接使用对应的正反势垒。

按式 {eq}`eq-event` 抽取事件，再按式 {eq}`eq-waiting` 推进时间并更新空位位置。

**运行与参数**：操作：`mc`；输入：[task.json](../../examples/calculation_modes/mc_kmc-vacancy/task.json)；本例的关键设置为 `mc_mode = "kmc"`、`temperature_k = 65.0`、`total_steps = 12`。；完整四入口模板：`canvas --template mc`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/mc_kmc-vacancy
canvas --run task.json --result-file receipt.json
```

**输出**：查看状态序列和能量或组分统计。KMC 另核对事件数及累计物理时间。

**结果与判读**：

归档记录中，最低能量（eV）为 -1.12。

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 14:examples/calculation_modes/mc_kmc/task.json -->

### mc_kmc

对当前构型列出允许事件及速率，按式 {eq}`eq-event` 选择事件。总速率越高，式 {eq}`eq-waiting` 给出的平均等待越短。计算时间平均时应以各状态停留时间加权。

**运行与参数**：操作：`mc`；输入：[task.json](../../examples/calculation_modes/mc_kmc/task.json)；本例的关键设置为 `mc_mode = "kmc"`、`temperature_k = 600.0`、`total_steps = 6`。；完整四入口模板：`canvas --template mc`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/mc_kmc
canvas --run task.json --result-file receipt.json
```

**输出**：查看状态序列和能量或组分统计。KMC 另核对事件数及累计物理时间。

**结果与判读**：

归档读数为`final_energy` = -13.97。

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 15:examples/calculation_modes/mc_pt/task.json -->

### mc_pt

两个副本在各自温度下演化。交换构型时，令 $\beta_i=1/(k_BT_i)$，由联合玻尔兹曼权重之比得到

$$
p_{\rm swap}=\min\{1,\exp[(\beta_i-\beta_j)(E_i-E_j)]\}
$$ (eq-replica)

相邻温度下能量分布重叠过小时，副本很难跨越整个温度区间。

**运行与参数**：操作：`mc`；输入：[task.json](../../examples/calculation_modes/mc_pt/task.json)；本例的关键设置为 `mc_mode = "pt"`、`temperature_k = 600.0`、`total_steps = 6`。；完整四入口模板：`canvas --template mc`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/mc_pt
canvas --run task.json --result-file receipt.json
```

**输出**：查看状态序列和能量或组分统计。KMC 另核对事件数及累计物理时间。

**结果与判读**：

归档读数为`final_energy` = -111.78，`pt_round_trips` = 0。

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 16:examples/calculation_modes/mc_sgcmc/task.json -->

### mc_sgcmc

半巨正则采样允许改变元素数目，化学势差参与接受判据。

$$
\Delta\Psi=\Delta E-\sum_s\mu_s\Delta N_s
$$ (eq-semi-grand)

对非对称提议还要乘反向与正向提议概率之比。

$$
p=\min\left[1,e^{-\Delta\Psi/(k_BT)}\frac{q(y\to x)}{q(x\to y)}\right]
$$ (eq-hastings)

纯交换不改组分，化学势项相消。

**运行与参数**：操作：`mc`；输入：[task.json](../../examples/calculation_modes/mc_sgcmc/task.json)；本例的关键设置为 `mc_mode = "sgcmc"`、`temperature_k = 600.0`、`total_steps = 6`。；完整四入口模板：`canvas --template mc`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/mc_sgcmc
canvas --run task.json --result-file receipt.json
```

**输出**：查看状态序列和能量或组分统计。KMC 另核对事件数及累计物理时间。

**结果与判读**：

归档读数为`final_energy` = -112.34。

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 17:examples/calculation_modes/mc_wang_landau/task.json -->

### mc_wang_landau

Wang–Landau 采样逐步估计各能量箱的态密度 $g$。对称提议下，访问后的更新施加在实际停留的能量箱。

$$
p=\min[1,g(E)/g(E')]
$$ (eq-wang-landau)

$$
\ln g(E_{\rm visit})\gets\ln g(E_{\rm visit})+\ln f
$$ (eq-wang-update)

每一平坦化阶段对已经访问的能箱集合 $\mathcal A$ 计算直方图平坦度。

$$
f_{\rm flat}=\frac{\min_{i\in\mathcal A}H_i}
{|\mathcal A|^{-1}\sum_{i\in\mathcal A}H_i}
$$ (eq-wang-flatness)

每隔 20 步检查一次，至少访问两个能箱才判断平坦度。分母下限 $10^{-9}$ 对非零的整数计数均值不起作用。达到阈值后 $\ln f$ 减半并清零本阶段的直方图。还应查看已访问能箱数，因为平坦度只比较已访问箱。

直方图达到平坦条件后减小修正因子 $f$。态密度整体倍数需另定归一条件。

**运行与参数**：操作：`mc`；输入：[task.json](../../examples/calculation_modes/mc_wang_landau/task.json)；本例的关键设置为 `mc_mode = "wang_landau"`、`temperature_k = 600.0`、`total_steps = 6`。；完整四入口模板：`canvas --template mc`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/mc_wang_landau
canvas --run task.json --result-file receipt.json
```

**输出**：查看状态序列和能量或组分统计。KMC 另核对事件数及累计物理时间。

**结果与判读**：

归档读数为`final_energy` = -109.99，`total_steps` = 6，`converged` = false。

结合候选构型、成分与能量判读。单条短轨迹或单次搜索只能说明本次访问到的状态。

<!-- tutorial-calls:end -->

## 优化、弹性、拉伸、滑移及过渡态

对周期体系应分别核对力与应力阈值。SOEC、TOEC 使用不同应变路线求导，先用报告的量纲区分二维与三维。拉伸和剪切按不同应变张量分别判读。GSFE 的 `relax_z` 与 `full_internal` 改变允许的自由度。NEB 用 IDPP 生成初始像，并检查 QuickMin 返回的力残差和爬坡状态。

打开归档的张量表或应力曲线。下表仅比较同一输入跨入口的匹配数值；不同模式即使在同一材料中也可能采用不同约束。

```{tabularcolumns} \X{43}{100}\X{57}{100}
```

| `examples/calculation_modes/` 下的目录 | 已核对的读数 |
| --- | --- |
| `tensile_relax-transverse` | `tensile_mode` = uniaxial，`relax_transverse` = true，能量 -0.05–-0.05 eV |
| `gsfe_full_internal` | `e0` = -35.10，`slip_area` = 5.45，`relax_mode` = full_internal |
| `gsfe_relax_z` | `e0` = -35.10，`slip_area` = 5.45，`relax_mode` = relax_z |
| `relax_variable-cell` | `final_energy` = -0.04961973，`final_fmax` = 0，`converged` = true |
| `soec_energy` | `youngs_modulus` = 5.00，`is_stable` = true |
| `tensile_shear_xy` | `tensile_mode` = shear，`relax_transverse` = false，能量 -0.05–-0.05 eV |
| `tensile_xy` | `tensile_mode` = biaxial，`relax_transverse` = false，能量 -0.05–-0.05 eV |
| `tensile_xyz` | `tensile_mode` = triaxial，`relax_transverse` = false，能量 -0.05–-0.05 eV |
| `neb_idpp-quickmin` | `forward_barrier` = 2.15，`reverse_barrier` = 2.15，`is_converged` = true |
| `toec_2d-energy` | `method` = energy，`dimension` = 2d |
| `toec_2d-stress` | `method` = stress，`dimension` = 2d |
| `toec_3d-energy` | `method` = energy，`dimension` = 3d |
| `toec_3d-stress` | `method` = stress，`dimension` = 3d |

<!-- tutorial-calls:start 9:examples/calculation_modes/gsfe_full_internal/task.json -->

### gsfe_full_internal

给定滑移量 $\mathbf u$ 后，在保持相对平移约束的允许内部自由度 $\mathcal C$ 中寻找局部极小值。

$$
E_*(\mathbf u)=\min_{\mathbf r\in\mathcal C(\mathbf u)}E(\mathbf r)
$$ (eq-slip-inner)

将弛豫能量代入式 {eq}`eq-gsfe`。不同初始构型可能落入不同局部极小值。

**运行与参数**：操作：`gsfe`；输入：[task.json](../../examples/calculation_modes/gsfe_full_internal/task.json)；本例的关键设置为 `relax_mode = "full_internal"`、`force_tol = 0.02`。；完整四入口模板：`canvas --template gsfe`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/gsfe_full_internal
canvas --run task.json --result-file receipt.json
```

**输出**：从扫掠表读取分数位移、能量和面积归一化结果。若输出层间距，一并核对其松弛趋势。

**结果与判读**：

归档读数为`e0` = -35.10，`slip_area` = 5.45，`relax_mode` = full_internal。

沿归档路径读相对能量或应力峰值，并统一归一面积、加载方向和约束。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 10:examples/calculation_modes/gsfe_relax_z/task.json -->

### gsfe_relax_z

固定面内滑移并释放法向自由度。按式 {eq}`eq-gsfe-z` 比较同一能量零点下的弛豫曲线，同时检查法向残余力。局部间距的变化可以降低堆垛排斥。

**运行与参数**：操作：`gsfe`；输入：[task.json](../../examples/calculation_modes/gsfe_relax_z/task.json)；本例的关键设置为 `relax_mode = "relax_z"`、`force_tol = 0.02`。；完整四入口模板：`canvas --template gsfe`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/gsfe_relax_z
canvas --run task.json --result-file receipt.json
```

**输出**：从扫掠表读取分数位移、能量和面积归一化结果。若输出层间距，一并核对其松弛趋势。

**结果与判读**：

归档读数为`e0` = -35.10，`slip_area` = 5.45，`relax_mode` = relax_z。

沿归档路径读相对能量或应力峰值，并统一归一面积、加载方向和约束。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 32:examples/calculation_modes/neb_idpp-quickmin/task.json -->

### neb_idpp-quickmin

用式 {eq}`eq-idpp` 避免初始路径上原子靠得过近，再以式 {eq}`eq-neb-force` 的路径力做 QuickMin 投影，见式 {eq}`eq-quickmin`。势垒只由真实势能面上的图像能量确定。

**运行与参数**：操作：`neb`；输入：[task.json](../../examples/calculation_modes/neb_idpp-quickmin/task.json)；本例的关键设置为 `optimizer_type = "quickmin"`、`force_tol = 0.03`。；完整四入口模板：`canvas --template neb`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/neb_idpp-quickmin
canvas --run task.json --result-file receipt.json
```

**输出**：依图像顺序读取相对能量和收敛残差。保留极大值附近的图像结构用于判读。

**结果与判读**：

归档读数为`forward_barrier` = 2.15，`reverse_barrier` = 2.15，`is_converged` = true。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 39:examples/calculation_modes/relax_variable-cell/task.json -->

### relax_variable-cell

固定静水外压时，把内部坐标与晶胞作为联合变量。

$$
\min_{\mathbf f,H}\big[E(\mathbf f,H)+P_{\rm ext}|\det H|\big]
$$ (eq-cell-opt)

对被放开的晶胞分量检查应力残差，对自由原子检查式 {eq}`eq-max-force`。满足其中一项仍可能留下另一类未平衡的自由度。

**运行与参数**：操作：`relax`；输入：[task.json](../../examples/calculation_modes/relax_variable-cell/task.json)；本例的关键设置为 `relax_mode = "both"`、`optimizer_type = "lbfgs"`、`force_tol = 0.0005`。；完整四入口模板：`canvas --template relax`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/relax_variable-cell
canvas --run task.json --result-file receipt.json
```

**输出**：先读弛豫报告中的终止状态和力残差，再打开导出的最终结构。

**结果与判读**：

归档读数为`final_energy` = -0.04961973，`final_fmax` = 0，`converged` = true。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 43:examples/calculation_modes/soec_energy/task.json -->

### soec_energy

将各应变路径的能量曲率按式 {eq}`eq-elastic-path` 组成线性方程组。对正负应变取偶部可消去残余应力的一次项。路径方向 $\mathbf d$ 需足以区分独立刚度分量。

**运行与参数**：操作：`soec`；输入：[task.json](../../examples/calculation_modes/soec_energy/task.json)；本例的关键设置为 `force_tol = 0.0001`。；完整四入口模板：`canvas --template soec`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/soec_energy
canvas --run task.json --result-file receipt.json
```

**输出**：打开二阶刚度矩阵和拟合报告，核对矩阵分量、单位及对称性残差。

**结果与判读**：

归档读数为`youngs_modulus` = 5.00，`is_stable` = true。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 44:examples/calculation_modes/soec_thermal_fluctuation/task.json -->

### soec_thermal_fluctuation

固定体积采样时，等温刚度包含平均瞬时切线、应力涨落和动能项。应力与能量密度使用相同单位。

$$
C^T_{IJ}=\langle C^{\rm inst}_{IJ}\rangle-\frac{V}{k_BT}\langle\delta\sigma_I\delta\sigma_J\rangle+C^{\rm kin}_{IJ}
$$ (eq-fluctuation)

在此 Cauchy 应力切线约定下，代码把动能均值修正放在法向块。将动能部分写成 Voigt 矩阵，$u=(1,1,1,0,0,0)^{\mathsf T}$。

$$
C^{\rm kin}=\frac{N_{\rm eff}k_BT}{V}\,uu^{\mathsf T}
$$ (eq-soec-kinetic-block)

固定质心时 $N_{\rm eff}=N-1$，否则为 $N$。这个外积使法向子块的非对角元也含动能贡献。若 $k_BT$ 用 eV、$V$ 用 Å³，应先换成 GPa 再加到 Cauchy 切线项。程序用同一固定体积归一应力协方差，并对输出转置对称化。

这里 $\delta\sigma$ 为构型应力相对均值的偏差。协方差项前的负号反映热涨落对响应的修正。

**运行与参数**：操作：`soec`；输入：[task.json](../../examples/calculation_modes/soec_thermal_fluctuation/task.json)；本例的关键设置为 `temperature_k = 300.0`、`timestep_fs = 1.0`。；完整四入口模板：`canvas --template soec`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/soec_thermal_fluctuation
canvas --run task.json --result-file receipt.json
```

**输出**：打开二阶刚度矩阵和拟合报告，核对矩阵分量、单位及对称性残差。 本例保存了 `result_300K_response.json`、`result_300K_sampling.json`。

**结果与判读**：

由应力涨落协方差估计弹性响应。按采样块检查协方差是否稳定，并统一温度、体积与系综后，再和应力–应变法比较。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 45:examples/calculation_modes/soec_thermal_stress_strain/task.json -->

### soec_thermal_stress_strain

在相同温度的正负应变轨迹上分别统计平衡段平均应力。

$$
C^T_{IJ}\simeq\frac{\langle\sigma_I\rangle_{+h\mathbf e_J,T}-\langle\sigma_I\rangle_{-h\mathbf e_J,T}}{2h}
$$ (eq-thermal-stiffness)

应变过小会放大统计噪声，过大则引入非线性。比较多个幅度可检查斜率稳定性。

**运行与参数**：操作：`soec`；输入：[task.json](../../examples/calculation_modes/soec_thermal_stress_strain/task.json)；本例的关键设置为 `temperature_k = 300.0`、`timestep_fs = 1.0`。；完整四入口模板：`canvas --template soec`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/soec_thermal_stress_strain
canvas --run task.json --result-file receipt.json
```

**输出**：打开二阶刚度矩阵和拟合报告，核对矩阵分量、单位及对称性残差。 本例保存了 `result_300K_sampling.json`。

**结果与判读**：

比较各应变处的热平均应力，并同时读出采样波动。若波动大于变形带来的应力差，需要先延长采样。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 50:examples/calculation_modes/tensile_relax-transverse/task.json -->

### tensile_relax-transverse

每个轴向应变下调节横向晶格，按式 {eq}`eq-transverse` 检查其剩余应力。沿这条弛豫路径应用式 {eq}`eq-peak-stress`。横向固定与自由收缩对应不同力学边界。

**运行与参数**：操作：`tensile`；输入：[task.json](../../examples/calculation_modes/tensile_relax-transverse/task.json)；本例的关键设置为 `force_tol = 0.0001`。；完整四入口模板：`canvas --template tensile`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/tensile_relax-transverse
canvas --run task.json --result-file receipt.json
```

**输出**：读取应变–应力表。峰值和对应的应变应从同一应力分量提取。

**结果与判读**：

归档读数为`tensile_mode` = uniaxial，`relax_transverse` = true，能量 -0.05–-0.05 eV。

沿归档路径读相对能量或应力峰值，并统一归一面积、加载方向和约束。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 51:examples/calculation_modes/tensile_shear_xy/task.json -->

### tensile_shear_xy

简单剪切使 $x$ 向位移随 $y$ 坐标线性增加。

$$
F=I+\gamma\,\mathbf e_x\otimes\mathbf e_y,\qquad \det F=1
$$ (eq-simple-shear)

沿路径读取剪切应力。工程剪切量 $\gamma$ 是小应变张量非对角分量的两倍。

**运行与参数**：操作：`tensile`；输入：[task.json](../../examples/calculation_modes/tensile_shear_xy/task.json)；本例的关键设置为 `force_tol = 0.0001`。；完整四入口模板：`canvas --template tensile`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/tensile_shear_xy
canvas --run task.json --result-file receipt.json
```

**输出**：读取应变–应力表。峰值和对应的应变应从同一应力分量提取。

**结果与判读**：

归档读数为`tensile_mode` = shear，`relax_transverse` = false，能量 -0.05–-0.05 eV。

沿归档路径读相对能量或应力峰值，并统一归一面积、加载方向和约束。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 52:examples/calculation_modes/tensile_xy/task.json -->

### tensile_xy

面内等双轴加载的伸长比为 $\lambda=1+\varepsilon$。固定第三轴时

$$
F=\operatorname{diag}(\lambda,\lambda,1),\qquad V/V_0=\lambda^2
$$ (eq-biaxial)

若放开第三轴，体积比还需乘该方向的实际伸长比。

**运行与参数**：操作：`tensile`；输入：[task.json](../../examples/calculation_modes/tensile_xy/task.json)；本例的关键设置为 `force_tol = 0.0001`。；完整四入口模板：`canvas --template tensile`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/tensile_xy
canvas --run task.json --result-file receipt.json
```

**输出**：读取应变–应力表。峰值和对应的应变应从同一应力分量提取。

**结果与判读**：

归档读数为`tensile_mode` = biaxial，`relax_transverse` = false，能量 -0.05–-0.05 eV。

沿归档路径读相对能量或应力峰值，并统一归一面积、加载方向和约束。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 53:examples/calculation_modes/tensile_xyz/task.json -->

### tensile_xyz

三轴等比例加载下，各方向线伸长相同。

$$
F=(1+\varepsilon)I,\qquad V/V_0=(1+\varepsilon)^3
$$ (eq-triaxial)

有限应变下体积变化不能直接取三倍工程应变。非立方晶体即使等比伸长，也可能出现不等的轴向应力。

**运行与参数**：操作：`tensile`；输入：[task.json](../../examples/calculation_modes/tensile_xyz/task.json)；本例的关键设置为 `force_tol = 0.0001`。；完整四入口模板：`canvas --template tensile`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/tensile_xyz
canvas --run task.json --result-file receipt.json
```

**输出**：读取应变–应力表。峰值和对应的应变应从同一应力分量提取。

**结果与判读**：

归档读数为`tensile_mode` = triaxial，`relax_transverse` = false，能量 -0.05–-0.05 eV。

沿归档路径读相对能量或应力峰值，并统一归一面积、加载方向和约束。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 54:examples/calculation_modes/toec_2d-energy/task.json -->

### toec_2d-energy

二维能量法采用参考面积 $A_0$。沿面内应变方向 $\mathbf d$，三阶响应由能量的三阶导数给出。

$$
\frac1{A_0}\frac{d^3 E(h\mathbf d)}{dh^3}\bigg|_0=\sum_{IJK}C_{IJK}^{2D}d_Id_Jd_K
$$ (eq-third-sheet)

使用面内 Voigt 分量，真空高度不计入材料厚度。

**运行与参数**：操作：`toec`；输入：[task.json](../../examples/calculation_modes/toec_2d-energy/task.json)；完整四入口模板：`canvas --template toec`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/toec_2d-energy
canvas --run task.json --result-file receipt.json
```

**输出**：打开三阶弹性拟合结果，分别读取张量分量、误差和应力或能量数据。

**结果与判读**：

归档读数为`method` = energy，`dimension` = 2d。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 55:examples/calculation_modes/toec_2d-stress/task.json -->

### toec_2d-stress

将式 {eq}`eq-pk2` 中的应力换成面内力每单位长度，按式 {eq}`eq-third-stress` 拟合二次系数。正负应变组合见式 {eq}`eq-third-path`。二维刚度的单位为 N/m，转换时保持参考面积一致。

**运行与参数**：操作：`toec`；输入：[task.json](../../examples/calculation_modes/toec_2d-stress/task.json)；完整四入口模板：`canvas --template toec`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/toec_2d-stress
canvas --run task.json --result-file receipt.json
```

**输出**：打开三阶弹性拟合结果，分别读取张量分量、误差和应力或能量数据。

**结果与判读**：

归档读数为`method` = stress，`dimension` = 2d。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 56:examples/calculation_modes/toec_3d-energy/task.json -->

### toec_3d-energy

三维能量法按式 {eq}`eq-toec` 以参考体积归一。取正负应变的奇部后先扣除初始应力的一次贡献，再从式 {eq}`eq-third-path` 的三次项求解独立分量。

**运行与参数**：操作：`toec`；输入：[task.json](../../examples/calculation_modes/toec_3d-energy/task.json)；完整四入口模板：`canvas --template toec`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/toec_3d-energy
canvas --run task.json --result-file receipt.json
```

**输出**：打开三阶弹性拟合结果，分别读取张量分量、误差和应力或能量数据。

**结果与判读**：

归档读数为`method` = energy，`dimension` = 3d。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 57:examples/calculation_modes/toec_3d-stress/task.json -->

### toec_3d-stress

对每条变形路径，将当前构型的 Cauchy 应力按式 {eq}`eq-pk2` 拉回参考构型。式 {eq}`eq-third-path` 对三维同样成立，此时各分量按体积归一，拟合量具有压力单位。

**运行与参数**：操作：`toec`；输入：[task.json](../../examples/calculation_modes/toec_3d-stress/task.json)；完整四入口模板：`canvas --template toec`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/toec_3d-stress
canvas --run task.json --result-file receipt.json
```

**输出**：打开三阶弹性拟合结果，分别读取张量分量、误差和应力或能量数据。

**结果与判读**：

归档读数为`method` = stress，`dimension` = 3d。

<!-- tutorial-calls:end -->

## 声子、反折叠及有限温力常数

导入 IFC 时先核对元素顺序、原胞、采样超胞。群速度、ADP、不可约表示和投影分别位于本模式产生的报告中。TDEP 用同一输出区分拟合残差与动量空间色散。SSCHA 的短算例在设置的频率容差下收敛后提取 IFC3，再生成散射表。

声子零点能采用 eV/输入胞。保留归档频率表与模式专用报告，核对积分 DOS 时使用报告中的模式数。

```{tabularcolumns} \X{43}{100}\X{57}{100}
```

| `examples/calculation_modes/` 下的目录 | 已核对的读数 |
| --- | --- |
| `phonon_adp` | `zpe_ev` = 0.01 |
| `phonon_tdep-md` | `zpe_ev` = 0.01，`temperature_k` = 15 |
| `phonon_tdep-stochastic` | `zpe_ev` = 0.01，`temperature_k` = 15 |
| `unfolding_dos` | `zpe_ev` = 0.01 |
| `anharmonic_rta` | `mean_phase_space` = 0.49 |
| `phonon_external-ifc` | `zpe_ev` = 0.05 |
| `phonon_velocity-projection` | `zpe_ev` = 0.01 |
| `phonon_wang-nac` | `zpe_ev` = 0.05 |
| `sscha_converged-ifc3` | `temperature_k` = 20，`converged` = true，`iterations_completed` = 2 |

<!-- tutorial-calls:start 0:examples/calculation_modes/anharmonic_rta/task.json -->

### anharmonic_rta

在式 {eq}`eq-rta` 的独立模近似下，对单位方向 $\mathbf n$ 投影热导张量。

$$
\kappa_{\mathbf n}=\mathbf n^{\mathsf T}\boldsymbol\kappa\mathbf n
$$ (eq-direction-kappa)

每个模式的方向权重含群速度投影的平方。若额外考虑漫反射边界，平均自由程尺度 $L$ 给出附加逆寿命。

$$
\tau_{\lambda,B}^{-1}=|\mathbf v_\lambda|/L
$$ (eq-boundary-rate)

**运行与参数**：操作：`anharmonic`；输入：[task.json](../../examples/calculation_modes/anharmonic_rta/task.json)；本例的关键设置为 `qpoint_mesh = [3, 3, 3]`。；完整四入口模板：`canvas --template anharmonic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/anharmonic_rta
canvas --run task.json --result-file receipt.json
```

**输出**：读取按温度及模式组织的散射结果和热导率。先确认计算所用的积分及 BTE 分支。

**结果与判读**：

归档读数为`mean_phase_space` = 0.49。

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 33:examples/calculation_modes/phonon_adp/task.json -->

### phonon_adp

谐近似下，原子 $a$ 的位移协方差由稳定振动模加权求和。

$$
U_{a,\alpha\beta}=\frac{\hbar}{2m_a}\sum_{\mathbf q s}\frac{w_{\mathbf q}}{\omega_{\mathbf q s}}\coth\frac{\hbar\omega_{\mathbf q s}}{2k_BT}\operatorname{Re}(e_{a\alpha}e_{a\beta}^*)
$$ (eq-adp)

对角元是均方位移。低频项权重大，平移零模不能作为有限频率振子直接求和。

**运行与参数**：操作：`phonon`；输入：[task.json](../../examples/calculation_modes/phonon_adp/task.json)；本例的关键设置为 `qpoint_mesh = [4, 4, 4]`。；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/phonon_adp
canvas --run task.json --result-file receipt.json
```

**输出**：读取声子频率及波矢。计算投影、DOS 或位移时，核对相应输出的数据列和单位。

**结果与判读**：

归档读数为`zpe_ev` = 0.01。

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 34:examples/calculation_modes/phonon_external-ifc/task.json -->

### phonon_external-ifc

外部力常数替代有限位移提取步骤。将超胞索引映射到原胞原子和镜像后，按式 {eq}`eq-dynamical` 组装矩阵。先检查式 {eq}`eq-asr`，再用式 {eq}`eq-eigen-residual` 核对本征对。

**运行与参数**：操作：`phonon`；输入：[task.json](../../examples/calculation_modes/phonon_external-ifc/task.json)；本例的关键设置为 `qpoint_mesh = [4, 4, 4]`。；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/phonon_external-ifc
canvas --run task.json --result-file receipt.json
```

**输出**：读取声子频率及波矢。计算投影、DOS 或位移时，核对相应输出的数据列和单位。

**结果与判读**：

归档读数为`zpe_ev` = 0.05。

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 35:examples/calculation_modes/phonon_tdep-md/task.json -->

### phonon_tdep-md

从目标温度下的平衡轨迹提取同一帧的位移与力，按式 {eq}`eq-tdep` 求有效二阶力常数。跨边界位移必须对应同一个参考位点，连续帧的相关性会降低有效样本数。

**运行与参数**：操作：`phonon`；输入：[task.json](../../examples/calculation_modes/phonon_tdep-md/task.json)；本例的关键设置为 `phonon_method = "tdep"`、`tdep_mode = "md"`、`temperature_k = 15.0`、`qpoint_mesh = [3, 3, 3]`。；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/phonon_tdep-md
canvas --run task.json --result-file receipt.json
```

**输出**：读取声子频率及波矢。计算投影、DOS 或位移时，核对相应输出的数据列和单位。 本例保存了 `tdep_sampling_plots.json`。

**结果与判读**：

归档读数为`zpe_ev` = 0.01，`temperature_k` = 15。

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 36:examples/calculation_modes/phonon_tdep-stochastic/task.json -->

### phonon_tdep-stochastic

以试探振动模型抽取热位移，再为每个构型计算原子力。拟合目标仍是式 {eq}`eq-tdep`，与轨迹方案的差别在于位移分布由试探模型决定。低频模的振幅尤其影响拟合。

**运行与参数**：操作：`phonon`；输入：[task.json](../../examples/calculation_modes/phonon_tdep-stochastic/task.json)；本例的关键设置为 `phonon_method = "tdep"`、`tdep_mode = "stochastic"`、`temperature_k = 15.0`、`qpoint_mesh = [3, 3, 3]`。；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/phonon_tdep-stochastic
canvas --run task.json --result-file receipt.json
```

**输出**：读取声子频率及波矢。计算投影、DOS 或位移时，核对相应输出的数据列和单位。

**结果与判读**：

归档读数为`zpe_ev` = 0.01，`temperature_k` = 15。

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 37:examples/calculation_modes/phonon_velocity-projection/task.json -->

### phonon_velocity-projection

群速度来自角频率对笛卡尔波矢的导数。选定原子组 $A$ 的谱权重则来自质量加权本征矢。

$$
\mathbf v_{\mathbf q s}=\nabla_{\mathbf q}\omega_{\mathbf q s}
$$ (eq-group-speed)

对正频、非简并模式，按当前 Bloch 约定求动力学矩阵梯度，Hellmann–Feynman 形式为

$$
v_{\nu,a}=\frac{e_\nu^\dagger(\partial_{q_a}D)e_\nu}{2\omega_\nu}
$$ (eq-phonon-hf-velocity)

上式的 $D$ 已转为角频率平方。程序内部直接对 eV/(amu Å²) 的矩阵求导，采用 {eq}`eq-phonon-velocity-units` 转成 m/s。若研究简并子空间沿 $\hat n$ 的分裂斜率，可以在其子空间 $U$ 内对角化方向导数。

$$
V_{\hat n}=\frac{U^\dagger(\hat n\cdot\nabla_{\mathbf q}D)U}{2\omega_0}
$$ (eq-phonon-velocity-subspace)

写成可与源码逐项核对的单位形式。$D_{\rm raw}$ 用 eV/(amu Å²)，$\lambda_\nu$ 是其正本征值，$c_\nu=15.6333023$ 为从 $\sqrt{\lambda_\nu}$ 到 THz 数值的系数，$\mathbf q_{\rm cart}$ 以 Å⁻¹ 数值代入并已含 $2\pi$。

$$
v_{\nu,a}\,[{\rm m/s}]=
(2\pi\,100\,c_\nu)\,
\frac{\operatorname{Re}(e_\nu^\dagger\partial_{q_a}D_{\rm raw}\,e_\nu)}
{2\sqrt{\lambda_\nu}} .
$$ (eq-phonon-velocity-units)

常规路径速度接口在 $\|\mathbf q_{\rm cart}\|<10^{-12}$ Å⁻¹ 时整行置零。其他波矢的非正频和不超过 $10^{-8}$ THz 的模式同样置零。
方向声速例程另在单位方向 $\hat n$ 的两侧取样。取两侧排序后的前三支稳定低频模，扣掉非负的 Γ 截距估计。

$$
v_j=(2\pi\,100)\,
\frac{\nu_j(dq\hat n)+\nu_j(-dq\hat n)-2\max(\nu_j(0),0)}{2dq}.
$$ (eq-phonon-directional-sound)

普通频率用 THz、步长用 Å⁻¹，速度单位 m/s。若两侧前三支出现非正频，或 Γ 有明显虚频，例程会拒绝输出。方向平均速度采用

$$
\bar v_{\rm s}=\left(\frac{3}{\sum_{j=1}^3 v_j^{-3}}\right)^{1/3}.
$$ (eq-phonon-sound-inverse-cubic)

报告的纵、横声速标签是按值排序的约定。各向异性下仍须用振型确定极化。

这是正频简并模沿某一方向分裂的解析关系。路径速度使用求解器当时给出的本征矢，简并处逐支值会依赖基底。非谐热导先用 $[1,2,3]\cdot\nabla D$ 在简并组内选基底，再在同一基底上取三个轴向的期望值。Γ 点的方向声速由另一套差分求得。

$$
p_A(\mathbf q,s)=\sum_{a\in A,\alpha}|e_{a\alpha}(\mathbf q,s)|^2
$$ (eq-atom-weight)

完整原子组的权重为 1。投影权重表示振动参与程度，群速度属于整个模式。

**运行与参数**：操作：`phonon`；输入：[task.json](../../examples/calculation_modes/phonon_velocity-projection/task.json)；本例的关键设置为 `qpoint_mesh = [4, 4, 4]`。；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/phonon_velocity-projection
canvas --run task.json --result-file receipt.json
```

**输出**：读取声子频率及波矢。计算投影、DOS 或位移时，核对相应输出的数据列和单位。

**结果与判读**：

归档读数为`zpe_ev` = 0.01。

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 38:examples/calculation_modes/phonon_wang-nac/task.json -->

### phonon_wang-nac

Wang 方法将式 {eq}`eq-nac` 的长程电场贡献纳入力常数插值。靠近 Γ 点时，沿给定方向的纵向模式可出现额外恢复力。晶胞、电荷张量和介电张量必须在相同坐标系下表示。

**运行与参数**：操作：`phonon`；输入：[task.json](../../examples/calculation_modes/phonon_wang-nac/task.json)；本例的关键设置为 `qpoint_mesh = [4, 4, 4]`。；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/phonon_wang-nac
canvas --run task.json --result-file receipt.json
```

**输出**：读取声子频率及波矢。计算投影、DOS 或位移时，核对相应输出的数据列和单位。

**结果与判读**：

归档读数为`zpe_ev` = 0.05。

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 46:examples/calculation_modes/sscha_converged-ifc3/task.json -->

### sscha_converged-ifc3

自洽迭代先更新式 {eq}`eq-effective-ifc` 的谐参考，再从收敛采样中估计三阶响应。式 {eq}`eq-ifc3-force` 给出其对力的最低阶非线性贡献。检查三阶结果时应单独比较样本数对统计误差的影响。

**运行与参数**：操作：`sscha`；输入：[task.json](../../examples/calculation_modes/sscha_converged-ifc3/task.json)；本例的关键设置为 `temperature_k = 20.0`、`qpoint_mesh = [3, 3, 3]`。；完整四入口模板：`canvas --template sscha`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/sscha_converged-ifc3
canvas --run task.json --result-file receipt.json
```

**输出**：读取有效力常数和迭代诊断，从频率更新和收敛标志判断是否达到本例阈值。

**结果与判读**：

归档读数为`temperature_k` = 20，`converged` = true，`iterations_completed` = 2。

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 59:examples/calculation_modes/unfolding_dos/task.json -->

### unfolding_dos

先按式 {eq}`eq-project` 求各超胞模在原胞波矢上的权重，再按式 {eq}`eq-unfold-dos` 做全区积分。总权重应按式 {eq}`eq-trace` 检查，空位会减少可投影的自由度。

**运行与参数**：操作：`unfolding`；输入：[task.json](../../examples/calculation_modes/unfolding_dos/task.json)；本例的关键设置为 `qpoint_mesh = [4, 4, 4]`。；完整四入口模板：`canvas --template unfolding`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/unfolding_dos
canvas --run task.json --result-file receipt.json
```

**输出**：读取谱矩阵的波矢、频率及其权重。核查投影总权重和谱图的单位。

**结果与判读**：

归档读数为`zpe_ev` = 0.01。

在相同结构、波矢和模式下比较频率与谱权重。定量对照还要使用相同的网格、边界和温度设置。

**补充说明**：比较频率和谱权重前先对齐结构、波矢及网格。涉及收敛时，另行改变超胞或采样密度并比较同一分支。

<!-- tutorial-calls:end -->

## 微调及固液共存的读数

微调算例使用本目录提供的初始 MACE 模型及二聚体标签。训练报告中应检查可训练模型、验证误差与比较过的预测。共存算例逐条施加稳态判据，接受的副本数决定能否报告熔点。

本例的共存结果仍未解析，不能从两端运行成功推断熔点。

```{tabularcolumns} \X{43}{100}\X{57}{100}
```

| `examples/calculation_modes/` 下的目录 | 已核对的读数 |
| --- | --- |
| `train_finetune` | `is_finetune` = true |
| `coexistence_melt-bracket` | `melting_status` = unresolved，`accepted_replicas` = 0 |

[算例及共享模型说明](../../examples/calculation_modes/README.md)

<!-- tutorial-calls:start 1:examples/calculation_modes/coexistence_melt-bracket/task.json -->

### coexistence_melt-bracket

每个温度分别用式 {eq}`eq-front-fit` 拟合界面移动速度。按式 {eq}`eq-bracket` 用稳定生长和熔化两端夹定区间。若某端方向在误差范围内不能确定，需保留未定状态。

**运行与参数**：操作：`coexistence`；输入：[task.json](../../examples/calculation_modes/coexistence_melt-bracket/task.json)；本例的关键设置为 `timestep_fs = 8.0`。；完整四入口模板：`canvas --template coexistence`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/coexistence_melt-bracket
canvas --run task.json --result-file receipt.json
```

**输出**：读界面诊断中的增长速度及置信区间，核对两端是否分别进入固化和熔化状态。

**结果与判读**：

归档读数为`melting_status` = unresolved，`accepted_replicas` = 0。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 40:examples/calculation_modes/single_point_meam/task.json -->

### single_point_meam

MEAM 用局域背景密度决定嵌入能，并对邻居间作用施加环境屏蔽，见式 {eq}`eq-meam`。单点计算固定坐标，按式 {eq}`eq-force` 检查该环境下的能量梯度。

**运行与参数**：操作：`single_point`；输入：[task.json](../../examples/calculation_modes/single_point_meam/task.json)；完整四入口模板：`canvas --template single_point`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/single_point_meam
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

比较同晶胞同势参数下的总能、力和应力。换晶胞大小后，能量先转为每原子，并按原子索引对照受力。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 41:examples/calculation_modes/single_point_sw/task.json -->

### single_point_sw

按式 {eq}`eq-sw` 分别累计两体和三体项。即使第一近邻距离不变，键角偏离四面体角也会使式 {eq}`eq-sw-angle` 增大，改变单点能量与力。

**运行与参数**：操作：`single_point`；输入：[task.json](../../examples/calculation_modes/single_point_sw/task.json)；完整四入口模板：`canvas --template single_point`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/single_point_sw
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

在同一 Si SW 参数和结构下，另有 **−34.62 eV/胞** 的独立计算基准。核对时同时比对原子力及应力。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 42:examples/calculation_modes/single_point_tersoff/task.json -->

### single_point_tersoff

按式 {eq}`eq-tersoff` 为每个有向键计算环境依赖的键级。第三个原子移动可改变该键的吸引强度，求力时还需对键级的坐标依赖求导。

**运行与参数**：操作：`single_point`；输入：[task.json](../../examples/calculation_modes/single_point_tersoff/task.json)；完整四入口模板：`canvas --template single_point`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/single_point_tersoff
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

在同一 Si Tersoff 参数和结构下，另有 **−36.99 eV/胞** 的独立计算基准。更换势后，应先对齐参数和结构再解释能量。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 47:examples/calculation_modes/surface_convergence_Al/task.json -->

### surface_convergence_Al

逐步增加板层厚度或真空宽度，固定另一变量。对相邻设置按同一体相参考求表面能差。

$$
\delta_n=|\gamma_n-\gamma_{n-1}|
$$ (eq-slab-change)

增加厚度检验两表面间的耦合，增加真空检验周期镜像间的作用。两种误差应分别检查。

**运行与参数**：操作：`surface`；输入：[task.json](../../examples/calculation_modes/surface_convergence_Al/task.json)；本例的关键设置为 `surface_type = "convergence"`、`force_tol = 1e-05`。；完整四入口模板：`canvas --template surface`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/surface_convergence_Al
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `result_surface.json`。

**结果与判读**：

用同一晶面的相邻层数和真空点比较表面能，逐步增厚后的平台比单一板层的总能更能判断收敛。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 48:examples/calculation_modes/surface_energy_Al/task.json -->

### surface_energy_Al

从板层总能扣除等原子数的体相能，再按式 {eq}`eq-surface` 除以暴露表面的总面积。若两侧终止不同，该差值只能约束两面能量之和。

**运行与参数**：操作：`surface`；输入：[task.json](../../examples/calculation_modes/surface_energy_Al/task.json)；本例的关键设置为 `surface_type = "energy"`、`force_tol = 1e-05`。；完整四入口模板：`canvas --template surface`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/surface_energy_Al
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `result_surface.json`。

**结果与判读**：

以相同体相化学势和面积基准比较三个低指数面的能量顺序。Wulff 构形的面面积变化需要在同一套单面能定义下判读。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 49:examples/calculation_modes/surface_stress_Al/task.json -->

### surface_stress_Al

将体相应力与体积的乘积旋转到板层基底并按原子数配比扣除。令 $W$ 表示应力乘体积，$R$ 的列为板层基向量，$A$ 为单面面积。

$$
f_{\alpha\beta}^{\rm sum}=\frac{[W_{\rm slab}-(N_{\rm slab}/N_{\rm bulk})R^{\mathsf T}W_{\rm bulk}R]_{\alpha\beta}}{A}
$$ (eq-surface-stress)

仅保留面内分量。该口径给出两面合计值，等价表面的单面值还要除以二。

**运行与参数**：操作：`surface`；输入：[task.json](../../examples/calculation_modes/surface_stress_Al/task.json)；本例的关键设置为 `surface_type = "stress"`、`force_tol = 1e-05`。；完整四入口模板：`canvas --template surface`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/surface_stress_Al
canvas --run task.json --result-file receipt.json
```

**输出**：从 `receipt.json` 查看计算数据和产物路径。 本例保存了 `result_surface.json`。

**结果与判读**：

先扣除体相贡献，再按对称薄板的两个表面归一。随层数和真空间隔的变化可用于判断薄板耦合。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 58:examples/calculation_modes/train_finetune/task.json -->

### train_finetune

从预训练参数开始，按式 {eq}`eq-loss` 计算目标数据上的损失，再按式 {eq}`eq-train-step` 更新可训练部分。验证时保留相同构型划分，分别比较每原子能量偏差和式 {eq}`eq-force-rmse` 的力误差。

**运行与参数**：操作：`train`；输入：[task.json](../../examples/calculation_modes/train_finetune/task.json)；完整四入口模板：`canvas --template train`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/train_finetune
canvas --run task.json --result-file receipt.json
```

**输出**：打开训练摘要、损失记录和导出的势文件。用分配清单核对训练与验证构型。

**结果与判读**：

归档读数为`is_finetune` = true。

<!-- tutorial-calls:end -->

