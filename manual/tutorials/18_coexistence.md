# 18 · Ar 固液界面及熔化区间诊断

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`coexistence` · 等级：Tier 2 专题进阶 · 算例：`examples/coexistence_Ar`**

## 1. 功能用途与物理直觉

直接把一块完美晶体加热到熔化往往会严重**过热**（缺少形核中心，测出的表观熔点偏高 20.00%–30.00%）；反过来直接冷却液体又容易过冷或玻璃化。**固液直接共存法**（direct coexistence）绕开形核势垒：在长方体周期盒里预置一半固体、一半液体，让两个界面面对面竞争。在固定外压下，若设定温度 $T > T_m$，液相吞噬固相（界面向内退缩，速度为负）；若 $T < T_m$，固相生长（界面向外推进，速度为正）。通过在冷热两端找到符号相反的稳态速度，就能把热力学熔点 $T_m$ 夹逼出来。

本例用 640 原子的 fcc Ar (100) 长盒与能量平移 LJ 势演示 `coexistence` 流程，重点不在“凑出一个数字”，而在教会你如何**严格筛除暂态漂移和噪声假信号**——宁可诚实地保留 `unresolved`，也不把未稳态的短轨迹报成收敛熔点。

```{tabularcolumns} \X{26}{100}\X{30}{100}\X{44}{100}
```

| 诊断阶段 | 你要排查的问题 | CANVAS 的判定输出 |
| --- | --- | --- |
| 制备与温压质控 | 半盒熔化后重结晶/全熔，或控温控压未达标 | `preparation_failures`、`thermodynamic_status` |
| 单轨迹稳态检验 | 前后半窗速度是否一致、界面参考是否丢失 | `stationarity_status`（`steady` / `nonstationary` / `insufficient_data`） |
| 多副本夹逼统计 | 低温端/高温端各是否有 $\ge 3$ 条有效稳态副本且 CI 不跨零 | `melting_status`、`bracket_k`、`melting_temperature_k` |

## 2. 算法原理与三态稳态判据

### 2.1 双界面定位与晶格漂移扣除

模拟保持面内晶格固定，仅沿第三晶格矢量执行法向恒压。程序按局域有序度切分周期分箱，定位固相左右两个边界。为防止整块固体刚体飘移或局部法向弹性伸缩伪造出“虚假生长速度”，每侧都在参考区内挑选相邻两帧始终处于固态的相同原子，按距界面深度作局部线性拟合，并外推到界面位置扣除晶格漂移。

对左右两面分别以**向外为正**，用两帧平均盒高 $\bar h_j$ 把周期分数位移换算为 Å：

$$
\Delta s_{j,\pm}=\pm\bar h_j\,
\operatorname{wrap}_{[-1/2,\,1/2]}
(e_{j+1,\pm}-e_{j,\pm}-d_{j,\pm}).
$$ (eq-coexistence-drift)

其中 $e_{j,\pm}$ 为第 $j$ 帧界面分数坐标，$d_{j,\pm}$ 为该间隔内当地固体的分数漂移。参考区从界面向内两个分箱宽度处起，最多向内延伸 `2 × site_cutoff` 直至固相中心；该侧至少需要 4 个持续固态原子且法向中点深度跨度达到 `1` 个分箱（否则界面跟踪终止并写入 `stop_reason`）。

累计位移 $s(t)$ 在预设 `fit_window_ps` 内按最小二乘直线拟合成单侧斜率（位移用 Å、时间用 ps 时，乘 100 换算为 m/s）：

$$
v_{\mathrm{side}}=\frac{\sum_i(t_i-\bar t)(s_i-\bar s)}{\sum_i(t_i-\bar t)^2}
$$ (eq-front-fit)

再取两侧平均速度：

$$
v=\frac{v_L+v_R}{2}
$$ (eq-front-speed)

### 2.2 轨迹内相关方差与三态稳态筛选

早期弛豫经常出现快速重排的暂态斜率。为了避免“挑一条看着顺眼的直线就当稳态”，程序对每一侧界面分别计算全窗 $v$、前半窗 $v_{\rm e}$、后半窗 $v_{\rm l}$ 三个速度对比：

$$
d=(v_{\rm l}-v_{\rm e},\ v_{\rm e}-v,\ v_{\rm l}-v).
$$ (eq-coexistence-window-contrasts)

设 $x_i = t_i - \bar t$（时间 ps、位移 Å），OLS 速度可写成连续位移增量的线性组合，第 $j$ 个增量的权重为：

$$
w_j=-100\,\frac{\sum_{i=0}^j x_i}{\sum_i x_i^2}.
$$ (eq-coexistence-increment-weights)

对短窗或非等间隔采样，位移增量具有时间自相关性，不能直接套用独立同分布误差棒。记 $m_j$ 为增量中点时间，$s_j$ 为对比权重乘去趋势后的残差增量，$b$ 为 Bartlett 带宽（取典型步长乘 $\sqrt{N_{\rm short}}$ 与较短半窗时长 $1/3$ 中的较小者），核心方差估计为：

$$
\widehat V=\max\left[
\sum_j s_j^2,\;
\sum_{j,k}\left(1-\frac{|m_j-m_k|}{b}\right)_+s_js_k
\right].
$$ (eq-coexistence-bartlett-variance)

实现还叠加有限样本方差修正与同时临界值；规则长窗采用平滑权重的长程增量协方差估计同时半宽。设 $h_0$ 为全窗速度同时区间半宽、$h_j$ 为对比差半宽，$a$ 与 $r$ 为绝对容差（`steady_velocity_tolerance_m_s`，默认 `1.00` m/s）和相对容差（`steady_velocity_relative_tolerance`，默认 `0.25`），则容差下界与上界为：

$$
\begin{aligned}
\ell&=\max\!\bigl(a,r\max(0,|v|-h_0)\bigr),\\
u&=\max\!\bigl(a,r(|v|+h_0)\bigr).
\end{aligned}
$$ (eq-coexistence-tolerance-bounds)

程序按以下**三态准则**分类（$\epsilon$ 为浮点比较余量）：
- **`steady`**：两侧全部三个对比都满足：

  $$
  |d_j|+h_j\le\ell+\epsilon .
  $$ (eq-coexistence-steady-test)

- **`nonstationary`**：任一侧存在对比满足 $|d_j| - h_j > u + \epsilon$（不确定区间完全落在容差外）。
- **`insufficient_data`**：介于两者之间的重叠区、半窗不足 3 帧、存在超过窗长 $1/4$ 的采样空档，或拟合窗内参考区丢失。

### 2.3 多副本置信区间与熔点线性过零

只有同时通过温压质控与 `steady` 筛选的独立副本，才能进入熔点统计。某一温度下若有 $n \ge 3$ 条有效副本（均值 $\bar v$、样本标准差 $s_v$），用 Student $t$ 区间判断符号：

$$
I_{95}=\bar v\ \pm\ t_{0.975,n-1}\frac{s_v}{\sqrt n}.
$$ (eq-coexistence-replica-ci)

要求低温端 $T_{\rm lo}$ 的置信下界严格为正、高温端 $T_{\rm hi}$ 的置信上界严格为负，且 $T_{\rm lo} < T_{\rm hi}$ 时，才用线性过零估计熔点：

$$
T_m=T_{\rm lo}+(T_{\rm hi}-T_{\rm lo})\frac{v_{\rm lo}}{v_{\rm lo}-v_{\rm hi}}.
$$ (eq-coexistence-zero-cross)

不确定区间则通过两侧分别重采样得到，仅使用仍能成功夹定过零的样本并同步报告可夹定比例。

## 3. 操作步骤

### 3.1 输入文件与参数差异表

进入算例目录；配置见[同例 JSON](../../examples/coexistence_Ar/manual/task.json)和[同例 INI](../../examples/coexistence_Ar/manual/task.in)，结构见[initial.POSCAR](../../examples/coexistence_Ar/initial.POSCAR)。

```bash
cd examples/coexistence_Ar/manual
```

对照 `src/coexistence/schema.py`，本例相对于默认值的核心调整如下：

```{tabularcolumns} \X{30}{100}\X{19}{100}\X{17}{100}\X{34}{100}
```

| 参数 | schema 默认值 | 本例值 | 实操含义 |
| --- | --- | --- | --- |
| `temperature_grid_k` | `[70, 85, 100]` | `[65, 90]` | 待测冷热温度点（K），均须低于制备熔化温浴 |
| `melting_prepare_temperature_k` | `160.0` | `500.0` | 高温快速熔化半盒的温浴温度（K） |
| `timestep_fs` | `2.0` | `8.0` | 较粗步长用于短演示；正式研究请收紧至 `2.0`–`4.0` fs |
| `production_steps` / `trajectory_interval` | `5000` / `25` | `1000` / `20` | 总生产时长 `8.00 ps`，每 `0.16 ps` 存 1 帧（共 51 帧） |
| `site_cutoff` | `4.5` | `4.8` | 固液局域有序度近邻判定截断（Å） |
| `fit_window_ps` | `[2.0, 9.0]` | `[1.6, 8.0]` | schema 要求窗口内至少包含 6 个采样点 |
| `replicas` | `3` | `3` | 每温度独立制备副本数（统计 CI 最低要求 3） |

<!-- primary-four:start -->

### 3.2 INI 调用

将以下输入保存为 `task.in`，或使用算例目录中的同名文件。

```ini
[SYSTEM]
task_type = 'coexistence'
input_structure = '../initial.POSCAR'
pbc_dimension = 3

[POTENTIAL]
potential_type = 'lj'
lj_epsilon = 0.01032
lj_sigma = 3.405
lj_cutoff = 8.5125

[COEXISTENCE]
temperature_grid_k = [65, 90]
melting_prepare_temperature_k = 500
timestep_fs = 8.0
taut_fs = 800.0
taup_fs = 1800.0
solid_equil_steps = 350
melt_steps = 650
cool_steps = 120
settle_steps = 100
production_steps = 1000
trajectory_interval = 20
site_cutoff = 4.8
fit_window_ps = [1.6, 8.0]
replicas = 3
output_directory = 'results'

[EXECUTION]
cpu_threads = 1
```

```bash
canvas task.in --result-file receipt.json
```

### 3.3 直接命令行

```bash
canvas --task coexistence \
  '--system.input-structure="../initial.POSCAR"' \
  --system.pbc-dimension=3 \
  '--potential.potential-type="lj"' \
  --potential.lj-epsilon=0.01032 \
  --potential.lj-sigma=3.405 \
  --potential.lj-cutoff=8.5125 \
  '--coexistence.temperature-grid-k=[65,90]' \
  --coexistence.melting-prepare-temperature-k=500 \
  --coexistence.timestep-fs=8.0 \
  --coexistence.taut-fs=800.0 \
  --coexistence.taup-fs=1800.0 \
  --coexistence.solid-equil-steps=350 \
  --coexistence.melt-steps=650 \
  --coexistence.cool-steps=120 \
  --coexistence.settle-steps=100 \
  --coexistence.production-steps=1000 \
  --coexistence.trajectory-interval=20 \
  --coexistence.site-cutoff=4.8 \
  '--coexistence.fit-window-ps=[1.6,8.0]' \
  --coexistence.replicas=3 \
  '--coexistence.output-directory="results"' \
  --execution.cpu-threads=1 \
  --result-file receipt.json
```

### 3.4 JSON 调用

```json
{
  "schema_version": "1.0",
  "system": {
    "task_type": "coexistence",
    "input_structure": "../initial.POSCAR",
    "pbc_dimension": 3
  },
  "potential": {
    "potential_type": "lj",
    "lj_epsilon": 0.01032,
    "lj_sigma": 3.405,
    "lj_cutoff": 8.5125
  },
  "coexistence": {
    "temperature_grid_k": [65, 90],
    "melting_prepare_temperature_k": 500,
    "timestep_fs": 8.0,
    "taut_fs": 800.0,
    "taup_fs": 1800.0,
    "solid_equil_steps": 350,
    "melt_steps": 650,
    "cool_steps": 120,
    "settle_steps": 100,
    "production_steps": 1000,
    "trajectory_interval": 20,
    "site_cutoff": 4.8,
    "fit_window_ps": [1.6, 8.0],
    "replicas": 3,
    "output_directory": "results"
  },
  "execution": {"cpu_threads": 1}
}
```

```bash
canvas --run task.json --result-file receipt.json
```

### 3.5 Python API

保存为 `tutorial.py` 后运行 `python tutorial.py`。

```python
from pathlib import Path

from canvas.cli import run_task

result = run_task(
    'coexistence',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': '../initial.POSCAR', 'pbc_dimension': 3},
    potential={'potential_type': 'lj',
     'lj_epsilon': 0.01032,
     'lj_sigma': 3.405,
     'lj_cutoff': 8.5125},
    coexistence={'temperature_grid_k': [65, 90],
     'melting_prepare_temperature_k': 500,
     'timestep_fs': 8.0,
     'taut_fs': 800.0,
     'taup_fs': 1800.0,
     'solid_equil_steps': 350,
     'melt_steps': 650,
     'cool_steps': 120,
     'settle_steps': 100,
     'production_steps': 1000,
     'trajectory_interval': 20,
     'site_cutoff': 4.8,
     'fit_window_ps': [1.6, 8.0],
     'replicas': 3,
     'output_directory': 'results'},
    execution={'cpu_threads': 1},
)
print(result["status"])
```

<!-- primary-four:end -->

## 4. 输出文件核查表

```{tabularcolumns} \X{34}{100}\X{66}{100}
```

| 输出文件 | 首先要读的字段 |
| --- | --- |
| `results/coexistence.json` | `melting_status`、`accepted_replicas`、`rejected_replicas`、`bracket_k` 及每条副本的 `stationarity_reason` / `stop_reason` |
| `*.interfaces.json` | 逐副本左右界面位置曲线、拟合窗口与三态稳态统计细节 |
| `*.extxyz` 原始轨迹 | 界面是否真存在（肉眼检查两相厚度是否耗尽或融穿） |

## 5. 结果分析与诚实判读

本例原生 JSON 跑完了 65.00 K 和 90.00 K 的 6 条独立副本。尽管 6 条轨迹全部通过温压质控（`thermodynamic_status = "accepted"`），稳态筛选却**保留了 0 个副本**，因此最终 `melting_status` 如实报告为 **`unresolved`**——这不是程序崩溃，而是三态判据成功拦截了短窗未收敛数据：

```{tabularcolumns} \X{16}{100}\X{14}{100}\X{30}{100}\X{40}{100}
```

| 温度（K） | 入选副本 | 完整窗口原始速度（m/s） | 拦截原因（摘自 `coexistence.json`） |
| --- | ---: | --- | --- |
| 65.00 | 0 / 3 | 28.08、18.48、11.71 | 51 帧跑满，但 `uncertainty_overlaps_tolerance` |
| 90.00 | 0 / 3 | 未得到（28 / 35 / 25 帧） | 固相变薄，`depth spans 0.50–0.60 bins (< 1)` 提前中止 |

查看详细数值：本例当次汇总 (本地归档 `benchmark/documentation/tutorials/primary-cases/coexistence_Ar/results/coexistence.json`) · 完整运行回执 (本地归档 `benchmark/documentation/tutorials/primary-cases/coexistence_Ar/receipt.json`)。

**独立归档短窗对照（历史基准）**：早期版本在同一 LJ 势、`1.60–4.80 ps` 短窗下的独立轨迹对照如下：

```{tabularcolumns} \X{22}{100}\X{39}{100}\X{39}{100}
```

| 温度（K） | CANVAS 速度（m/s） | LAMMPS 速度（m/s） |
| --- | ---: | ---: |
| 65.00 | 47.97 | 53.90 |
| 90.00 | −207.18 | −99.07 |

两组短窗都表现出 65.00 K 固相生长、90.00 K 固相退缩的正确符号，但 90.00 K 的速度幅值对制备方式与拟合窗口高度敏感，且长窗中界面容易耗尽。升级逐侧晶格校正与三态判据后，即使在 70.00 K（8 对）和 79.00 K（5 对）长轨迹上也尚未达到稳态速度分辨要求。相关历史数据见：三态判据及冷热端验收 (本地归档 `benchmark/coexistence/stationarity-ci-20261212/report.md`) · 逐侧晶格校正验收 (本地归档 `benchmark/coexistence/interface-fixes-20261212/report.md`) · 原始对照数据 (本地归档 `benchmark/coexistence/phase1/combined-early-window.json`) · 验证记录 (本地归档 `benchmark/coexistence/phase1/validation.md`)。

**给你的实操判断**：本例明确告诉读者“什么时候**不该**汇报熔点”。若想得到发表级 $T_m$，必须扩大法向盒长防止 90.00 K 快速融穿、延长生产时长并收窄温度网格（例如在 70–85 K 间增设温度点）、并适当增加独立副本数。

## 6. 常见故障速查

```{tabularcolumns} \X{35}{100}\X{29}{100}\X{36}{100}
```

| 现象 / 日志原因 | 物理/算法原因 | 推荐改法 |
| --- | --- | --- |
| `depth spans ... bins (need at least 1)` | 高温端固相层迅速变薄，持续固态原子参考区不足 1 个分箱 | 加长法向超胞或贴近 $T_m$ 选较低温度点，缩短单帧间隔 |
| `uncertainty_overlaps_tolerance` | 窗口太短或采样噪声较大，前后半窗对比置信带覆盖了容差边界 | 延长 `production_steps` 与 `fit_window_ps`，或先在更高统计精度下检查稳态 |
| 一侧界面明显生长而另一侧停滞 | 制备后局部应力未弛豫、缺陷钉扎或周期盒尺寸过小产生界面耦合 | 加长 `settle_steps` 与法向晶胞尺寸，核对 `*.interfaces.json` 双侧曲线 |

<!-- tutorial-calls:start 0:examples/tutorial_calls/coexistence_Ar/task.json -->

## 附例 · 超短程诊断配置

若只想在 1–2 分钟内检查共存工作流的输入解析、半盒熔化制备和 JSON 报告结构，可以使用更短的诊断窗口。按两侧向外为正的约定，形成有效熔点夹逼必须同时满足：

$$
v(T_{\mathrm{low}})>0,\qquad v(T_{\mathrm{high}})<0
$$ (eq-bracket)

且两端都须拥有通过稳态和温压筛选的有效独立副本。

### 与主例的精简差异

```{tabularcolumns} \X{26}{100}\X{24}{100}\X{24}{100}\X{26}{100}
```

| 参数 | 主例 `coexistence_Ar` | 本附例短程诊断 | 作用差异 |
| --- | --- | --- | --- |
| `lj_cutoff` | `8.5125` | `6.5` | 更短截断加快试跑 |
| `production_steps` / `trajectory_interval` | `1000` / `20` | `200` / `10` | 仅 `1.60 ps` 总时长 |
| `fit_window_ps` | `[1.6, 8.0]` | `[0.4, 1.6]` | 超短诊断窗 |
| `replicas` | `3` | `2` | 低于统计 CI 最低要求 `3` |

进入 [task.json](../../examples/tutorial_calls/coexistence_Ar/task.json) 所在目录后直接运行（如需完整 INI/CLI/Python 模板可执行 `canvas --template coexistence`）：

```bash
cd examples/tutorial_calls/coexistence_Ar
canvas --run task.json --result-file receipt.json
```

**判读提醒**：该附例 `replicas = 2 < 3`，从统计设计上就不可能生成有效的 Student $t$ 夹逼区间，因此 `melting_status = "unresolved"` 是必然且正确的保护性结果。真实 Ar 实验熔点约 `83.80 K`，仅用于量级背景参考，不可用来替代长窗同势收敛计算。

<!-- tutorial-calls:end -->

## 7. 练习题

1. **手动验证 `fit_window_ps` 样本数约束**\
   对照 `src/coexistence/schema.py` 的校验条件，计算本主例（`timestep_fs = 8.0`、`trajectory_interval = 20`、`fit_window_ps = [1.6, 8.0]`）在窗口内共有多少采样帧；若把 `fit_window_ps` 改成 `[7.4, 8.0]`，预测会不会报错？

   *验收思路*：采样间隔为 `8.0 × 20 / 1000 = 0.16 ps`，`[1.6, 8.0]` 内跨度 `6.40 / 0.16 = 40` 个间隔（41 帧，总轨迹 51 帧）；`[7.4, 8.0]` 内仅约 3–4 个间隔（不足 6 帧），schema 应报错拒绝。

2. **用线性过零公式手算熔点区间**\
   假设另一组长窗模拟在 `70.00 K` 与 `85.00 K` 均通过稳态检验，平均界面速度分别为 `+20.00 m/s` 和 `−40.00 m/s`。用 {eq}`eq-coexistence-zero-cross` 估算 $T_m$。

   *验收思路*：$T_m = 70.00 + (85.00 - 70.00) \times \frac{20.00}{20.00 - (-40.00)} = 70.00 + 5.00 = 75.00$ K。

3. **解读 `65.00 K` 原始速度的大离散度**\
   本主例 65.00 K 的 3 条副本原始速度分别为 `28.08`、`18.48`、`11.71 m/s`。如果强行忽略三态稳态筛选直接套用 {eq}`eq-coexistence-replica-ci`（$n = 3$，$t_{0.975,2} \approx 4.30$），计算均值与 95.00% 置信区间。

   *验收思路*：均值约 `19.42 m/s`（未舍入原值均值 `19.43 m/s`），样本标准差约 `8.23 m/s`，半宽 $4.30 \times 8.23 / \sqrt{3} \approx 20.43$ m/s，区间为 `[-1.01, +39.86] m/s`——居然连零点都包进去了！这直观说明了为什么仅靠 3 条短窗副本绝不能下“65 K 肯定生长”的结论。

4. **诊断 90.00 K 参考区失效原因**\
   打开 `primary-cases/coexistence_Ar/results/coexistence.json`，对比三条 90.00 K 副本的 `valid_frames`（28、35、25）与 `stop_reason`，说明要让 90.00 K 跑满 `8.00 ps` 应该先改哪一个物理参数。

   *验收思路*：高温端固相快速熔化使剩余固态层厚低于 `1` 个分箱（`depth spans 0.49–0.60 bins`）；最有效的物理改法是沿法向扩倍超胞长度以增大初始固相厚度，或把高温点下调到更靠近 $T_m$ 的区域。

5. **为何不能用 `replicas = 2` 做熔点报告**\
   在附例 `tutorial_calls/coexistence_Ar` 基础上尝试同时设置 `refinement_rounds = 1` 与 `replicas = 2`，观察 schema 拦截信息并说明统计学理由。

   *验收思路*：schema 明确要求自适应细化至少需要 `replicas >= 3`；只有 2 条样本时自由度 $n-1 = 1$，$t_{0.975,1} \approx 12.71$，置信区间宽到几乎失去分辨能力。

## 参考文献

1. J. R. Morris, C. Z. Wang, K. M. Ho, and C. T. Chan, "Melting line of aluminum from simulations of coexisting phases," *Phys. Rev. B* **49**, 3109–3115 (1994).
2. A. Ladd and L. Woodcock, "Triple-point coexistence properties of the Lennard-Jones system," *Chem. Phys. Lett.* **51**, 155–159 (1977).
3. W. K. Newey and K. D. West, "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix," *Econometrica* **55**, 703–708 (1987).
