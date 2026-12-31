# 02 · 金刚石状态方程与压力响应

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`eos` · 算例：`examples/eos_diamond` · 编辑日期：2026-12-25**

刚学结构优化的同学常会问：“第 01 章的 `relax` 已经能直接变胞算出零压晶格常数了，为什么还要费力算十几个不同体积的点去拟合状态方程（EOS）？”原因很实际：第一，直接优化只给你一个静态点，拿不到抵抗均匀压缩的体模量 $B_0$、压力导数 $B'_0$ 以及高压下的体积—压力关系 $V(P)$ 与焓曲线 $H(P)$；第二，当应力张量存在数值噪声或使用基组有限的参考方法时，沿一系列固定体积拟合标量能量 $E(V)$ 往往比单点应力归零更稳健。本章以金刚石两原子原胞的 Vinet 拟合为主干示范，同时附带一个使用三阶 Birch–Murnaghan（BM3）的 FCC Ar 算例，帮你掌握“体积窗口设计—模型对比—高压外推排雷”的完整流程。

## 1. 功能用途

在动手前，先根据你的体积覆盖范围和物理目标决定选用哪一种 EOS 模型和参数路线：

```{tabularcolumns} \X{26}{100}\X{22}{100}\X{52}{100}
```

| 物理场景与问题 | 推荐 `eos_model` | 适用条件与关键提醒 |
| --- | --- | --- |
| 常规低压平衡晶格、体模量 $B_0$ 对比 | `bm3` 或 `auto` | 体积变化约 $\pm 10.00\%$ 内最常用；`auto` 按 BIC 而非单纯最大 $R^2$ 选模 |
| 高压大压缩率物态曲线与外推 | `vinet` | 基于指数排斥形式，在强压缩区通常比低阶多项式或 `murnaghan` 更稳健 |
| 检验曲率与高阶非谐项敏感度 | `bm4`、`compare_all = true` | 在同一批采样点上并列对比多个模型，避免把不同采样的误差混进来 |
| 多晶型高压相变压力估算 | `vinet` / `bm3` + `pressure_eval_gpa` | 对两个竞争物相分别求 $H(P)=E+PV$，交点才是热力学相变压力 |

必须认清 `eos` 的适用边界：它假设整个体积窗口内材料保持**同一晶体物相**且无突变相变或化学键重排；同时它是**零温静态**拟合（忽略零点振动与热膨胀），若想获得有限温体积 $V(T)$ 和等温体模量 $B_T(T)$，应进入第 10 章 `qha`。

## 2. 算法原理

### 2.1 体积采样与基本热力学微分关系

给定参考晶胞体积 $V_r$ 与相对体积变化序列 $s_i$，程序按等比缩放基矢的方式生成各采样体积：

$$
V_i=V_r(1+s_i)
$$ (eq-volume)

$$
\mathbf h_i=(V_i/V_r)^{1/3}\mathbf h_r
$$ (eq-cell-scale)

这里最容易踩的坑是把 `strain_range` 当成晶格常数的线性缩放率——在 CANVAS `eos` 中，**`strain_range = 0.10` 表示体积变化 $\pm 10.00\%$**，对应线缩放仅约 $0.90^{1/3}\text{–}1.10^{1/3}\approx 0.97\text{–}1.03$。在每个固定体积点上，可开启 `relax_atoms = true` 只弛豫内部原子坐标（对无内部自由度的立方单质影响很小，对低对称或含多子晶格晶体则至关重要）。

拟合出光滑的 $E(V)$ 曲线后，压力 $P$ 与等温体模量 $B$ 由热力学微分定义给出（能量以 eV、体积以 Å³ 计时，乘 `160.22` 换算为 GPa）：

$$
P(V)=-\frac{dE}{dV}
$$ (eq-pressure)

$$
B(V)=V\frac{d^2E}{dV^2}
$$ (eq-bulk)

等价地，体模量也可由压力曲线的斜率确定；程序反解给定外压 $P(V)=P_{\rm ext}$ 时，会用对称差分监测该局部导数，严格从平衡体积 $V_0$ 出发沿 $B>0$ 的力学稳定分支搜索，**绝不越过 $B=0$ 的失稳边界**：

$$
B(V)=-V\left(\frac{\partial P}{\partial V}\right)_T
$$ (eq-eos-bulk-pressure)

在平衡点 $E''(V_0)>0$ 且模型三阶可导时，体模量对压力的导数 $B'_0$（无量纲）满足：

$$
B'_0=-1-\frac{V_0 E'''(V_0)}{E''(V_0)}
$$ (eq-eos-bprime)

若拟合模型直接返回 $B'_0$ 参数，上式可用来做独立的曲率交叉核验。沿稳定分支解出指定外压下的体积 $V(P)$ 后，即可计算用于相变判断的焓：

$$
H(P)=E[V(P)]+PV(P)
$$ (eq-enthalpy)

### 2.2 Vinet 形式与 `compare_all` 自动选模

本章主算例选用 Vinet 状态方程 [2]，以无量纲线性压缩比 $x=(V/V_0)^{1/3}$ 表达压力—体积关系：

$$
P=3B_0(1-x)x^{-2}\exp[\tfrac32(B'_0-1)(1-x)]
$$ (eq-vinet)

与直接用二次多项式（`parabolic`）相比，Vinet 能自然捕捉“压缩越紧排斥越陡、膨胀越远趋于解离”的非对称物理特征。开启 `compare_all = true` 时，程序会在同一批数据上同时拟合多种模型（BM3 [1]、BM4、Vinet [2]、Murnaghan [3]、SJ、Poirier–Tarantola、Anton–Schmidt、抛物线等）并输出排行榜；选择 `eos_model = "auto"` 时采用贝叶斯信息准则（BIC）平衡拟合误差与参数个数，而不是盲目挑参数最多、$R^2$ 最高的模型。

## 3. 操作步骤

### 3.1 输入文件与关键参数速查

从仓库根目录进入算例目录。该目录已备齐[同例 JSON](../../examples/eos_diamond/manual/task.json)、[同例 INI](../../examples/eos_diamond/manual/task.in)和[初始结构](../../examples/eos_diamond/manual/initial.POSCAR)。做体积窗口收敛测试时，请在 `examples/eos_diamond/` 下复制新目录并修改 `output_prefix`，以保留相对输入路径。

```bash
cd examples/eos_diamond/manual
canvas task.in --validate-only
```

本例使用归档的 `mace-mh-1.model` 快照 [4]，固定 `dataset_type = 'omat_pbe'` 与 `tensor_dtype = 'float64'`。关键参数与 `src/eos/schema.py` 默认值对照如下：

```{tabularcolumns} \X{23}{100}\X{22}{100}\X{22}{100}\X{33}{100}
```

| 参数 | 本例取值 | schema 默认值 / 可选值 | 含义与常见误区 |
| --- | --- | --- | --- |
| `eos_model` | `"vinet"` | `"auto"`（`auto` / `vinet` / `bm3` / `bm4` / `murnaghan` / `sj` / `poirier_tarantola` / `anton_schmidt` / `parabolic` / `taylor`） | 切换模型只影响拟合形式，不能掩盖采样区间错误 |
| `strain_range` | `0.1` | `0.08` | **体积**相对变化幅度（`0.10` 即 $\pm 10.00\%$），不是晶格常数比例 |
| `num_points` | `11` | `11` | 体积采样点数；加密点数不能弥补窗口未包住最低点 |
| `compare_all` | 默认 | `true` | 是否在同一批点上并列拟合全部模型并生成排行榜 |
| `relax_atoms` | `true` | `true` | 固定晶胞体积下是否弛豫内部原子坐标 |
| `force_tol` | `0.001` | `0.001` eV/Å | 内部优化力阈值，影响小能量差与二阶曲率精度 |
| `grad_tol` | 默认 | `1e-5` | 内部优化梯度阈值 |
| `max_iters` | `100` | `100` | 每个体积点内部弛豫的最大步数 |
| `pressure_eval_gpa` | `[0.0, 5.0, 10.0, 20.0]` | `[0.0, 5.0, 10.0, 20.0, 50.0, 100.0]` | 反解目标压力列表；务必核查对应体积是否在采样窗口内 |

下面四节完整展示一级主干任务的四种等价入口（INI、直接命令行、JSON、Python API）。导出空白模板可执行 `canvas --template eos --format json --output template.json`。

<!-- primary-four:start -->

### 3.2 INI 调用

将以下输入保存为 `task.in`，或使用算例目录中的同名文件。

```ini
[SYSTEM]
task_type = 'eos'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false

[POTENTIAL]
potential_type = 'mace'
potential_file = '../../../models/mace-mh-1.model'
dataset_type = 'omat_pbe'
compute_device = 'cpu'
tensor_dtype = 'float64'

[EOS]
eos_model = 'vinet'
strain_range = 0.1
num_points = 11
relax_atoms = true
force_tol = 0.001
max_iters = 100
pressure_eval_gpa = [0.0, 5.0, 10.0, 20.0]
output_prefix = 'eos'

[EXECUTION]
cpu_threads = None
num_workers = 1
inference_batch = 1

[PLOT]
plot_config_file = 'plot.in'
```

```bash
canvas task.in --result-file receipt.json
```

### 3.3 直接命令行

```bash
parameter() {
  python - "$@" <<'PY'
import json
import sys

with open('task.json', encoding="utf-8") as stream:
    value = json.load(stream)
for key in sys.argv[1:]:
    value = value[key]
print(json.dumps(value))
PY
}

canvas --task eos \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=3 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.dataset-type="omat_pbe"' \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--eos.eos-model="vinet"' \
  --eos.strain-range=0.1 \
  --eos.num-points=11 \
  --eos.relax-atoms=true \
  --eos.force-tol=0.001 \
  --eos.max-iters=100 \
  '--eos.pressure-eval-gpa=[0.0,5.0,10.0,20.0]' \
  '--eos.output-prefix="eos"' \
  --execution.cpu-threads=null \
  --execution.num-workers=1 \
  --execution.inference-batch=1 \
  --plot.plot-config-file="$(parameter plot plot_config_file)" \
  --result-file receipt.json
```

### 3.4 JSON 调用

```json
{
  "schema_version": "1.0",
  "system": {
    "task_type": "eos",
    "input_structure": "initial.POSCAR",
    "pbc_dimension": 3,
    "resume_calc": false
  },
  "potential": {
    "potential_type": "mace",
    "potential_file": "../../../models/mace-mh-1.model",
    "dataset_type": "omat_pbe",
    "compute_device": "cpu",
    "tensor_dtype": "float64"
  },
  "eos": {
    "eos_model": "vinet",
    "strain_range": 0.1,
    "num_points": 11,
    "relax_atoms": true,
    "force_tol": 0.001,
    "max_iters": 100,
    "pressure_eval_gpa": [0.0, 5.0, 10.0, 20.0],
    "output_prefix": "eos"
  },
  "execution": {"cpu_threads": null, "num_workers": 1, "inference_batch": 1},
  "plot": {
    "plot_config_file": "plot.in"
  }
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
    'eos',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': 'initial.POSCAR',
     'pbc_dimension': 3,
     'resume_calc': False},
    potential={'potential_type': 'mace',
     'potential_file': '../../../models/mace-mh-1.model',
     'dataset_type': 'omat_pbe',
     'compute_device': 'cpu',
     'tensor_dtype': 'float64'},
    eos={'eos_model': 'vinet',
     'strain_range': 0.1,
     'num_points': 11,
     'relax_atoms': True,
     'force_tol': 0.001,
     'max_iters': 100,
     'pressure_eval_gpa': [0.0, 5.0, 10.0, 20.0],
     'output_prefix': 'eos'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
```

<!-- primary-four:end -->

## 4. 输出文件

运行完成后先读报告里的模型排行榜和高压预测表，再打开原始数据表核查能量曲线是否平滑、无跳跃：

```{tabularcolumns} \X{34}{100}\X{46}{100}\X{20}{100}
```

| 文件名 | 内容与关键字段 | 核查顺序 |
| --- | --- | --- |
| `calculation_eos_report.txt` | 全模型拟合排行榜（$V_0$、$B_0$、$B'_0$、$R^2$、RMSE）与指定压力响应表 $V(P), B(P), H(P)$ | 第 1 个打开 |
| `calculation_eos_data.dat` | 4 列逐点数据：`Volume(Ang^3)`、`Raw_Energy(eV)`、`Fit_Energy(eV)`、`Pressure(GPa)` | 检查最低点与残差 |
| `calculation_eos_*.pdf` | $E(V)$ 与 $P(V)$ 拟合诊断图（启用绘图时生成） | 直观查拟合与外推 |
| `receipt.json` | 机器可读回执（传入 `--result-file` 时生成） | 自动化串联 |

以下摘录归档 `run01` 的 `calculation_eos_data.dat` 前几行与核心区间（保留文件原始精度）：

```text
# Model: VINET | V0 = 11.2047 A^3 | B0 = 400.83 GPa | B' = 3.71
#  Volume(Ang^3)    Raw_Energy(eV)    Fit_Energy(eV)   Pressure(GPa)
       10.211554      -18.05940309      -18.05970713         44.1060
       10.438478      -18.11408924      -18.11371217         32.3421
       10.665401      -18.15211480      -18.15182997         21.6540
       10.892324      -18.17547391      -18.17551139         11.9408
       11.119248      -18.18579822      -18.18607177          3.1118
       11.346171      -18.18440624      -18.18470509         -4.9141
     ...
       12.480788      -18.03341409      -18.03371946        -35.3034
```

一眼就能确认两个好信号：压力从第 5 个点 `+3.11 GPa` 变号到第 6 个点 `-4.91 GPa`，说明能量最低点（$V_0 = 11.20\ \text{Å}^3$）稳稳落在采样窗口正中；同时 11 个点的压力覆盖 `+44.11` 至 `-35.30 GPa`，完全包住了 `pressure_eval_gpa` 请求的 `0–20.00 GPa`。

## 5. 结果分析

拿到报告后，按以下四步做人工体检：

1. **原胞体积 → 常规立方晶格常数换算**：金刚石立方常规胞包含 **4 个**两原子原胞（共 8 个 C 原子），因此常规胞晶格常数满足：

   $$
   a_{\mathrm{conv}}=(4V_{\mathrm{prim}})^{1/3}
   $$ (eq-diamond-a)

   代入 $V_0 = 11.2047\ \text{Å}^3/\text{原胞}$，手算得 $a_{\mathrm{conv}} = (44.8188)^{1/3} \approx 3.55\ \text{Å}$。若直接拿原胞体积开立方根，会得到错误的 `2.24 Å`——这是初学固体物理最常见的归一化乌龙。
2. **用排行榜对比模型敏感度**：同一批 11 个采样点上，`vinet` 给出 $B_0 = 400.83$ GPa（RMSE `2.63e-4` eV），`bm3` 给出 `400.50` GPa（RMSE `2.51e-4` eV），`murnaghan` 给出 `399.29` GPa，而四参数 `bm4` 把 RMSE 压低到 `9.38e-6` eV 的同时，也将 $B_0$ 拉低至 `393.31` GPa（相差 `1.88%`）；反观二次 `parabolic` 的 RMSE 飙升到 `4.15e-3` eV（差了一个量级以上），且强行给出无物理意义的 $B'_0 = -1.00$。这清楚提醒我们：**高 $R^2$ 不能自动保证二阶导数 $B_0$ 收敛，也不能靠抛物线拟合求压力导数**。
3. **核查目标压力是否越界外推**：`20.00 GPa` 反解出的体积是 `10.70 Å³`，稳稳位于 `10.21–12.48 Å³` 采样区间内部。若你查询 `pressure_eval_gpa` 中的 `100.00 GPa`，就必须先把压缩侧体积窗口继续拉宽。
4. **理智看待与室温实验值的差异**：算例 `reference.json` 采用 Occelli 等人的室温实验参考 `446(3) GPa`，本次静态 `vinet` 结果为 `400.83 GPa`（偏低 `10.13%`）。这一差异同时包含了机器学习势函数本身的误差以及 0.00 K 静态与 300.00 K 零点振动/热效应的条件差别，不能把它当成“拟合器出错了”。

<!-- tutorial-results:start -->
### 归档计算结果（run01）

使用 `mace-mh-1.model` 的 `omat_pbe` head，静态 0.00 K、两原子原胞，
11 个体积点、±10.00% 体积窗口；输出来自下方原始运行目录。

```{tabularcolumns} \X{38}{100}\X{62}{100}
```

| 量 | 本次结果 |
| --- | --- |
| 平衡体积 V0 | 11.20 Å³/原胞 |
| 体模量 B0 | 400.83 GPa |
| 压力导数 B0' | 3.71 |
| 拟合 RMSE / R² | 2.63e-4 eV/原胞 / 1 − 2.70e-5 |

图中纵轴减去拟合得到的 E0，以显示曲率；这是展示变换，未修改原始能量。
原程序输出的原始图保留在运行目录，重绘脚本 (外部参考 `manual/tools/redraw_eos_for_manual.py`)也可下载。
V0 位于采样体积内部；良好的拟合残差说明此窗口中拟合接近计算点，
不证明其他压力或整个势能面均准确。20.00 GPa 对应体积 10.70 Å³，
仍在 10.21–12.48 Å³ 采样窗口内。

本例采用的室温实验参考为 446(3) GPa，来源由 [ESRF 介绍](https://www.esrf.fr/news/spotlight/spotlight25nanorods/index_html)
引用 Occelli 等人的实验。本次计算值低 10.13%；静态模型与室温测量条件不同，
差异不能单独归因于某一个因素。体积窗口和模型依赖的收敛检查尚未完成。

原始 E–V 数据 (本地归档 `benchmark/tutorial_runs/eos_diamond/run01/calculation/calculation_eos_data.dat`) ·
计算报告 (本地归档 `benchmark/tutorial_runs/eos_diamond/run01/calculation/calculation_eos_report.txt`) ·
实验比较 (本地归档 `benchmark/tutorial_runs/eos_diamond/run01/experiment/experimental_comparison.txt`) ·
运行日志 (本地归档 `benchmark/tutorial_runs/logs/eos_diamond_run01.log`) ·
输入与结果哈希 (本地归档 `manual/_static/results/eos_diamond/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/eos_diamond/task.json`) · [绘图设置](../../examples/eos_diamond/manual/plot.in)。

### 如何理解拟合精度与实验差异

本次能量 RMSE 约 0.26 meV/原胞、$1 - R^2$ 约 `3.00e-5`，说明 `vinet` 很好地复现了当前窗口内的势函数能量，但 $B_0$ 是平衡点附近的二阶导数，对窗口宽度、残余应力以及高阶曲率远比能量本身敏感。建议将去掉两端各 1 个边缘点后的重新拟合与原窗口结果并列比较，只有当 $B_0$ 波动小于目标精度时才算数值稳定。

<!-- structure-results:start -->
### 平衡晶格参数

金刚石两原子原胞按式 {eq}`eq-diamond-a` 换算常规胞晶格常数。该换算只涉及晶胞几何。

```{tabularcolumns} \X{40}{100}\X{30}{100}\X{30}{100}
```

| 状态 | 原胞体积（Å³） | 等效立方常规胞 a（Å） |
| --- | ---: | ---: |
| 静态 EOS 拟合平衡点 | 11.20 | 3.55 |

原始数值文件 (本地归档 `benchmark/tutorial_runs/eos_diamond/run01/results.npz`)

<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 常见问题与收敛检查

### 6.1 典型报错与异常排查

1. **压力点返回不可用，或报告提示未找到平衡极小值**
   - *原因*：`strain_range` 设置过小或初始参考结构远离零压平衡态，导致能量曲线呈单调斜坡而未跨越最低点。
   - *改法*：先运行第 01 章 `relax` 把参考结构弛豫至近零压，再加大 `strain_range` 确保 `Pressure(GPa)` 明显跨越正、负号。
2. **误把 `strain_range` 当成线性晶格缩放率**
   - *原因*：用户想要 $\pm 10.00\%$ 晶格常数缩放（体积变化约 $-27.10\%$ 至 $+33.10\%$），却填了 `strain_range = 0.10`。
   - *改法*：按 $s = (1+\epsilon)^3 - 1$ 换算后再填 `strain_range`；大压缩区优先选用 `vinet` 或 `bm4`。
3. **非立方晶体 `B0` 异常偏高**
   - *原因*：若关掉了 `relax_atoms = false`，在各向异性晶体中内部原子坐标未随压缩调整，人为抬高了二阶曲率。
   - *改法*：保持 `relax_atoms = true`，并收紧 `force_tol` 至 `1.00e-3` eV/Å 或更小。
4. **不同 EOS 模型的 $B_0$ 相差超过 2%–3%**
   - *原因*：采样窗口过大混入高阶非谐项，或存在边缘噪声点/相变扭折。
   - *改法*：收窄 `strain_range` 到 `0.06`–`0.08` 并在 `calculation_eos_data.dat` 中逐点排查残差离群点。

### 6.2 收敛性检查表

```{tabularcolumns} \X{18}{100}\X{32}{100}\X{50}{100}
```

| 检查维度 | 可执行的比较思路 | 重点观察量 |
| --- | --- | --- |
| 体积窗口 | `0.06` → `0.08` → `0.10` | $V_0$、$B_0$、$B'_0$ 漂移幅度，以及目标压力是否仍在窗口内 |
| 采样点数 | `11` → `15` → `21` | 残差分布是否均匀，参数是否稳定 |
| 拟合模型 | 同一批数据对比 `vinet` / `bm3` / `bm4` | 避免重新采样引入额外噪声，观察 $B_0$ 模型差 |

### 源码与回归案例

- [参数 schema](../../src/eos/schema.py)
- [计算 engine](../../src/eos/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/eos.py`)

<!-- tutorial-calls:start 0:examples/tutorial_calls/eos_Ar/task.json -->

## 附例：FCC Ar 的体积–能量曲线（BM3 对照）

本附例把体系换成 Lennard–Jones 势描述的闭壳层分子晶体 FCC Ar（单原子原胞、`relax_atoms = false`、`num_points = 7`），演示另一套最经典的拟合形式——三阶 Birch–Murnaghan（BM3）[1]。

### 核心公式：欧拉有限应变展开

平衡体积与体模量满足：

$$
E'(V_0)=0
$$ (eq-eos-min)

$$
B_0=V_0 E''(V_0)
$$ (eq-eos-b0)

BM3 以欧拉有限应变 $f$ 为展开变量，把能量写成 $f^2$ 与 $f^3$ 的函数：

$$
f=\frac12\left[\left(\frac{V_0}{V}\right)^{2/3}-1\right]
$$ (eq-strain-eos)

$$
E(V)=E_0+\frac{9B_0V_0}{2}\left[f^2+(B'_0-4)f^3\right]
$$ (eq-bm3)

计算时必须把 $B_0 V_0$ 换算为与 $E_0$ 相同的 eV 单位；曲线在势阱底部的开口宽度直接决定了 $B_0$ 的大小。

### 精简操作步骤

本附例的 JSON、CLI 与 Python API 结构与本章第 3 节完全一致，需要自动化调用时直接使用同目录的 [task.json](../../examples/tutorial_calls/eos_Ar/task.json)，或运行 `canvas --template eos --format json --output task.json` 生成模板并加 `--validate-only` 预检。进入目录保存以下 `tutorial.in` 后执行 `canvas --run tutorial.in --result-file receipt.json`：

```bash
cd examples/tutorial_calls/eos_Ar
```

```ini
[SYSTEM]
task_type = 'eos'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false
output_prefix = 'result'

[POTENTIAL]
potential_type = 'lj'
lj_epsilon = 0.01032
lj_sigma = 3.405
lj_cutoff = 5.5

[EOS]
eos_model = 'bm3'
strain_range = 0.1
num_points = 7
relax_atoms = false
pressure_eval_gpa = [0.0, 0.01]

[EXECUTION]
cpu_threads = 1
num_workers = 1
inference_batch = 1

[PLOT]
plot_config_file = 'PLOT.json'
auto_plot = false
```

### 结果速读

7 个体积点的 BM3 拟合给出平衡体积 **38.41 Å³/原胞**、体模量 **2.22 GPa**（能量 RMSE 约 `2.40e-5` eV/原胞），比金刚石软两个数量级以上，恰好印证了范德华弱键 vs 共价强键的刚度差距。图中绿色虚线标出零压平衡体积。

:::{only} latex
```{figure} /_static/results/precision/manual/eos_ar/eos-sample.pdf
:width: 76%

FCC Ar 的七个体积采样点及 BM3 拟合。绿色虚线标出平衡体积。
```
:::

:::{only} html
```{figure} /_static/results/manual/eos_ar/eos-sample.png
:width: 82%

FCC Ar 的七个体积采样点及 BM3 拟合。绿色虚线标出平衡体积。
```
:::

本机 INI 实算与绘图数据 (本地归档 `benchmark/documentation/tutorials/reorganized/eos_ar/README.md`)

<!-- tutorial-calls:end -->

## 7. 本章思考与上机练习题

1. **原胞体积与常规立方晶格常数换算**\
   分别把归档金刚石的 $V_0 = 11.20$ Å³/原胞（2 原子原胞）和 FCC Ar 的 $V_0 = 38.41$ Å³/原胞（1 原子原胞）换算成常规立方晶胞晶格常数 $a_{\mathrm{conv}}$，并核对它们各自包含多少个原胞。

   *验收思路*：金刚石与 FCC 常规胞均含 4 个原胞，因此 $a_{\mathrm{conv}} = (4V_{\mathrm{prim}})^{1/3}$ 分别约为 `3.55 Å` 与 `5.36 Å`。

2. **验证排行榜中抛物线拟合为什么不可靠**\
   打开 calculation_eos_report.txt (本地归档 `benchmark/tutorial_runs/eos_diamond/run01/calculation/calculation_eos_report.txt`)，比较 `vinet`、`bm3`、`bm4` 与 `parabolic` 四行的 $B_0$、$B'_0$ 和 RMSE。说明为什么 `parabolic` 会给出负的 $B'_0 = -1.00$。

   *验收思路*：二次多项式忽略了压缩/拉伸的非对称三阶项（$E'''(V_0)=0$），代入式 {eq}`eq-eos-bprime` 必然得到 $B'_0 = -1$；其 RMSE 较 `vinet` 高出一个量级以上。

3. **体积窗口收敛测试（金刚石）**\
   把 `examples/eos_diamond/manual/` 复制为两个目录，分别把 `strain_range` 改为 `0.06` 和 `0.08`（保持 `num_points = 11` 与独立 `output_prefix`）运行。记录 $V_0$、$B_0$、$B'_0$ 随窗口宽度的变化，以及 `20.00 GPa` 是否仍落在采样区间内。

   *验收思路*：重点对比 `0.06`、`0.08`、`0.10` 三档下 `vinet` 与 `bm4` 的 $B_0$ 差距是否随窗口收窄而减小；同时核对 `P(V)` 最小值是否仍低于 `0.00 GPa`、最大值是否覆盖 `20.00 GPa`。

4. **线性缩放 vs 体积缩放陷阱诊断**\
   假设你想把某立方晶体的晶格常数在 $\pm 5.00\%$ 之间均匀扫描，应该把 `strain_range` 设为多少？若误填成 `0.05`，实际覆盖的晶格常数范围是多少？

   *验收思路*：$\pm 5.00\%$ 线性缩放对应体积约 `0.86–1.16`（需设约 `0.15`–`0.16`）；若误填 `0.05`，实际晶格常数仅变化约 $\pm 1.67\%$。

5. **识别高压外推风险**\
   在本章 `run01` 的 `calculation_eos_data.dat` 中，最高压力采样点为 `44.11 GPa`（`10.21 Å³`）。如果直接把 `pressure_eval_gpa` 改为 `[0.0, 50.0, 100.0]` 而不扩大 `strain_range`，结果里哪些压力点属于外推？

   *验收思路*：`50.00 GPa` 与 `100.00 GPa` 均超出已采样最大压力 `44.11 GPa`，属于外推区间；正确做法是先增大压缩侧采样覆盖再用 `vinet` / `bm4` 交叉对比。

6. **从 `eos` 走向 `qha` 与 `soec` 的交叉核验**\
   对比本章金刚石静态 `vinet` 的 $B_0 = 400.83$ GPa 与第 03 章弹性张量 Hill 体模量 `393.29 GPa`。列出至少两个造成二者相差 `1.92%` 的可能原因，以及后续可做的检验。

   *验收思路*：可指出（1）EOS 使用 $\pm 10.00\%$ 大体积窗口拟合而 SOEC 使用 $\pm 1.00\%$ 小应变线性拟合；（2）EOS 中 `bm4` 恰好给出 `393.31 GPa`（与 SOEC 几乎重合），说明高阶项/窗口选择贡献显著。

## 参考文献

1. F. Birch, *Finite Elastic Strain of Cubic Crystals*, Phys. Rev. **71**, 809–824 (1947).
2. P. Vinet, J. H. Rose, J. Ferrante, and J. R. Smith, *Universal features of the equation of state of solids*, J. Phys.: Condens. Matter **1**, 1941–1963 (1989).
3. F. D. Murnaghan, *The Compressibility of Media under Extreme Pressures*, Proc. Natl. Acad. Sci. U.S.A. **30**, 244–247 (1944).
4. I. Batatia, D. P. Kovacs, G. N. C. Simm, C. Ortner, and G. Csányi, *MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields*, Adv. Neural Inf. Process. Syst. **35**, 11423–11436 (2022).
