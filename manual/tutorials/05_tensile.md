# 05 · Al 沿 z 方向理想拉伸

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`tensile` · 算例：`examples/tensile_Al` · 编辑日期：2026-12-25**

二阶和三阶弹性常数描述的是晶胞轻微变形时的响应；但如果你想回答“一块无缺陷单晶到底能拉多大应力才失稳”，就必须一路拉到大应变非线性区，找出应力—应变曲线的峰值（理想拉伸强度）。本章以 4 原子 FCC Al 常规胞沿 $z$ 轴单轴拉伸为例，同时如实复盘前两次试算失败、通过预优化与调整横向松弛预估模量（`effective_modulus`）在 `run03` 成功跑通的排错过程——这恰好是实战里最常遇到的坑。

## 1. 功能用途

`tensile` 按指定步长沿加载方向（`x`/`y`/`z`、双轴/三轴组合或 `shear_xy`/`yz`/`xz` 剪切）逐步推进应变，在每一步执行原子内部弛豫，并可选打开 `relax_transverse = true` 消除横向应力，模拟真实的自由侧面单轴拉伸。使用时记住两条边界：
- **理想强度 ≠ 真实试样强度**：小周期晶胞没有位错、晶界与微裂纹，算出的峰值（如 Al 的十余 GPa）通常远高于工程材料的屈服/断裂强度。
- **对称路径与失稳分支**：设置 `noise_amplitude = 0.0` 会把晶胞约束在高度对称路径上；若想探测软化分叉或剪切带失稳，需扩胞并施加小随机扰动（多种子复核）。

## 2. 算法原理

在每个离散加载步上，沿着加载方向 $z$ 记录经内部弛豫后的 Cauchy 应力 $\sigma_{zz}$ 与势能 $E$，离散理想峰值拉应力定义为：

$$
\sigma_{\mathrm{peak}}=\max_i\sigma_{zz}(\varepsilon_i)
$$ (eq-peak-stress)

大变形下必须分清横坐标是**工程应变**还是**真（对数）应变**——在 33.00% 拉伸时两者已经差出明显距离：

$$
\varepsilon_{\mathrm{eng}}=\frac{L-L_0}{L_0}
$$ (eq-eng-strain)

$$
\varepsilon_{\mathrm{true}}=\ln\frac{L}{L_0}
$$ (eq-log-strain)

例如工程应变 `0.33` 对应真应变 $\ln(1.33)\approx 0.29$；比较不同文献的峰值位置前务必先统一横坐标定义。小应变段的应力—应变斜率与横向收缩比还能分别用来交叉核验杨氏模量 $E$ 和泊松比 $\nu$。

## 3. 操作步骤

### 3.1 输入文件与关键参数速查

本例采用 `run03` 已预优化的 FCC Al 常规胞（[relaxed.vasp](../../examples/tensile_Al/manual/initial.POSCAR)）与同例 [task.json](../../examples/tensile_Al/manual/task.json)、[task.in](../../examples/tensile_Al/manual/task.in)。先预检再运行：

```bash
cd examples/tensile_Al/manual
canvas task.in --validate-only
```

关键参数与 `src/tensile/schema.py` 默认值对照如下：

```{tabularcolumns} \X{24}{100}\X{12}{100}\X{26}{100}\X{38}{100}
```

| 参数 | 本例取值 | schema 默认值 / 可选值 | 含义与常见误区 |
| --- | --- | --- | --- |
| `deformation_mode` | `"z"` | `"x"`（`x`/`y`/`z`/`xy`/`yz`/`xz`/`xyz`/`shear_*`） | 加载方向沿笛卡尔/晶胞轴；换晶向需先切好晶胞 |
| `max_strain` | `0.4` | `0.3` | 扫描上限，不保证所有材料能稳定到达 |
| `strain_step` | `0.01` | `0.005` | 决定峰值位置分辨率；峰值附近宜进一步加密 |
| `relax_transverse` | `true` | `true` | 允许泊松横向收缩，模拟自由侧面单轴拉伸 |
| `effective_modulus` | `80.0` | `800.0` GPa | **横向迭代预估模量**（默认 800 GPa 对软金属过大！），并非测量结果 |
| `max_trans_cycles` | `80` | `20` | 每步横向应力消除迭代上限 |
| `transverse_stress_tol` | 默认 | `0.05` GPa | 横向应力残差阈值，与原子力阈值独立判定 |
| `force_tol` | `0.0001` | `0.0001` eV/Å | 每步内部原子弛豫力精度 |
| `noise_amplitude` | `0.0` | `0.0` | 零扰动保持对称分支；非零值需多种子对照 |

<!-- primary-four:start -->

### 3.2 INI 调用

```ini
[SYSTEM]
task_type = 'tensile'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false

[POTENTIAL]
potential_type = 'mace'
potential_file = '../../../models/mace-mh-1.model'
compute_device = 'cpu'
tensor_dtype = 'float64'
dataset_type = 'omat_pbe'

[TENSILE]
lattice_dim = '3d'
deformation_mode = 'z'
max_strain = 0.4
strain_step = 0.01
relax_transverse = true
force_tol = 0.0001
max_iters = 200
noise_amplitude = 0.0
random_seed = 42
output_prefix = 'calculation'
effective_modulus = 80.0
max_trans_cycles = 80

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

canvas --task tensile \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=3 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--potential.dataset-type="omat_pbe"' \
  '--tensile.lattice-dim="3d"' \
  '--tensile.deformation-mode="z"' \
  --tensile.max-strain=0.4 \
  --tensile.strain-step=0.01 \
  --tensile.relax-transverse=true \
  --tensile.force-tol=0.0001 \
  --tensile.max-iters=200 \
  --tensile.noise-amplitude=0.0 \
  --tensile.random-seed=42 \
  '--tensile.output-prefix="calculation"' \
  --tensile.effective-modulus=80.0 \
  --tensile.max-trans-cycles=80 \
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
    "task_type": "tensile",
    "input_structure": "initial.POSCAR",
    "pbc_dimension": 3,
    "resume_calc": false
  },
  "potential": {
    "potential_type": "mace",
    "potential_file": "../../../models/mace-mh-1.model",
    "compute_device": "cpu",
    "tensor_dtype": "float64",
    "dataset_type": "omat_pbe"
  },
  "tensile": {
    "lattice_dim": "3d",
    "deformation_mode": "z",
    "max_strain": 0.4,
    "strain_step": 0.01,
    "relax_transverse": true,
    "force_tol": 0.0001,
    "max_iters": 200,
    "noise_amplitude": 0.0,
    "random_seed": 42,
    "output_prefix": "calculation",
    "effective_modulus": 80.0,
    "max_trans_cycles": 80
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
    'tensile',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': 'initial.POSCAR',
     'pbc_dimension': 3,
     'resume_calc': False},
    potential={'potential_type': 'mace',
     'potential_file': '../../../models/mace-mh-1.model',
     'compute_device': 'cpu',
     'tensor_dtype': 'float64',
     'dataset_type': 'omat_pbe'},
    tensile={'lattice_dim': '3d',
     'deformation_mode': 'z',
     'max_strain': 0.4,
     'strain_step': 0.01,
     'relax_transverse': True,
     'force_tol': 0.0001,
     'max_iters': 200,
     'noise_amplitude': 0.0,
     'random_seed': 42,
     'output_prefix': 'calculation',
     'effective_modulus': 80.0,
     'max_trans_cycles': 80},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
```

<!-- primary-four:end -->

## 4. 输出文件

```{tabularcolumns} \X{32}{100}\X{48}{100}\X{20}{100}
```

| 文件名 | 内容与关键字段 | 核查顺序 |
| --- | --- | --- |
| `tensile_z_report.txt` | 加载模式、杨氏模量 $E_{\rm 3D}$、泊松比 $\nu$、理想抗拉强度 UTS、临界应变与韧性模量 | 第 1 个打开 |
| `tensile_z_curve.dat` | 6 列逐点数据：`Engineering_Strain`、`True_Strain`、`Stress_3D(GPa)`、`Energy(eV)`、`Volume(A^3)`、`Transverse_Strain` | 核对斜率与峰值 |
| `tensile_z_traj.extxyz` | 全部 41 个加载构型快照 | 检查畸变与键长变化 |

以下摘录 `run03` 的 `tensile_z_curve.dat` 前 4 行（保留原精度）：

```text
# Engineering_Strain True_Strain      Stress_3D(GPa)     Energy(eV)         Volume(A^3)      Transverse_Strain
    0.00000000e+00   0.00000000e+00     1.84752864e-04    -1.50276342e+01   6.57090918e+01   0.00000000e+00
    1.00000000e-02   9.95033085e-03     7.93056186e-01    -1.50260714e+01   6.59157360e+01  -3.39942418e-03
    2.00000000e-02   1.98026273e-02     1.55716091e+00    -1.50214160e+01   6.61108058e+01  -6.83042411e-03
    3.00000000e-02   2.95588022e-02     2.31282475e+00    -1.50137210e+01   6.63173262e+01  -1.01208895e-02
```

## 5. 结果分析

挑第 0→1 步做一次秒级心算核验：
- **杨氏模量**：$E \approx 0.7931 / 0.01 = 79.31\ \text{GPa}$，与报告拟合值 **79.29 GPa** 吻合。
- **泊松比**：$\nu \approx -(-3.40\times 10^{-3}) / 0.01 = 0.34$，与报告值 **0.33**（典型金属 Al 量级）高度一致。
- **为什么前两次会失败、第三次能跑通？** 默认的 `effective_modulus = 800.0 GPa` 是针对超硬材料的，对 Al（实测约 `79.29 GPa`）大了十倍，导致每次横向修正步长太小，`max_trans_cycles = 20` 耗尽后应力残差仍停在 `0.26–0.36 GPa`。把 `effective_modulus` 调到与目标材料量级相符的 `80.0 GPa` 并把 `max_trans_cycles` 放宽至 `80`，无需放宽 `transverse_stress_tol = 0.05 GPa` 即顺利收敛全曲线。

检查建议保存在 [reference.json](../../examples/tensile_Al/reference.json)（不含宏观断裂强度实验对照值）。

<!-- tutorial-results:start -->
### 两次失败后的独立重试（run03）

默认 run01 在零应变横向松弛失败，残余应力 0.36 GPa；先做全晶胞
预优化的 run02 通过零应变，但在第一个拉伸增量仍失败，残余应力 0.26 GPa。
两次日志和输入均保留，不能把它们当作完成曲线。

run03 同样先优化初始结构，再沿 z 方向拉伸；横向松弛使用
`effective_modulus = 80 GPa`、`max_trans_cycles = 80`，原应力容差 0.05 GPa
保持不变。该参数是迭代预估，不是测得的材料弹性模量。运行按 1.00% 工程应变
间隔从 0.00% 到 40.00%，共 41 个点，得到离散采样的峰值：

```{tabularcolumns} \X{50}{100}\X{50}{100}
```

| 量 | 本次结果 |
| --- | --- |
| 最大轴向真应力 | 12.61 GPa |
| 峰值对应工程应变 | 33.00% |

32.00% 与 33.00% 附近的曲线较平，峰值位置受 1.00% 应变间隔影响；需要更细的应变步长、
更严格的横向残余应力检查和势函数比较。理想无缺陷晶胞强度不等于实验样品
的屈服强度或断裂强度，本结果没有实验强度对照。

应力–应变数据 (本地归档 `benchmark/tutorial_runs/tensile_Al/run03/tensile/tensile_z_curve.dat`) ·
最终报告 (本地归档 `benchmark/tutorial_runs/tensile_Al/run03/tensile/tensile_z_report.txt`) ·
默认失败日志 (本地归档 `benchmark/tutorial_runs/logs/tensile_Al_run01.log`) ·
预优化重试日志 (本地归档 `benchmark/tutorial_runs/logs/tensile_Al_run02.log`) ·
成功重试日志 (本地归档 `benchmark/tutorial_runs/logs/tensile_Al_run03.log`) ·
重试输入 (本地归档 `benchmark/tutorial_runs/configs/tensile_Al/relaxed_tuned_tensile.json`) ·
运行哈希 (本地归档 `manual/_static/results/tensile_Al/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/tensile_Al/task.json`) · [绘图设置](../../examples/tensile_Al/manual/plot.in)。

<!-- structure-results:start -->
### 结构结果与关键几何参数

```{tabularcolumns} \X{34}{100}\X{28}{100}\X{38}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 拉伸前 | Al4；4 原子 | a,b,c = 4.04, 4.04, 4.04 Å |
| 晶胞夹角 α,β,γ | 度 | 90.00, 90.00, 90.00 |
| 体积 / 最短原子间距（MIC） | 65.71 Å³ | 2.85 Å |

下载拉伸前坐标 (本地归档 `manual/_static/results/structures/tensile_Al_01.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/tensile_Al/run03/tensile/tensile_z_traj.extxyz`)

```{tabularcolumns} \X{34}{100}\X{28}{100}\X{38}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 峰值应力构型 | Al4；4 原子 | a,b,c = 3.81, 3.81, 5.37 Å |
| 晶胞夹角 α,β,γ | 度 | 90.00, 90.00, 90.00 |
| 体积 / 最短原子间距（MIC） | 77.74 Å³ | 2.69 Å |

下载峰值应力构型坐标 (本地归档 `manual/_static/results/structures/tensile_Al_02.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/tensile_Al/run03/tensile/tensile_z_traj.extxyz`)

对应工程应变 33.00% 的峰值应力记录；不是重新优化的断裂构型。

```{tabularcolumns} \X{34}{100}\X{28}{100}\X{38}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 末次加载构型 | Al4；4 原子 | a,b,c = 3.79, 3.79, 5.65 Å |
| 晶胞夹角 α,β,γ | 度 | 90.00, 90.00, 90.00 |
| 体积 / 最短原子间距（MIC） | 81.34 Å³ | 2.68 Å |

下载末次加载构型坐标 (本地归档 `manual/_static/results/structures/tensile_Al_03.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/tensile_Al/run03/tensile/tensile_z_traj.extxyz`)

对应最后一个已保存加载阶段，工程应变 40.00%。

<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 常见问题与收敛检查

1. **零应变或第一步横向松弛就报未收敛**
   - *原因*：参考结构未预优化，或默认 `effective_modulus = 800.0 GPa` 远高于软金属/离子晶体刚度导致步长过小。
   - *改法*：先跑 `relax`；把 `effective_modulus` 调到接近材料杨氏模量量级（如 Al 取 `80.0`），并酌情增大 `max_trans_cycles`（绝不靠放宽 `transverse_stress_tol` 硬过）。
2. **把最后一个采样点当成断裂点**
   - *原因*：忽略了曲线在 `33.00%` 处已达到峰值并开始软化下降，或途中某步未收敛。
   - *改法*：先标出未收敛点，从收敛段取应力峰值并对照轨迹中的颈缩/畸变。
3. **峰值位置分辨率粗糙**
   - *原因*：`strain_step = 0.01` 在平坦峰顶处误差可达 $\pm 1.00\%$。
   - *改法*：将步长加密到 `0.005` 或 `0.0025` 复扫峰值邻域。
4. **对称约束屏蔽了剪切软化分叉**
   - *原因*：小原胞 + `noise_amplitude = 0.0`。
   - *改法*：对比扩胞及小扰动（多个 `random_seed`）后的峰值与失稳模式。

```{tabularcolumns} \X{18}{100}\X{32}{100}\X{50}{100}
```

| 检查维度 | 可执行的比较思路 | 重点观察量 |
| --- | --- | --- |
| 步长分辨率 | `0.01` → `0.005` → `0.0025` | 峰值应力 `UTS` 与临界应变位置 |
| 横向松弛 | 收紧 `transverse_stress_tol` / 增大 `max_trans_cycles` | 横向残余应力是否全程达标 |
| 尺寸与扰动 | 常规胞 vs 超胞；`noise_amplitude = 0` vs 小扰动 | 是否出现更低能的失稳路径 |

### 源码与回归案例

- [参数 schema](../../src/tensile/schema.py)
- [计算 engine](../../src/tensile/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/tensile.py`)

<!-- tutorial-calls:start 0:examples/calculation_modes/tensile_relax-transverse/task.json -->

## 附例：FCC Ar 横向弛豫拉伸（精简对照）

本附例在 LJ 势 FCC Ar（`max_strain = 0.02`、`strain_step = 0.01`）上单独检验自由侧面横向边界条件：

$$
\max_{a\in\mathcal T}|\sigma_{aa}-\sigma_{aa}^{\mathrm{target}}|\leq\sigma_{\mathrm{tol}}
$$ (eq-transverse)

其中 $\mathcal T$ 只包含放开的横向轴。JSON/CLI/API 写法与第 3 节相同，自动化调用直接读取 [task.json](../../examples/calculation_modes/tensile_relax-transverse/task.json) 或用 `canvas --template tensile --format json` 配合 `--validate-only` 预检。进入目录保存 `tutorial.in` 后执行 `canvas --run tutorial.in --result-file receipt.json`：

```bash
cd examples/calculation_modes/tensile_relax-transverse
```

```ini
[SYSTEM]
task_type = 'tensile'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false
output_prefix = 'result'

[POTENTIAL]
potential_type = 'lj'
lj_epsilon = 0.01032
lj_sigma = 3.405
lj_cutoff = 5.5

[TENSILE]
lattice_dim = '3d'
deformation_mode = 'z'
max_strain = 0.02
strain_step = 0.01
relax_transverse = true
force_tol = 0.0001
max_iters = 200
noise_amplitude = 0.0
random_seed = 42
effective_modulus = 80.0
max_trans_cycles = 120
```

读表时先确认每步横向应力都压进阈值内，再从轴向应力列提取斜率与峰值——**总能量极值并不能定位应力峰值**。

<!-- tutorial-calls:end -->

## 7. 本章思考与上机练习题

1. **手算杨氏模量、泊松比与真应变**\
   从 tensile_z_curve.dat (本地归档 `benchmark/tutorial_runs/tensile_Al/run03/tensile/tensile_z_curve.dat`) 读取第 0 与第 1 行，手算 `E` 和 `ν` 并与报告对照；再把峰值工程应变 `0.33` 换算为真应变 $\ln(1.33)$。

   *验收思路*：$E \approx 79.31$ GPa（报告 `79.29 GPa`）、$\nu \approx 0.34$（报告 `0.33`）、真应变约 `0.29`（明显小于工程应变 `0.33`）。

2. **诊断 `run01`/`run02` 失败原因**\
   打开 `tensile_Al_run01.log` 与 `tensile_Al_run02.log`，解释为什么默认 `effective_modulus = 800.0 GPa` 令软金属 Al 的横向松弛停滞在 `0.26–0.36 GPa`，而调整到 `80.0 GPa` 后不放宽容差即成功。

   *验收思路*：说明过大的预估模量把每次晶格缩放步长压得过小，在 `max_trans_cycles = 20` 内来不及消除横向残余应力。

3. **加密峰值附近步长**\
   复制 `examples/tensile_Al/manual/`，将 `strain_step` 改为 `0.005`（或 `0.0025`）并更换 `output_prefix`，比较 UTS 峰值大小与临界应变位置的变化。

   *验收思路*：观察平坦峰顶在 `32.00%`–`33.00%` 附近的真实极值位置与峰值应力波动。

4. **理想拉伸强度 vs 工程抗拉强度**\
   结合 `run03` 给出的 `12.61 GPa`，解释为什么实际块体铝材料的拉伸实验强度只有几十到几百 MPa。

   *验收思路*：指出周期小胞缺少位错、晶界、空位与微裂纹等形核源，且 `noise_amplitude = 0.0` 约束在理想对称路径上。

5. **区分 `relax_transverse = true` 与 `false`**\
   若把本例改为 `relax_transverse = false`（固定横向截面积），预测 `Stress_3D(GPa)` 曲线与 `UTS` 会升高还是降低，并给出物理理由。

   *验收思路*：禁止泊松收缩会引入额外的横向拉应力，三轴拉应力状态使表观轴向刚度（接近 $C_{11}$ 而非 $E$）和峰值位置发生明显改变。

## 参考文献

1. D. Roundy, C. R. Krenn, M. L. Cohen, and J. W. Morris, Jr., *Ideal Shear Strengths of fcc Aluminum and Copper*, Phys. Rev. Lett. **82**, 2713–2716 (1999).
2. S. Ogata, J. Li, and S. Yip, *Ideal Pure Shear Strength of Aluminum and Copper*, Science **298**, 807–811 (2002).
