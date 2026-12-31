# 06 · 双层 BN 滑移能面与剪切响应

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`gsfe` · 算例：`examples/gsfe_BN` · 编辑日期：2026-12-25**

二维层状材料（h-BN、石墨烯、MoS₂）为什么能做固体润滑剂，或者不同堆垛（AA / AB / AA'）之间滑移要克服多大阻力？广义层错能（GSFE，又称 $\gamma$ 面）把上层相对下层在二维晶格内逐点平移，记录每处堆垛的能量起伏与层间呼吸间距，并沿实际滑移距离求斜率给出局部剪切应力。本章以 4 原子双层 BN 的 $9\times 9$ 网格扫描为主干，重点提醒两个新手最容易看晕的坑：**能量零点约定**与**傅里叶插值过冲**。

## 1. 功能用途

在配置 `gsfe` 前，先选准层间弛豫模式 `relax_mode`：

```{tabularcolumns} \X{22}{100}\X{32}{100}\X{46}{100}
```

| `relax_mode` | 允许自由度 | 物理场景与提醒 |
| --- | --- | --- |
| `clamped` | 全部原子冻结 | 刚性近似参考，忽略层间“起伏呼吸”，通常高估势垒 |
| `relax_z` | 仅沿法向 $z$ 弛豫（本章默认） | 阻止原子滑回最低能堆垛，同时捕捉层间距随堆垛的胀缩 |
| `full_internal` | 放开内部自由度（对层质心约束） | 适用于多层板层或复杂范德华异质结 |
| `rigid` | 将移动层视作刚体整体平移 | 保持分子/层内刚性构型 |

注意本例的边界：**三维周期含真空胞按单个滑移面面积 $A$ 归一化**，若构造多界面超胞需自行核对界面数量；此外，`maximum stored gamma` 只是网格上已采样的最高值，不等同于自动认证的最小能量路径（MEP）鞍点能垒。

## 2. 算法原理

令 $\mathbf u=(u_1,u_2)$ 为沿两条面内晶格基矢的分数滑移位移。广义层错能定义为相对能量除以界面面积 $A$ [1, 2]：

$$
\gamma(u_1,u_2)=\frac{E(u_1,u_2)-E_{\mathrm{ref}}}{A}
$$ (eq-gsfe)

设两条面内基矢构成矩阵 $B$ 的两列，分数滑移对应的笛卡尔平移向量 $\Delta\mathbf r$ 与恢复剪切应力 $\boldsymbol\tau_{\rm rest}$ 满足：

$$
\Delta\mathbf r=B\mathbf u
$$ (eq-slip)

$$
\boldsymbol\tau_{\rm rest}=-B^{-\mathsf T}\nabla_{\mathbf u}\gamma
$$ (eq-traction)

对六方/斜交晶格，**必须**通过 $B^{-\mathsf T}$ 把分数梯度转成笛卡尔梯度。默认 `stress_method = "fft_gradient"` 对周期 $[0,1)$ 等距网格用傅里叶微分计算：

$$
\partial_{u_i}\gamma=\operatorname{Re}\,\mathcal F^{-1}\!\left[ik_i\,\mathcal F[\gamma]\right]
$$ (eq-gsfe-fft-grad)

单位换算关系非常实用：$\gamma$ 用 **mJ/m²**、长度用 **Å** 时，上式右侧乘 **`0.01`** 即为 **GPa**（另外 `1 meV/Å² = 16.02 mJ/m²`）。维持滑移所需的外加剪切应力与恢复应力方向相反。

## 3. 操作步骤

### 3.1 输入文件与关键参数速查

进入算例目录（含[同例 JSON](../../examples/gsfe_BN/manual/task.json)、[同例 INI](../../examples/gsfe_BN/manual/task.in)与[初始结构](../../examples/gsfe_BN/manual/initial.POSCAR)），先做预检：

```bash
cd examples/gsfe_BN/manual
canvas task.in --validate-only
```

关键参数与 `src/gsfe/schema.py` 默认值对照如下：

```{tabularcolumns} \X{22}{100}\X{14}{100}\X{26}{100}\X{38}{100}
```

| 参数 | 本例取值 | schema 默认值 / 可选值 | 含义与常见误区 |
| --- | --- | --- | --- |
| `grid_mesh` | `[9, 9]` | `[20, 20]` | 真实计算的注册点数；加密显示不替代加密此网格 |
| `normal_axis` | `"z"` | `"z"`（`x` / `y` / `z`） | 必须与结构真空/层法向一致 |
| `relax_mode` | `"relax_z"` | `"relax_z"`（`clamped` / `relax_z` / `full_internal` / `rigid`） | 决定允许层间呼吸还是全内弛豫 |
| `force_tol` | `0.0001` | `0.0001` eV/Å | 每个网格点的投影力收敛阈值 |
| `max_iters` | `100` | `100` | 单点弛豫步数上限 |
| `calibrate_aa` | 默认 | `true` | 自动把参考点校准到 AA 注册，请检查日志确认首点位置 |
| `stress_method` | 默认 | `"fft_gradient"`（`fft_gradient` / `finite_diff`） | 周期二维网格推荐默认傅里叶微分 |
| `interp_spacing` | 默认 | `0.04` | 控制 `63×63` 等插值显示密度，**不增加物理采样** |

<!-- primary-four:start -->

### 3.2 INI 调用

```ini
[SYSTEM]
task_type = 'gsfe'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false

[POTENTIAL]
potential_type = 'mace'
potential_file = '../../../models/mace-mh-1.model'
compute_device = 'cpu'
tensor_dtype = 'float64'
dataset_type = 'omat_pbe'

[GSFE]
grid_mesh = [9, 9]
normal_axis = 'z'
relax_mode = 'relax_z'
force_tol = 0.0001
max_iters = 100
output_prefix = 'calculation'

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

canvas --task gsfe \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=3 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--potential.dataset-type="omat_pbe"' \
  '--gsfe.grid-mesh=[9,9]' \
  '--gsfe.normal-axis="z"' \
  '--gsfe.relax-mode="relax_z"' \
  --gsfe.force-tol=0.0001 \
  --gsfe.max-iters=100 \
  '--gsfe.output-prefix="calculation"' \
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
    "task_type": "gsfe",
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
  "gsfe": {
    "grid_mesh": [9, 9],
    "normal_axis": "z",
    "relax_mode": "relax_z",
    "force_tol": 0.0001,
    "max_iters": 100,
    "output_prefix": "calculation"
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
    'gsfe',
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
    gsfe={'grid_mesh': [9, 9],
     'normal_axis': 'z',
     'relax_mode': 'relax_z',
     'force_tol': 0.0001,
     'max_iters': 100,
     'output_prefix': 'calculation'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
```

<!-- primary-four:end -->

## 4. 输出文件

```{tabularcolumns} \X{34}{100}\X{46}{100}\X{20}{100}
```

| 文件名 | 内容与关键字段 | 核查顺序 |
| --- | --- | --- |
| `calculation_gsfe_report.txt` | 界面面积 $A$、最低采样能与堆垛坐标、最大储存 $\gamma$（mJ/m² 与 meV/Å²）、最大局部剪切应力范数、平均层间距及呼吸幅度 | 第 1 个打开 |
| `calculation_gsfe_grid.grd` | 二维 $\gamma$ 面采样网格数据 | 重绘与二次分析 |
| `calculation_gsfe_mep.dat` | 沿高对称路径抽取的滑移曲线 | 提取路径势垒 |
| `calculation_min_stacking.vasp` | 网格最低能堆垛构型 | 后续声子/性质参考 |

## 5. 结果分析

做一次快速单位与零点核验：
- **mJ/m² 与 meV/Å² 换算**：报告给出的最大储存 $\gamma$ 为 `0.75 meV/Å²`（精确 `0.7465`），乘以 `16.02` 得 **11.96 mJ/m²**，完全吻合；这比刚性共价层错小得多，正体现双层 BN 弱范德华层间作用。
- **辨析两处能量零点**：保存的 `calculation_gsfe_grid.grd` / 报告**以最低采样能量为零**（`[0.33, 0.67]` 堆垛为 `0.00`，起点 `[0.00, 0.00]` 为 `+11.96 mJ/m²`）；而终端运行日志**以首个采样点为零**，故最低点打印 `-11.96 mJ/m²`。二者完全等价，切勿误判为符号错误。
- **层间呼吸效应**：平均层间距为 `3.97 Å`，呼吸起伏幅度 `0.05 Å`——若误用 `clamped` 模式冻死法向，势垒会被高估。

检查建议保存在 [reference.json](../../examples/gsfe_BN/reference.json)（不含实验数值）。

<!-- tutorial-results:start -->
### 归档计算结果（run03：继承检查点后完成）

使用 `mace-mh-1.model` 的 `omat_pbe` head，9×9 位移网格，允许层间法向弛豫。
原始 run01 在 900.00 秒时限达到时保留了 54/81 个状态；run03 复制并继承检查点，
完成其余网格。本次 run02 因续算配置路径错误而未启动计算，错误日志也保留。

```{tabularcolumns} \X{48}{100}\X{52}{100}
```

| 量 | 本次结果 |
| --- | --- |
| 最低采样能量 | -35.10 eV/胞 |
| 界面面积 | 5.45 Å² |
| 最低点分数位移 | [0.33, 0.67] |
| 以最低采样能量为零的最大储存 γ | 11.96 mJ/m² |
| 最大局部剪切应力范数 | 0.13 GPa |

输出数据以最低采样能量为零，因此起始位移点为 11.96 mJ/m²；
运行日志则以第一个采样点为参考，最低点显示为 -11.96 mJ/m²。
二者使用不同零点，并不矛盾。允许相对于初始点出现负值。

储存的最大 γ 不是已证明的最小能量路径鞍点；最大局部剪切应力也不是普适的
脱钉阈值。主图使用实际保存的 63×63 Fourier 插值网格，在笛卡尔坐标中显示真实平行四边形晶胞；
白色小点表示 9×9 个独立采样点。插值只改善显示，不增加独立物理采样。
辅助图保留 9×9 分数坐标采样。笛卡尔重绘脚本 (外部参考 `manual/tools/redraw_gsfe_cartesian.py`)
和采样图脚本 (外部参考 `manual/tools/redraw_gsfe_for_manual.py`)均由保存的数据绘图。
本次尚未完成网格密度、真空层厚度及势函数依赖的收敛研究。

网格数据 (本地归档 `benchmark/tutorial_runs/gsfe_BN/run03/calculation/calculation_gsfe_grid.grd`) ·
路径数据 (本地归档 `benchmark/tutorial_runs/gsfe_BN/run03/calculation/calculation_gsfe_mep.dat`) ·
报告 (本地归档 `benchmark/tutorial_runs/gsfe_BN/run03/calculation/calculation_gsfe_report.txt`) ·
第一次运行日志 (本地归档 `benchmark/tutorial_runs/logs/gsfe_BN_run01.log`) ·
路径错误日志 (本地归档 `benchmark/tutorial_runs/logs/gsfe_BN_run02.log`) ·
续算日志 (本地归档 `benchmark/tutorial_runs/logs/gsfe_BN_run03.log`) ·
续算输入 (本地归档 `benchmark/tutorial_runs/configs/gsfe_BN/resume.json`) ·
运行哈希 (本地归档 `manual/_static/results/gsfe_BN/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/gsfe_BN/task.json`) · [绘图设置](../../examples/gsfe_BN/manual/plot.in)。

<!-- structure-results:start -->
### 结构结果与关键几何参数

```{tabularcolumns} \X{34}{100}\X{28}{100}\X{38}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 最低采样能量堆垛 | B2N2；4 原子 | a,b,c = 2.51, 2.51, 11.61 Å |
| 晶胞夹角 α,β,γ | 度 | 90.00, 90.00, 120.00 |
| 体积 / 最短原子间距（MIC） | 63.34 Å³ | 1.45 Å |

下载最低采样能量堆垛坐标 (本地归档 `manual/_static/results/structures/gsfe_BN_01.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/gsfe_BN/run03/calculation/calculation_min_stacking.vasp`)

取 9×9 实际采样点中的最低能结构，分数滑移为 (1/3, 2/3)；图中面内重复 2×2，表格体积包含真空。

<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 常见问题与收敛检查

1. **运行日志出现负的 `gamma`，误以为计算出错**
   - *原因*：日志以首点（若为 AA 堆垛则是高能点）为零点，滑移到更稳堆垛时自然为负。
   - *改法*：读最终报告与 `.grd` 文件时核对零点说明，两者差一个常数平移。
2. **插值色面最低值低于已采样最低点**
   - *原因*：傅里叶插值在陡峭处可能产生过冲（Gibbs 现象），不代表真实存在更低能构型。
   - *改法*：把插值极小点当作候选坐标，直接在该点补跑一次真实能量计算。
3. **续算时报检查点/配置路径错误**
   - *原因*：如 `run02` 日志所示，复制 `checkpoint.json` 续算时未对齐相对路径。
   - *改法*：保持原目录层级或改用 JSON 显式核对输入与检查点路径。
4. **真空层过薄产生层间周期镜像伪相互作用**
   - *原因*：本例 `c = 11.61 Å` 的总高度包含双层厚度与真空，需检验镜像隔离是否足够。
   - *改法*：逐步增加真空层厚度并复查最大储存 $\gamma$ 与呼吸幅度 `d_z`。

```{tabularcolumns} \X{18}{100}\X{32}{100}\X{50}{100}
```

| 检查维度 | 可执行的比较思路 | 重点观察量 |
| --- | --- | --- |
| 面内网格 | `9×9` → `15×15` → `21×21` | 最低能堆垛位置、路径势垒与最大剪切应力 |
| 真空厚度 | 加厚 $c$ 轴并确认层分组未变 | 储存 $\gamma$ 与平均层间距是否稳定 |
| 弛豫模式 | `clamped` vs `relax_z` | 呼吸弛豫对势垒高度的修正 |

### 源码与回归案例

- [参数 schema](../../src/gsfe/schema.py)
- [计算 engine](../../src/gsfe/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/gsfe.py`)
- [GSFE 物理与数值约定](../../src/gsfe/README.md)

<!-- tutorial-calls:start 0:examples/calculation_modes/gsfe_relax_z/task.json -->

## 附例：限制法向松弛的层错扫描（精简对照）

本附例在单条路径（`0 0 -> 0 .025 [3]`）上演示 `relax_mode = "relax_z"`：保持面内滑移位置固定，仅沿法向坐标 $z$ 弛豫至局部极小 $z_*(\mathbf u)$：

$$
\gamma_z(\mathbf u)=\frac{E(\mathbf u,z_*(\mathbf u))-E_{\mathrm{ref}}}{A}
$$ (eq-gsfe-z)

JSON/CLI/API 入口与第 3 节相同，自动化调用直接读取 [task.json](../../examples/calculation_modes/gsfe_relax_z/task.json) 或用 `canvas --template gsfe --format json` 配合 `--validate-only`。进入目录保存 `tutorial.in` 后执行 `canvas --run tutorial.in --result-file receipt.json`：

```bash
cd examples/calculation_modes/gsfe_relax_z
```

```ini
[SYSTEM]
task_type = 'gsfe'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false
output_prefix = 'result'

[POTENTIAL]
potential_type = 'mace'
potential_file = '../../../models/mace-mh-1.model'
compute_device = 'cpu'
tensor_dtype = 'float64'
dataset_type = 'omat_pbe'

[GSFE]
grid_mesh = [3, 3]
normal_axis = 'z'
relax_mode = 'relax_z'
force_tol = 0.02
max_iters = 35
path_segments = '0 0 -> 0 .025 [3]'
```

读取结果时切忌先把两个约为 `-35.10 eV` 的绝对总能舍入到两位小数再相减——那样会把仅零点几 meV 的滑移能量差彻底抹掉，务必直接读取 `gamma` 列或原始高精度能量差。

<!-- tutorial-calls:end -->

## 7. 本章思考与上机练习题

1. **手算单位换算与验证双零点约定**\
   打开 calculation_gsfe_report.txt (本地归档 `benchmark/tutorial_runs/gsfe_BN/run03/calculation/calculation_gsfe_report.txt`)，验证 `0.7465 meV/Å² × 16.0218` 是否等于 `11.96 mJ/m²`；再解释为何报告给出 `+11.96 mJ/m²` 而终端日志打印 `-11.96 mJ/m²`。

   *验收思路*：数值吻合；指出报告以网格最低能（`[0.33, 0.67]`）为零点，日志以首个采样点（`[0.00, 0.00]`）为零点。

2. **绝对能量舍入导致的有效数字丢失**\
   已知界面面积 `5.45 Å²`、最大储存 $\gamma$ 为 `11.96 mJ/m²`。反算整个双层晶胞的总能量起伏 $\Delta E$（单位 meV），并说明为何不能先把 `-35.10 eV` 四舍五入到两位小数再相减。

   *验收思路*：$\Delta E = 0.7465 \times 5.4549 \approx 4.07\ \text{meV} = 4.07\times 10^{-3}\ \text{eV}$，已经小于 `0.01 eV` 的小数第二位。

3. **对比 `clamped` 与 `relax_z` 对势垒的影响**\
   复制 `examples/gsfe_BN/manual/` 并在小网格（如 `3×3` 或沿 `0 0 -> 1 0` 路径）分别运行 `relax_mode = "clamped"` 与 `"relax_z"`，对比高能 AA 堆垛的 $\gamma$ 差值。

   *验收思路*：刚性 `clamped` 无法释放层间排斥呼吸（本例起伏约 `0.05 Å`），通常给出高于 `relax_z` 的表观势垒。

4. **识别傅里叶插值过冲**\
   为什么在本章 `63×63` 笛卡尔色图中出现比白点（`9×9` 实际采样点）更低的色块时，不能直接把它写进论文作为新的亚稳堆垛？

   *验收思路*：指出 Fourier 插值仅改变显示分辨率、不新增物理采样，任何新极小值或鞍点候选都必须回到该分数坐标补跑实际单点/弛豫计算。

5. **检查六方面内晶格的应力变换**\
   说明为何在双层 BN（$\gamma_{\rm cell} = 120.00^\circ$）上不能直接把 $\partial_{u_1}\gamma$ 与 $\partial_{u_2}\gamma$ 分别当成 $x$ 与 $y$ 方向的恢复应力分量。

   *验收思路*：必须通过式 {eq}`eq-traction` 中的面内基矢逆转置 $B^{-\mathsf T}$ 将斜交分数梯度映射回正交笛卡尔坐标系。

## 参考文献

1. V. Vitek, *Intrinsic stacking faults in body-centred cubic crystals*, Philos. Mag. **18**, 773–786 (1968).
2. E. Kaxiras and M. S. Duesbery, *Free energies of generalized stacking faults in Si and implications for the brittle-ductile transition*, Phys. Rev. Lett. **70**, 3752–3755 (1993).
