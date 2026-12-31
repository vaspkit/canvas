# 10 · Al 的热膨胀、热容和温度依赖体模量

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`qha` · 算例：`examples/qha_Al` · 编辑日期：2026-12-25**

第 02 章的静态 EOS 只能描绘 0.00 K（还不包含零点振动）的冷曲线，回答不了“晶体加热后膨胀多少、体模量变软多少、定压热容 $C_P$ 怎么超过 Dulong–Petit 极限”。准谐近似（QHA）把简谐声子计算铺开到一组不同体积上，在每个体积计算振动自由能 $F_{\rm vib}(V,T)$，让平衡体积随温度自然向更软、更大的晶胞滑动。本章以一原子 FCC Al 原胞（9 个体积、`4×4×4` 超胞、`16³` 网格）为主干，直接与 NIST 固态 Al Shomate 热容评估值逐温对比，并附带一个 FCC Ar 精简对照算例。

## 1. 功能用途

在配置 `qha` 前，先明确它的核心物理假设：所有非谐热膨胀都通过**频率对体积的依赖 $\omega(V)$** 来间接引入，而在每个固定体积内部仍把原子振动当作简谐振子。因此：
- 温度不高（通常低于熔点约 2/3）且各体积点均**无显著虚频**时，QHA 对热膨胀、$B_T(T)$ 和晶格热容非常可靠；
- 对于金属（如 Al），总实验热容还包含低温/高温的电子热容贡献，以及接近熔点时的显式非谐效应；
- 每个固定体积**只能**弛豫内部原子坐标（`relax_atoms = true`），绝不能放开任意变胞优化，否则全部体积点会塌缩到同一个平衡点。

方法背景亦可对照 [Phonopy QHA](https://phonopy.github.io/phonopy/qha.html)。

## 2. 算法原理

### 2.1 亥姆霍兹自由能与热力学导数链

在固定体积 $V$ 和温度 $T$ 下，总亥姆霍兹自由能由静态晶格能与谐声子振动自由能相加而成（注意 $T = 0.00\ \text{K}$ 时仍有零点能 $\sum\frac12\hbar\omega$，因此 QHA 的 0.00 K 平衡体积通常略大于纯静态 EOS）：

$$
F(V,T)=E_{\mathrm{static}}(V)+F_{\mathrm{vib}}(V,T)
$$ (eq-qha-f)

$$
F_{\mathrm{vib}}=\sum_{\mathbf q,s}w_{\mathbf q}\left[\frac{\hbar\omega}{2}+k_BT\ln(1-e^{-\hbar\omega/(k_BT)})\right]
$$ (eq-vib-f)

令 $x=\hbar\omega/(k_BT)$，每个原胞的定容热容为：

$$
C_V=k_B\sum_{\mathbf q,s}w_{\mathbf q}\frac{x^2 e^x}{(e^x-1)^2}
$$ (eq-cv)

对每个温度 $T$ 的自由能曲线 $F(V,T)$ 用 EOS 模型拟合，极小点位置给出零压平衡体积 $V(T)$，二阶曲率给出等温体模量 $B_T(T)$ [1, 2]：

$$
V(T)=\underset{V}{\operatorname{arg\,min}}\,F(V,T)
$$ (eq-qha-v)

$$
B_T=V\left(\frac{\partial^2 F}{\partial V^2}\right)_T
$$ (eq-qha-b)

由平衡体积对温度的导数依次派生体膨胀系数 $\alpha_V$、等效各向同性线膨胀系数 $\alpha_L$、定压热容 $C_P$ 以及热力学 Grüneisen 参数 $\gamma_{\rm th}$：

$$
\alpha_V=\frac1V\left(\frac{\partial V}{\partial T}\right)_P
$$ (eq-qha-alpha)

$$
\alpha_L=\frac{\alpha_V}{3}
$$ (eq-qha-linear)

$$
C_P-C_V=T V\alpha_V^2 B_T
$$ (eq-qha-cp)

$$
\gamma_{\rm th}=\frac{V\alpha_V B_T}{C_V}
$$ (eq-qha-thermal-gamma)

注意单位对齐：当 $V$ 以 Å³/胞、$B_T$ 以 GPa 计，程序把乘积转为 `J/(mol-cell·K)`；当 $T \to 0.00\ \text{K}$ 且 $C_V = 0$ 时，$\gamma_{\rm th}$ 留空为 **`NaN`**（未定义极限，切勿手动补零）。

## 3. 操作步骤

### 3.1 输入文件与关键参数速查

进入算例目录（含[同例 JSON](../../examples/qha_Al/manual/task.json)、[同例 INI](../../examples/qha_Al/manual/task.in)和[初始结构](../../examples/qha_Al/manual/initial.POSCAR)），先做预检：

```bash
cd examples/qha_Al/manual
canvas task.in --validate-only
```

关键参数与 `src/qha/schema.py` 默认值对照如下：

```{tabularcolumns} \X{22}{100}\X{14}{100}\X{26}{100}\X{38}{100}
```

| 参数 | 本例取值 | schema 默认值 / 可选值 | 含义与常见误区 |
| --- | --- | --- | --- |
| `eos_model` | `"bm3"` | `"bm3"`（`bm3` / `vinet` / `murnaghan` / `bm4` / `poirier_tarantola`） | 每个温度用来拟合 $F(V,T)$ 的状态方程 |
| `strain_range` | `0.07` | `0.06` | **体积**相对幅度，须能包住最高温膨胀后的 $V(T)$ |
| `num_volumes` | `9` | `7` | 体积采样点数；高阶拟合需更多冗余点 |
| `supercell_matrix` | `[4, 4, 4]` | `[2, 2, 2]` | 每个体积都要算一次该超胞的 IFC2，计算量随点数线性增长 |
| `qpoint_mesh` | `[16, 16, 16]` | `[16, 16, 16]` | 振动自由能积分网格 |
| `finite_disp` | `0.01` | `0.01` Å | 所有体积点保持一致 |
| `temp_min` / `temp_max` | `0.0` / `800.0` | `0.0` / `1000.0` K | 高温端先检验自由能极小是否越界 |
| `temp_step` | `10.0` | `10.0` K | 温度差分步长；过细无法消除体积拟合噪声 |
| `relax_atoms` | `true` | `true` | 固定体积下允许内部坐标弛豫 |

下面四节完整展示一级主干任务的四种等价入口。导出模板可执行 `canvas --template qha --format json --output template.json`。

<!-- primary-four:start -->

### 3.2 INI 调用

```ini
[SYSTEM]
task_type = 'qha'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false

[POTENTIAL]
potential_type = 'mace'
potential_file = '../../../models/mace-mh-1.model'
dataset_type = 'omat_pbe'
compute_device = 'cpu'
tensor_dtype = 'float64'

[QHA]
eos_model = 'bm3'
strain_range = 0.07
num_volumes = 9
relax_atoms = true
force_tol = 0.001
finite_disp = 0.01
supercell_matrix = [4, 4, 4]
qpoint_mesh = [16, 16, 16]
temp_min = 0.0
temp_max = 800.0
temp_step = 10.0
output_prefix = 'qha'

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

canvas --task qha \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=3 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.dataset-type="omat_pbe"' \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--qha.eos-model="bm3"' \
  --qha.strain-range=0.07 \
  --qha.num-volumes=9 \
  --qha.relax-atoms=true \
  --qha.force-tol=0.001 \
  --qha.finite-disp=0.01 \
  '--qha.supercell-matrix=[4,4,4]' \
  '--qha.qpoint-mesh=[16,16,16]' \
  --qha.temp-min=0.0 \
  --qha.temp-max=800.0 \
  --qha.temp-step=10.0 \
  '--qha.output-prefix="qha"' \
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
    "task_type": "qha",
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
  "qha": {
    "eos_model": "bm3",
    "strain_range": 0.07,
    "num_volumes": 9,
    "relax_atoms": true,
    "force_tol": 0.001,
    "finite_disp": 0.01,
    "supercell_matrix": [4, 4, 4],
    "qpoint_mesh": [16, 16, 16],
    "temp_min": 0.0,
    "temp_max": 800.0,
    "temp_step": 10.0,
    "output_prefix": "qha"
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
    'qha',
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
    qha={'eos_model': 'bm3',
     'strain_range': 0.07,
     'num_volumes': 9,
     'relax_atoms': True,
     'force_tol': 0.001,
     'finite_disp': 0.01,
     'supercell_matrix': [4, 4, 4],
     'qpoint_mesh': [16, 16, 16],
     'temp_min': 0.0,
     'temp_max': 800.0,
     'temp_step': 10.0,
     'output_prefix': 'qha'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
```

<!-- primary-four:end -->

## 4. 输出文件

```{tabularcolumns} \X{36}{100}\X{44}{100}\X{20}{100}
```

| 文件名 | 内容与关键字段 | 核查顺序 |
| --- | --- | --- |
| `calculation_qha_report.txt` | 0.00 K 与 300.00 K 对比摘要（$V_0, a_{\rm equiv}, \alpha_V, \alpha_L, B_T, B_S, C_V, C_P, \gamma_{\rm th}, F_0$） | 第 1 个打开 |
| `calculation_qha_thermal_expansion.dat` | 温度序列 $V(T), a_{\rm equiv}(T), \alpha_V(T), \alpha_L(T), B_T(T)$ | 查极小值是否越界 |
| `calculation_qha_thermo_properties.dat` | 温度序列 $C_V, C_P, C_P-C_V, \gamma_{\rm th}, B_S$ | 对接热力学实验 |
| `calculation_qha_fv_curves.dat` | 各温度下的 $F(V,T)$ 自由能曲线 | 检查曲率平滑度 |

## 5. 结果分析

先分清常规胞晶格常数与等效边长（FCC Al 常规胞含 4 个单原子原胞）：

$$
a_{\mathrm{conv}}=(4V_{\mathrm{prim}})^{1/3}
$$ (eq-al-a)

$$
a_{\mathrm{equiv}}=V_{\mathrm{prim}}^{1/3}
$$ (eq-al-equiv)

再挑 300.00 K 一行做三次热力学恒等式手算核验（数据取自 `calculation_qha_report.txt`）：
1. **核对 $C_P - C_V$**：代入 $T = 300.00$ K、$V = 16.75\times 10^{-30}\times 6.02\times 10^{23}\ \text{m}^3/\text{mol-atom}$、$\alpha_V = 6.01\times 10^{-5}\ \text{K}^{-1}$ 与 $B_T = 83.30\ \text{GPa}$：

   $$
   C_P - C_V = T V \alpha_V^2 B_T \approx 0.91\ \mathrm{J/(mol\text{-}atom\cdot K)}
   $$

   与报告 `23.96 - 23.05 = 0.91` 精确吻合！
2. **核对 Grüneisen 参数与绝热体模量**：$\gamma_{\rm th} = V\alpha_V B_T / C_V \approx 2.19$，而 $B_S = B_T (C_P/C_V) = 83.30\times (23.96/23.05) = 86.60\ \text{GPa}$，均与报告完全一致。
3. **检查 Dulong–Petit 极限**：经典高温谐振子极限 `3R = 24.94 J/(mol-atom·K)` 只约束 **`Cv`**（800.00 K 为 `24.71`），**不约束 `Cp`**（800.00 K 已达 `29.23`）。

<!-- tutorial-results:start -->
### 归档计算结果（run01）

使用 `mace-mh-1.model` 的 `omat_pbe` head、一原子 Al 原胞，
9 个体积点和 BM3 拟合。300.00 K 的主要结果如下：

```{tabularcolumns} \X{42}{100}\X{58}{100}
```

| 量 | 结果 |
| --- | --- |
| 平衡体积 | 16.75 Å³/原胞 |
| 定容 / 定压热容 | 23.05 / 23.96 J/(mol-atom·K) |
| 等效线膨胀系数 | 20.05 micro/K |
| 等温 / 绝热体模量 | 83.30 / 86.60 GPa |

0–800.00 K 的拟合平衡体积都在本次采样体积区间
15.45–17.77 Å³ 内，且离散温度点均满足 $C_P \ge C_V$。
这是必要的一致性检查，不能替代体积窗口、声子超胞和 q 网格收敛。

[NIST 固相 Shomate 拟合](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7429905&Mask=2)
在 300.00 K 给出 24.25 J/(mol·K)，本次 $C_P$ 低 1.19%。
参考值是 1.00 bar 的总热容，而本次 QHA 未加入电子和显式非谐贡献；
两者的差异不能仅归结于数值积分误差。温度继续升高时要特别关注 QHA 的适用范围。

热膨胀数据 (本地归档 `benchmark/tutorial_runs/qha_Al/run01/calculation/calculation_qha_thermal_expansion.dat`) ·
热力学数据 (本地归档 `benchmark/tutorial_runs/qha_Al/run01/calculation/calculation_qha_thermo_properties.dat`) ·
报告 (本地归档 `benchmark/tutorial_runs/qha_Al/run01/calculation/calculation_qha_report.txt`) ·
实验比较 (本地归档 `benchmark/tutorial_runs/qha_Al/run01/experiment/experimental_comparison.txt`) ·
日志 (本地归档 `benchmark/tutorial_runs/logs/qha_Al_run01.log`) ·
输入与结果哈希 (本地归档 `manual/_static/results/qha_Al/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/qha_Al/task.json`) · [绘图设置](../../examples/qha_Al/manual/plot.in)。

<!-- experimental-comparison:start -->
### 温度依赖的实验对照

下表读取保存的 `experimental_comparison.txt`，参考为 [NIST WebBook 固相 Al Shomate 拟合](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7429905&Mask=2)（1.00 bar 总定压热容，有效区间 `298–933.00 K`）：

```{tabularcolumns} \X{22}{100}\X{26}{100}\X{26}{100}\X{26}{100}
```

| 温度（K） | QHA Cp | NIST Cp | 相对偏差 |
| ---: | ---: | ---: | ---: |
| 300 | 23.96 | 24.25 | -1.19% |
| 400 | 25.28 | 25.78 | -1.92% |
| 500 | 26.25 | 26.84 | -2.19% |
| 600 | 27.15 | 27.89 | -2.67% |
| 700 | 28.11 | 29.10 | -3.42% |
| 800 | 29.23 | 30.56 | -4.34% |

热容单位为 `J/(mol-atom·K)`。室温偏差仅 `-1.19%`，升至 800.00 K 扩大至 `-4.34%`——这恰好反映了金属电子热容与显式非谐贡献随温度升高而变显著的物理趋势。

保存的完整实验比较 (本地归档 `benchmark/tutorial_runs/qha_Al/run01/experiment/experimental_comparison.txt`)
<!-- experimental-comparison:end -->

<!-- structure-results:start -->
### 平衡晶格参数

单原子 fcc Al 原胞按式 {eq}`eq-al-a` 换算常规胞晶格常数。这一步仅涉及几何换算。

```{tabularcolumns} \X{34}{100}\X{33}{100}\X{33}{100}
```

| 状态 | 原胞体积（Å³） | 等效立方常规胞 a（Å） |
| --- | ---: | ---: |
| 0.00 K | 16.56 | 4.05 |
| 100.00 K | 16.58 | 4.05 |
| 300.00 K | 16.75 | 4.06 |
| 500.00 K | 16.97 | 4.08 |
| 800.00 K | 17.40 | 4.11 |

原始数值文件 (本地归档 `benchmark/tutorial_runs/qha_Al/run01/results.npz`)

<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 常见问题与收敛检查

### 6.1 典型报错与异常排查

1. **高温下体模量 $B_T(T)$ 或热膨胀 $\alpha_V$ 突然折返/发散**
   - *原因*：最高温的平衡体积 $V(T)$ 已经撞到或滑出采样体积区间边界，导致外推曲率失真。
   - *改法*：扩大 `strain_range` 并增加 `num_volumes`，确保最高温 $V(T)$ 稳稳留在区间内部。
2. **报告中 `0.00 K` 处的 Grüneisen 参数显示 `nan`**
   - *原因*：零温极限 $C_V = 0$，式 {eq}`eq-qha-thermal-gamma` 分母为零，属于正常未定义极限。
   - *改法*：不要手动补零；画图时从低温非零温区开始绘制。
3. **看到 800.00 K 的 `Cp = 29.23` 超过 Dulong–Petit 极限以为算错了**
   - *原因*：混淆了 $C_V$ 与 $C_P$；Dulong–Petit（`24.94 J/(mol-atom·K)`）仅是谐振子 $C_V$ 的上限。
   - *改法*：对照 `Cv` 列（本例 800.00 K 为 `24.71 < 24.94`）。
4. **某些大膨胀体积点出现声子虚频**
   - *原因*：晶体在过度拉伸区接近动力学失稳，虚频模式不能直接代入谐振子自由能对数项。
   - *改法*：检查 `strain_range` 是否过大或该材料在目标温度已超出 QHA 适用范围（可转看第 11 章 `sscha`）。

### 6.2 收敛性检查表

```{tabularcolumns} \X{18}{100}\X{32}{100}\X{50}{100}
```

| 检查维度 | 可执行的比较思路 | 重点观察量 |
| --- | --- | --- |
| 体积窗口与模型 | `9 → 11` 点，对比 `bm3` / `vinet` | $V(T)$ 是否位于区间内、$B_T(T)$ 漂移 |
| 声子精度 | `4³ → 5³` 超胞、`16³ → 20³` 网格 | $C_V$、$C_P$、$\alpha_V$ 与 $B_T$ |
| 温度离散 | `temp_step`: `10.0 → 5.0` K | 数值微分 $\alpha_V$ 与 $C_P-C_V$ 的平滑度 |

### 源码与回归案例

- [参数 schema](../../src/qha/schema.py)
- [计算 engine](../../src/qha/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/qha.py`)

<!-- tutorial-calls:start 0:examples/tutorial_calls/qha_Ar/task.json -->

## 附例：FCC Ar 多体积自由能与绝热体模量（精简对照）

对每个温度拟合式 {eq}`eq-qha-f` 并得到等温体模量 $B_T$ 后，在热容非零且单位一致时，绝热体模量满足：

$$
B_S=B_T\frac{C_P}{C_V}
$$ (eq-bs)

热膨胀使 $C_P > C_V$，因此绝热压缩（来不及散热）总比等温压缩更硬（$B_S > B_T$）。本附例用轻量的 LJ FCC Ar（`strain_range = 0.14`、`num_volumes = 7`、`temp_max = 40.0` K）快速演示整个多体积自由能流程。JSON/CLI/API 结构同第 3 节，自动化调用读取 [task.json](../../examples/tutorial_calls/qha_Ar/task.json) 或用 `canvas --template qha --format json` 配合 `--validate-only`。进入目录保存 `tutorial.in` 后执行 `canvas --run tutorial.in --result-file receipt.json`：

```bash
cd examples/tutorial_calls/qha_Ar
```

```ini
[SYSTEM]
task_type = 'qha'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false
output_prefix = 'result'

[POTENTIAL]
potential_type = 'lj'
lj_epsilon = 0.01032
lj_sigma = 3.405
lj_cutoff = 5.5

[QHA]
eos_model = 'bm3'
strain_range = 0.14
num_volumes = 7
relax_atoms = false
force_tol = 0.001
finite_disp = 0.01
supercell_matrix = [3, 3, 3]
qpoint_mesh = [4, 4, 4]
temp_min = 0.0
temp_max = 40.0
temp_step = 20.0
```

核查输出时优先确认 0/20/40 K 的自由能最低点均落在 7 个采样体积内部，并检验 $B_S > B_T$。

<!-- tutorial-calls:end -->

## 7. 本章思考与上机练习题

1. **手算验证热力学恒等式（300.00 K Al）**\
   读取 calculation_qha_report.txt (本地归档 `benchmark/tutorial_runs/qha_Al/run01/calculation/calculation_qha_report.txt`) 的 300.00 K 列，代入式 {eq}`eq-qha-cp`、{eq}`eq-qha-thermal-gamma` 和 {eq}`eq-bs`，逐项核对 $C_P - C_V$、$\gamma_{\rm th}$ 和 $B_S$。

   *验收思路*：得 $C_P - C_V \approx 0.91\ \text{J/(mol-atom}\cdot\text{K)}$、$\gamma_{\rm th} \approx 2.19$、$B_S \approx 86.60\ \text{GPa}$，与报告一致。

2. **区分 `a_conv` 与 `a_equiv`**\
   利用 300.00 K 平衡体积 `16.75 Å³/原胞`，分别算出 `a_conv` 和 `a_equiv`，解释为什么报告同时打印 `a_equiv = 2.56 Å` 却不能把它当成 FCC Al 的晶格常数。

   *验收思路*：FCC 常规胞含 4 个原胞，`a_conv = (4×16.75)^(1/3) ≈ 4.06 Å`；`a_equiv = 16.75^(1/3) ≈ 2.56 Å` 仅是体积立方根。

3. **解读 Dulong–Petit 极限与 `Cp > 24.94`**\
   从本章实验对照表指出 500–800.00 K 的 `Cp` 为何均高于经典 Dulong–Petit 极限 `24.94 J/(mol-atom·K)`，并查阅报告说明同温下 `Cv` 是否仍低于该极限。

   *验收思路*：800.00 K 的 `Cv = 24.71 < 24.94`；`Cp` 因热膨胀做功项 $TV\alpha_V^2 B_T$ 而超过 `3R`。

4. **为什么 `0.00 K` 处的 `gamma` 是 `nan`？**\
   结合式 {eq}`eq-qha-thermal-gamma` 与报告脚注，解释为何不能把 0.00 K 的 Grüneisen 参数强行填成 `0.00`。

   *验收思路*：0.00 K 时 `Cv = 0`，分子分母趋零速率取决于低温声子色散，留空为 `nan` 是诚实的未定义标记。

5. **检查 300–800.00 K 与 NIST 的偏差随温度放大的原因**\
   观察相对偏差从 `-1.19%`（300.00 K）增至 `-4.34%`（800.00 K），列出两项纯晶格 QHA 未包含的物理贡献。

   *验收思路*：金属 Al 的电子热容（$\gamma_e T$）与固定体积下的显式非谐振动贡献。

6. **为何高温 QHA 需格外警惕体积采样边界？**\
   假设 `800.00 K` 平衡体积恰好等于 `num_volumes = 9` 里的最大采样点 `17.77 Å³`，对报告中的 $\alpha_V$ 和 $B_T$ 会带来什么后果？应如何修正？

   *验收思路*：极小值落在边界说明拟合处于外推状态，必须加大 `strain_range` 重新采样使极小值回到内部。

## 参考文献

1. S. Baroni, S. de Gironcoli, A. Dal Corso, and P. Giannozzi, *Phonons and related crystal properties from density-functional perturbation theory*, Rev. Mod. Phys. **73**, 515–562 (2001).
2. A. Togo, L. Chaput, I. Tanaka, and G. Hug, *First-principles phonon calculations of thermal expansion in $\mathrm{Ti_3SiC_2}$, $\mathrm{Ti_3AlC_2}$, and $\mathrm{Ti_3GeC_2}$*, Phys. Rev. B **81**, 174301 (2010).
