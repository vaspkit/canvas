# 04 · 金刚石三阶弹性常数

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`toec` · 算例：`examples/toec_diamond` · 编辑日期：2026-12-25**

第 03 章的二阶弹性常数只能刻画胡克定律成立的线性区。一旦载荷增大、或者我们要研究声学波速随静水压的变化、热膨胀和非谐格林艾森常数，应力—应变曲线里的“弯曲”就必须靠三阶弹性常数 $C_{IJK}$ 来描述。由于三阶项比二阶项小得多，计算 `toec` 最棘手的是在“太小被噪声淹没”和“太大混入四阶高阶项”之间找到平衡。本章以金刚石立方晶系 6 个独立常数为示例，另可对照六立方张量分量的[独立重拟合](mode_independent.md#金刚石-toec-的独立张量重拟合)，并附带一个 FCC Ar 应力法对照算例。

## 1. 功能用途

`toec` 沿 symmetry-irreducible 有限形变路径采集第二 Piola–Kirchhoff（PK2）应力或能量，重建对称化三阶弹性张量 $C_{IJK}$，并派生 Murnaghan 常数 $(l, m, n)$、体模量压力导数 $dB/dP$ 和声学 Grüneisen 参数。开始计算前先核对两条关键边界：
- **必须先定好有限应变与应力定义**：CANVAS 采用 Green–Lagrange 有限应变 $\boldsymbol\eta$ 与其共轭的 PK2 应力 $\mathbf S$，绝不能把原始 Cauchy 应力直接对工程应变做二次拟合后再和文献 $C_{IJK}$ 比较。
- **本算例归档状态诚实说明**：`run01` 的 23 种变形模式（共 161 个求力点）与张量报告均已完整生成，但在绘图阶段触及 900.00 s 时限中止，因此下表所列数值来自保留下来的中间报告；后续研究应放宽时限或单独补跑完整流程并做应变窗口扫描。

## 2. 算法原理

### 2.1 Green–Lagrange 应变与 PK2 应力

令形变梯度为 $\mathbf F$、体积比 $J=\det\mathbf F$、Cauchy 应力为 $\boldsymbol\sigma$。有限应变与共轭参考构型应力定义为 [1]：

$$
\boldsymbol\eta=\frac12(\mathbf F^T\mathbf F-\mathbf I)
$$ (eq-strain)

$$
\mathbf S=J\mathbf F^{-1}\boldsymbol\sigma\mathbf F^{-T}
$$ (eq-pk2)

单位参考体积的应变能密度按 $\eta_I$ 展开到三阶（重复 Voigt 指标求和）：

$$
\frac{\Delta E}{V_0}=S_I^0\eta_I+\frac12 C_{IJ}\eta_I\eta_J+\frac16 C_{IJK}\eta_I\eta_J\eta_K+\cdots
$$ (eq-toec)

对 $\eta_I$ 求导即得应力法（`toec_method = "stress"`）拟合的二次多项式：

$$
S_I=S_I^0+\sum_J C_{IJ}\eta_J+\frac12\sum_{JK}C_{IJK}\eta_J\eta_K+\cdots
$$ (eq-third-stress)

物理直觉上，正负等幅应变下应力的**奇部**主要由二阶刚度贡献，而**偶部**直接突出三阶非线性系数。

### 2.2 对称子空间最小二乘重建

若采用能量法（`toec_method = "energy"`），沿路径 $hd$ 拟合三次项系数 $a_3(d)$ 后，按独立三阶张量基底 $T^{(a)}$ 建立线性约束：

$$
\frac{6a_3(d)}{V_0}=\sum_a c_a\sum_{IJK}T^{(a)}_{IJK}d_I d_J d_K .
$$ (eq-toec-design)

三维下 $a_3$ 以 eV、$V_0$ 以 Å³ 计时，左端单位为 eV/Å³（乘 `160.22` 换算为 GPa）；二维能量法以参考面积代替体积输出 N/m。设设计矩阵为 $A$、对称性子空间基为 $Q$，程序在子空间内求解最小二乘 [2]：

$$
c=Qy_*,\qquad y_*=\underset{y}{\operatorname{arg\,min}}\|AQy-b\|_2^2
$$ (eq-toec-symmetry-fit)

唯有投影矩阵 $AQ$ 满列秩时，所选形变路径集合才能唯一确定全部独立三阶常数。

## 3. 操作步骤

### 3.1 输入文件与关键参数速查

进入[同例 JSON](../../examples/toec_diamond/manual/task.json)与[同例 INI](../../examples/toec_diamond/manual/task.in)所在目录并先做预检（初始结构见[计算输入](../../examples/toec_diamond/manual/initial.POSCAR)）：

```bash
cd examples/toec_diamond/manual
canvas task.in --validate-only
```

关键参数与 `src/toec/schema.py` 默认值对照如下：

```{tabularcolumns} \X{22}{100}\X{14}{100}\X{26}{100}\X{38}{100}
```

| 参数 | 本例取值 | schema 默认值 / 可选值 | 含义与常见误区 |
| --- | --- | --- | --- |
| `toec_method` | `"stress"` | `"stress"`（`stress` / `energy`） | 应力二次拟合 vs 能量三次拟合；`stress` 通常更抗噪声 |
| `lattice_dim` | `"3d"` | `"3d"`（`1d` / `2d` / `3d` / `auto`） | 维数决定对称约束与归一化单位 |
| `strain_range` | `0.02` | `0.03` | 过大混入四阶项，过小被力/应力噪声淹没 |
| `num_points` | `7` | `6` | 高阶多项式拟合需冗余点，勿用恰好插值的点数 |
| `relax_atoms` | `true` | `true` | 是否允许内部坐标弛豫，直接改变非线性系数 |
| `auto_relax` | `true` | `true` | 应变前预优化参考晶胞，消除初始残余应力 $S^0$ |
| `force_tol` | `0.0001` | `0.0001` eV/Å | 保持严格收敛，否则会污染小的高阶应力/能量差 |
| `symmetry_prec` | 默认 | `0.0001` Å | 对称群判定容差 |

自动化请求也可运行 `canvas --template toec --format json --output task.json` 生成模板。

<!-- primary-four:start -->

### 3.2 INI 调用

下载[完整 INI](../../examples/toec_diamond/manual/task.in)后按原样保存（长参数保持在同一物理行），然后执行：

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

canvas --task toec \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=3 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--potential.dataset-type="omat_pbe"' \
  '--toec.lattice-dim="3d"' \
  '--toec.toec-method="stress"' \
  --toec.strain-range=0.02 \
  --toec.num-points=7 \
  --toec.relax-atoms=true \
  --toec.auto-relax=true \
  --toec.force-tol=0.0001 \
  '--toec.output-prefix="calculation"' \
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
    "task_type": "toec",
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
  "toec": {
    "lattice_dim": "3d",
    "toec_method": "stress",
    "strain_range": 0.02,
    "num_points": 7,
    "relax_atoms": true,
    "auto_relax": true,
    "force_tol": 0.0001,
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
    'toec',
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
    toec={'lattice_dim': '3d',
     'toec_method': 'stress',
     'strain_range': 0.02,
     'num_points': 7,
     'relax_atoms': True,
     'auto_relax': True,
     'force_tol': 0.0001,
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
| `calculation_toec_report.txt` | 点群/空间群、56 个独立对称分量 $C_{ijk}$（GPa）、Murnaghan $(l,m,n)$、$dB/dP$、声学 Grüneisen 参数及逐模式回归 RMSE | 第 1 个打开 |
| `calculation_toec_tensors.dat` | 原始高精度三阶张量数据 | 独立重拟合与解析 |
| `relaxed.vasp` | 应变前预优化参考晶胞 | 核查对称性与残余应力 |

以下摘录归档报告的派生非谐量片段（保留原精度）：

```text
  Murnaghan Constants   : l =     -77.01 | m =   -2484.95 | n =   -1727.18 GPa
  Bulk Modulus dB/dP    :      2.882
  Acoustic Grüneisen (g):      1.274
```

## 5. 结果分析

观察 `run01` 的六个立方独立常数：纵向压缩项 `C111` 为 `-5166.44 GPa`，强负值符合物质“压缩越紧越硬”的物理特征；剪切相关项 `C166` 为 `-2824.90 GPa`、`C123` 为 `+357.36 GPa`。**三阶常数可正可负，不能单凭符号判定晶体稳定性**。此外，对比报告给出的体模量压力导数 $dB/dP = 2.88$ 与第 02 章金刚石 Vinet EOS 给出的 $B'_0 = 3.71$，差异说明 `toec` 当前在 `strain_range = 0.02` 下的高阶收敛以及与大窗口 EOS 的对应关系仍值得进一步扫参排查。

本例检查建议保存在 [reference.json](../../examples/toec_diamond/reference.json)（不含实验 TOEC 对照数值）。

<!-- tutorial-results:start -->
### 本次运行的中间结果（run01，绘图阶段超时）

使用 `mace-mh-1.model` 的 `omat_pbe` head，弛豫离子应力–应变法，
23 种变形模式、每种 7 个应变点、最大应变 ±2.00%。161 个求力点和张量报告
已生成；绘图阶段达到 900.00 秒运行时限被终止，因此 **整个算例未完整结束**，
以下仅是保留报告中的中间结果。

```{tabularcolumns} \X{46}{100}\X{54}{100}
```

| 立方体系独立常数 | 报告值（GPa） |
| --- | ---: |
| C111 | -5166.44 |
| C112 | -1556.35 |
| C123 | 357.36 |
| C144 | -305.30 |
| C166 | -2824.90 |
| C456 | -863.59 |

不同三阶常数可以为正或负，单凭符号不能判定体系是否稳定。
报告中模式拟合的 $R^2$ 和残差反映所选应变范围内的拟合表现；高 $R^2$ 不证明三阶
系数已对应变幅度、力精度或拟合模型收敛。尚未完成应变范围扫描及独立程序对照。
仅保留了超时前已生成的两个代表性拟合图，不能把它们当作完整图集。

张量报告 (本地归档 `benchmark/tutorial_runs/toec_diamond/run01/calculation/calculation_toec_report.txt`) ·
原始张量 (本地归档 `benchmark/tutorial_runs/toec_diamond/run01/calculation/calculation_toec_tensors.dat`) ·
超时状态 (本地归档 `benchmark/tutorial_runs/logs/toec_diamond_run01.json`) ·
运行日志 (本地归档 `benchmark/tutorial_runs/logs/toec_diamond_run01.log`) ·
记录哈希 (本地归档 `manual/_static/results/toec_diamond/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/toec_diamond/task.json`) · [绘图设置](../../examples/toec_diamond/manual/plot.in)。

<!-- structure-results:start -->
### 结构结果与关键几何参数

```{tabularcolumns} \X{34}{100}\X{28}{100}\X{38}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 力常数或应变计算参考结构 | C2；2 原子 | a,b,c = 2.54, 2.54, 2.54 Å |
| 晶胞夹角 α,β,γ | 度 | 58.69, 58.69, 58.69 |
| 体积 / 最短原子间距（MIC） | 11.20 Å³ | 1.53 Å |

下载力常数或应变计算参考结构坐标 (本地归档 `manual/_static/results/structures/toec_diamond_01.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/toec_diamond/run01/calculation/relaxed.vasp`)

表格为原始胞；结构图仅为显示重复 2×2×2，不代表新的位移超胞计算。

<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 常见问题与收敛检查

1. **三阶常数随 `strain_range` 剧烈跳动**
   - *原因*：窗太窄被数值力噪声主导；窗太宽混入四阶弹性项。
   - *改法*：在 `0.01`、`0.02`、`0.03` 三档下并列观察 6 个独立分量，寻找数值平台区，并确认 `tensor_dtype = "float64"`。
2. **报告中断在绘图阶段或超时未出全图**
   - *原因*：23 种模式逐一保存 PDF 耗时较长（本例在 900.00 s 时限前已写完报告和张量文件）。
   - *改法*：设置 `resume_calc = true` 或先关闭自动绘图完成张量求解，再用独立脚本按需绘图。
3. **与文献三阶弹性常数对不上号**
   - *原因*：不同文献可能使用 Eulerian 应变、Cauchy 应力或不同 Voigt 剪切因子定义。
   - *改法*：对照前先确认双方均采用 Green–Lagrange 应变 + PK2 应力定义与相同的 `relax_atoms` 设定。
4. **忽略参考态残余应力 $S^0$**
   - *原因*：未开启 `auto_relax` 导致线性项偏大，误差泄漏进二次/三次拟合。
   - *改法*：保持 `auto_relax = true` 与 `force_tol = 1.00e-4` eV/Å。

```{tabularcolumns} \X{18}{100}\X{32}{100}\X{50}{100}
```

| 检查维度 | 可执行的比较思路 | 重点观察量 |
| --- | --- | --- |
| 应变窗口 | `0.01` → `0.02` → `0.03` | 6 个立方独立常数、$dB/dP$ 与二次拟合残差 |
| 采样点数 | `7` → `9` → `11` | 高阶多项式系数是否稳定 |
| 求解路线 | `stress` vs `energy` | 同一 `force_tol` 下两种方法差异是否缩小 |

### 源码与回归案例

- [参数 schema](../../src/toec/schema.py)
- [计算 engine](../../src/toec/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/toec.py`)

<!-- tutorial-calls:start 0:examples/calculation_modes/toec_3d-stress/task.json -->

## 附例：FCC Ar 应力法三阶弹性（精简对照）

本附例用 LJ 势的 FCC Ar（`relax_atoms = false`、`auto_relax = false`、`strain_range = 0.008`）演示三阶应力的中心差分直觉。沿方向 $d$ 施加等幅正负应变，PK2 应力的二次差商直接收缩三阶张量：

$$
\frac{S_I(hd)+S_I(-hd)-2S_I(0)}{h^2}\simeq\sum_{JK}C_{IJK}d_Jd_K
$$ (eq-third-path)

注意分母是 $h^2$：当 $h = 0.008$ 时，$h^2 = 6.40\times 10^{-5}$，任何微小的应力噪声都会被放大上万倍。JSON/CLI/API 入口结构与第 3 节相同，自动化调用直接使用 [task.json](../../examples/calculation_modes/toec_3d-stress/task.json) 或 `canvas --template toec --format json --output task.json` 配合 `--validate-only`。进入目录保存以下 `tutorial.in` 后执行 `canvas --run tutorial.in --result-file receipt.json`：

```bash
cd examples/calculation_modes/toec_3d-stress
```

```ini
[SYSTEM]
task_type = 'toec'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false
output_prefix = 'result'

[POTENTIAL]
potential_type = 'lj'
lj_epsilon = 0.01032
lj_sigma = 3.405
lj_cutoff = 5.5

[TOEC]
lattice_dim = '3d'
toec_method = 'stress'
relax_atoms = false
auto_relax = false
num_points = 5
strain_range = 0.008
```

归档结果给出的体模量压力导数为 **6.34**（明显大于金刚石的 `2.88`），反映出 Lennard–Jones 弱键势比强共价金刚石拥有更陡的非对称排斥壁。由于本附例冻结了内部自由度，若切换至非中心或多元晶体须重新开启 `relax_atoms = true`。

<!-- tutorial-calls:end -->

## 7. 本章思考与上机练习题

1. **辨析 `C111` 负号与 $dB/dP$ 的物理意义**\
   打开 calculation_toec_report.txt (本地归档 `benchmark/tutorial_runs/toec_diamond/run01/calculation/calculation_toec_report.txt`)，核对 6 个独立立方分量与 Murnaghan 常数 $(l,m,n)$。解释为什么 `C111 = -5166.44 GPa` 为负值并不代表力学失稳，反而符合固体越压越硬的直觉。

   *验收思路*：在压缩（$\eta < 0$）时，负的 $C_{111}$ 与 $\eta^2 > 0$ 的乘积给出额外的正压抵抗（恢复力增强），并使体模量随压力增大（$dB/dP > 0$）。

2. **对照 `toec` 与 `eos` 的体模量压力导数**\
   将本章 `run01` 的 `dB/dP = 2.88` 与第 02 章金刚石 Vinet EOS 的 `B0' = 3.71` 并列比较，列出至少两个导致二者差异的原因（不局限于拟合公式）。

   *验收思路*：可指出应变窗口差异（`±0.02` vs `±0.10` 体积）、张量路径拟合 vs 纯静水拟合，以及 `toec` 仍需做应变幅度收敛。

3. **体会分母 $h^2$ 对数值噪声的放大效应**\
   在 FCC Ar 算例（`examples/calculation_modes/toec_3d-stress/`）的副本中，把 `strain_range` 分别改为 `0.002`、`0.008`、`0.020`，对比各模式拟合 `RMSE` 与 `dB/dP` 的变化。

   *验收思路*：观察 `0.002` 时 $h^2 = 4.00\times 10^{-6}$ 是否放大数值抖动，而 `0.020` 时是否开始偏离纯三阶行为。

4. **识别绘图超时后的产物复用策略**\
   检查 `toec_diamond/run01/` 目录中已有文件，说明在绘图阶段超时但 `calculation_toec_report.txt` 和 `calculation_toec_tensors.dat` 已生成的情况下，如何区分“数据已算完”与“整个任务完整结束”。

   *验收思路*：结合日志与超时 JSON 确认退出状态为超时，保留已有报告但标注为中间结果，不伪装成完整图集。

5. **PK2 应力 vs Cauchy 应力的约定陷阱**\
   说明为什么不能直接拿 `tensile` 输出的 Cauchy 应力对工程应变做二次拟合来替代本章 `toec` 的 `C111`。

   *验收思路*：明确指出式 {eq}`eq-strain`–{eq}`eq-pk2` 中的几何非线性因子（$J\mathbf F^{-1}\boldsymbol\sigma\mathbf F^{-T}$）本身会贡献与 $C_{IJ}$ 同量级的二阶项，必须先拉回到参考构型。

## 参考文献

1. K. Brugger, *Thermodynamic Definition of Higher Order Elastic Coefficients*, Phys. Rev. **133**, A1611–A1612 (1964).
2. J. Zhao, J. M. Winey, and Y. M. Gupta, *First-principles calculations of second- and third-order elastic constants for single crystals of arbitrary symmetry*, Phys. Rev. B **75**, 094105 (2007).
