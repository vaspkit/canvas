# 01 · β-Ga₂O₃ 原子与晶胞联合优化

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`relax` · 算例：`examples/relax_Ga2O3` · 编辑日期：2026-12-25**

几乎所有后续材料性质计算——状态方程、二阶/三阶弹性常数、声子色散、反应路径（NEB）以及分子动力学的平衡前准备——都建立在同一个前提之上：参考结构已经处在当前势能面的干净局部极小值里。如果在这一步放错了自由度，或者只看能量曲线变平就匆忙停机，残余内应力和未消除的原子力会悄无声息地污染后面每一步的频率、模量和势垒。本章以 20 原子单斜 β-Ga₂O₃ 的变胞联合优化为主干示范，同时附带一个可手算对照的 Ar 二聚体受约束优化算例，帮你把“选模式—设阈值—看日志—做体检”这套基本功一次练透。

## 1. 功能用途

刚接触结构优化时，最容易纠结的不是怎么敲命令，而是“什么时候只松原子位置，什么时候要连晶胞一起动，什么时候又该换别的任务？”直接按手头的研究场景对号入座，比盲目沿用默认值稳妥得多：

```{tabularcolumns} \X{24}{100}\X{38}{100}\X{38}{100}
```

| 研究体系与物理问题 | 推荐设置 | 用途与边界说明 |
| --- | --- | --- |
| 三维体相晶体求零应力参考晶格 | `pbc_dimension = 3`，`relax_mode = "both"`，`relax_axes = "xyz"`，`fix_volume = false` | 本章 β-Ga₂O₃ 算例路线，为 `phonon`、`soec` 等提供参考结构 |
| 固定实验/文献晶格，或缺陷/吸附超胞内部弛豫 | `relax_mode = "positions"` | 冻结晶胞基矢，只消除原子受力，防止人工改变晶格常数 |
| 二维薄膜、单层材料或表面板层 | `pbc_dimension = 2`，`relax_mode = "both"`，`relax_axes = "xy"`，可选 `in_plane_stress_tol` | 只放开面内周期方向，避免真空层被应力驱动塌缩 |
| 一维纳米线或纳米管 | `pbc_dimension = 1`，`relax_mode = "both"`，`relax_axes = "z"`，可选 `axial_force_tol` | 只沿轴向弛豫，保持径向真空间距 |
| 非立方晶体制备状态方程（EOS）体积采样点 | `relax_mode = "both"`，`fix_volume = true` | 锁住当前体积，仅优化晶胞形状与内坐标，避免所有点退化到同一体积 |
| 高压稳态或各向异性外载荷构型 | `relax_mode = "both"`，设 `target_pressure` 或 `external_stress` | 最小化广义焓，而非零压势能；`external_stress` 优先于 `target_pressure` |

必须明确 `relax` 的物理边界：它只会沿着梯度方向滑入**初始结构附近的局部极小值**。收敛本身既不能证明当前晶胞是全局最稳相（需要第 15 章 `crystor` 等结构搜索），也不能证明它没有动力学软模（需要第 08 章 `phonon` 检查虚频），更不能自动帮你确认物相归属（需另查空间群和配位环境）。如果要扫描宽体积范围的 $E(V)$ 曲线与体模量，应使用第 02 章 `eos`。

本章主干算例选用 20 原子单斜 β-Ga₂O₃ 晶胞（8 个 Ga 与 12 个 O，共 4 个化学式单元），初始晶格相对平衡态带有约 2.00% 的应变，在 `mace-mh-1`（`omat_pbe` head）势 [4] 下起始静水压达 43.69 GPa、最大原子力达 13.96 eV/Å，非常适合观察“高初始应力快速卸载 → 精细曲率收尾”的完整过程。

## 2. 算法原理

### 2.1 残余力、应力约定与联合收敛判据

在当前势能面 $E(\mathbf r_1,\dots,\mathbf r_N, H)$ 上，每个原子受到的力是能量对笛卡尔坐标的负梯度：

$$
\mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i}
$$ (eq-force)

优化器只统计允许自由移动的原子，用最大力向量模长衡量原子位置是否到位：

$$
F_{\max}=\max_i\|\mathbf F_i\|_2
$$ (eq-max-force)

如果同时放开了晶胞自由度，光看原子受力远远不够——晶体可以处在每个原子受力几乎为零、却仍承受数 GPa 压缩应力的“伪平衡”状态。因此变胞优化把最大力残差与应力残差合并为无量纲判据：

$$
R=\max\left(\frac{F_{\max}}{F_{\mathrm{tol}}},\frac{\Delta\sigma_{\max}}{\sigma_{\mathrm{tol}}}\right)
$$ (eq-residual)

只有当 $R \le 1$ 时，力和应力阈值才**同时**满足；能量曲线看起来“差不多平了”并不代表收敛。在应力符号与单位上，CANVAS 采用**张应力为正**的约定，静水外压 $p$ 对应目标应力 $\sigma_{\rm tar}=-pI$（因此静水压驱动项为 $\sigma+pI$）；两者写入同一能量密度单位后，按 $1\ \mathrm{eV/\text{Å}^3} = 160.22\ \mathrm{GPa}$ 与输入的 GPa 阈值换算。若显式设置了各向异性应力张量 `external_stress`（Voigt 六分量 `[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]` 或 $3\times 3$ 矩阵），它将覆盖标量 `target_pressure`。

### 2.2 两阶段 `fire_lbfgs` 策略：为什么不直接裸跑 L-BFGS

如果初始构型离平衡态很远（例如本章第 0 步 $F_{\max}=13.96\ \text{eV/Å}$、$P=43.69\ \text{GPa}$），局部 Hessian 矩阵往往高度病态甚至非正定。此时直接运行准牛顿法 L-BFGS [2]，容易在试探步里把晶胞或原子甩出合理范围，导致反复回溯甚至停滞。

`relax_method = "fire_lbfgs"` 把两种互补算法串联起来：先用阻尼动力学风格的 FIRE [1] 稳健泄放高初始力与高压力；一旦结构进入较平缓的势阱附近，再切换给带保护机制的 L-BFGS [2]，利用近期位移与梯度历史实现更快的局部收敛。在当前实现（`src/relax/optimizer.py`）中，默认的 `relax_restarts = 1` 会把总预算 `relax_steps` 均分为首次尝试与恢复尝试两份；对本章 `relax_steps = 200`、`fire_steps = 50` 而言，第 0 次尝试分得 100 步，初始 FIRE 预热上限再被限制为 `min(fire_steps, allocation // 5) = 20` 步（若提前同时满足 `Fmax <= fire_fmax` 和应力残差 `<= 10 * stress_tol` 则更早交接），其余约 80% 预算留给 L-BFGS。每一步尝试更新前，程序还会用 `min_distance`（默认 0.50 Å）拦截过近原子碰撞并自动回溯，避免神经网络势在非物理近距区外推发散。此外，对于键长刚度差异很大的体系，还可在单阶段模式下配合 `precon_type = "exp"` 启用指数图拉普拉斯预处理 [3]。

### 2.3 变胞参数化：Fréchet 对数应变与定体积回缩

若直接拿晶格矩阵 $H$（各行为晶格基矢）的 9 个分量当优化变量（`cell_filter = "direct"`），其中混入了 3 个不改变能量的刚体旋转自由度，既多余又恶化准牛顿法的曲率条件。默认的 `cell_filter = "frechet"` 改用无旋转的对称对数应变张量 $\epsilon$（无量纲）来参数化相对于参考晶格 $H_0$ 的形变：

$$
H=H_0\exp\epsilon
$$ (eq-relax-cell-exp)

这给出未约束的指数映射。若通过 `relax_axes` 启用了晶格掩码，程序会在映射后恢复固定分量；若开启了 `fix_volume = true`，则再按式 {eq}`eq-relax-volume-retract` 将体积回缩到 $V_0$。为了把 $3\times 3$ 对称应变张量压成与原子坐标同尺度的六维向量，剪切分量乘以 $\sqrt{2}$ 构成 Mandel 向量，保持张量内积等于向量内积；代码内部再乘 $V_0^{1/3}$，使晶格优化坐标与原子坐标共享 Å 量纲：

$$
\operatorname{M}(\epsilon)=(\epsilon_{xx},\epsilon_{yy},\epsilon_{zz},
\sqrt{2}\epsilon_{yz},\sqrt{2}\epsilon_{xz},\sqrt{2}\epsilon_{xy})
$$ (eq-relax-mandel)

以 eV/Å³ 表示应力 $\sigma$ 时，直接晶格梯度 $G_H$（单位 eV/Å）为：

$$
G_H=V H^{-\mathsf T}(\sigma-\sigma_{\rm tar})
$$ (eq-relax-cell-grad)

施加掩码后只保留活动晶格梯度。沿有效 Mandel 应变基方向 $E_a$ 取矩阵指数的 Fréchet 导数 $L_{\exp}$，即可把晶格梯度映射到无量纲应变坐标（单位 eV；对乘过 $V_0^{1/3}$ 的内部优化坐标求导时再除以 $V_0^{1/3}$）：

$$
g_a=G_H:\bigl[H_0L_{\exp}(\epsilon,E_a)\bigr]
$$ (eq-relax-frechet)

当需要**定体积**改变晶胞形状（如为非立方晶体的 EOS 准备采样点）时，先构造受掩码约束但尚未回缩的行晶格 $\widetilde H$，设活动晶格行数为 $d_a>0$，$S$ 为在活动行位置取 1 的对角投影矩阵，用缩放因子 $f$ 将体积精确拉回 $V_0$：

$$
f=(V_0/|\det\widetilde H|)^{1/d_a},
\qquad H=[I+(f-1)S]\widetilde H .
$$ (eq-relax-volume-retract)

为了使优化器拿到的梯度与这一约束映射严格一致，需要对原始活动切向 $\delta\widetilde H$ 求整条复合映射的导数。记 $C=I+(f-1)S$：

$$
\delta H=C\,\delta\widetilde H-
\frac{f}{d_a}\operatorname{tr}(\widetilde H^{-1}\delta\widetilde H)
\,S\widetilde H .
$$ (eq-relax-volume-tangent)

把该回缩切向与 $V_0 H^{-\mathsf T}\sigma$ 收缩，即得定体积路径上的精确能量导数。对于一维或二维体系，收敛残差只统计活动周期方向，并按晶胞截面面积或长度折算。

## 3. 操作步骤

### 3.1 输入文件与关键参数速查

从仓库根目录进入算例目录。该目录已备齐[同例 JSON](../../examples/relax_Ga2O3/manual/task.json)、[同例 INI](../../examples/relax_Ga2O3/manual/task.in)和[初始结构](../../examples/relax_Ga2O3/manual/initial.POSCAR)。要做参数扫描时，建议在 `examples/relax_Ga2O3/` 下复制工作目录并改写 `output_prefix`，这样相对路径依然有效且不会覆盖基准结果。

```bash
cd examples/relax_Ga2O3/manual
canvas task.in --validate-only
```

先跑 `--validate-only` 做预检，可在不加载重型势模型前快速排查字段拼写、路径或冲突约束。本例使用项目归档的 `mace-mh-1.model` 快照，务必在输入中固定 `dataset_type = 'omat_pbe'`（对应模型 head）与 `tensor_dtype = 'float64'`。

常用控制参数与 `src/relax/schema.py` 中的真实默认值对照如下：

```{tabularcolumns} \X{23}{100}\X{12}{100}\X{27}{100}\X{38}{100}
```

| 参数 | 本例取值 | schema 默认值 / 可选值 | 含义与常见误区 |
| --- | --- | --- | --- |
| `relax_mode` | `"both"` | `"both"`（`both` / `positions` / `cell` / `lattice`） | 联合优化选 `both`；固定晶胞只动原子选 `positions` |
| `relax_axes` | `"xyz"` | `"xyz"`（`xyz` / `xy` / `z` / `x` / `y`） | 允许形变的晶格方向；低维体系切勿照搬 `xyz` |
| `relax_method` | `"fire_lbfgs"` | `"single"`（`single` / `fire_lbfgs`） | 分阶段策略开关；**不要**把 `fire_lbfgs` 写进 `optimizer_type` |
| `optimizer_type` | 默认 | `"lbfgs"`（`lbfgs` / `cg` / `sd` / `fire` / `quickmin` / `precon_fire`） | 仅在 `relax_method = "single"` 时选择单阶段优化器 |
| `cell_filter` | 默认 | `"frechet"`（`frechet` / `direct`） | `frechet` 去除刚体旋转，变胞推荐保持默认 |
| `force_tol` | `0.001` | `1e-4` eV/Å | 原子最大残余力收敛阈值；做声子前建议再收紧 |
| `stress_tol` | `0.01` | `0.01` GPa | 应力张量分量相对目标应力的最大残差阈值 |
| `relax_steps` | `200` | `200` | 总迭代步预算；撞到上限不等于收敛 |
| `fire_steps` | 默认 | `50` | FIRE 预热/恢复步上限（首段还受 `allocation // 5` 限制） |
| `fire_fmax` | 默认 | `0.5` eV/Å | 提前退出 FIRE 预热的力阈值 |
| `fix_volume` | 默认 | `false` | `true` 时锁定体积只弛豫形状和坐标 |
| `preserve_symmetry` | 默认 | `false` | `true` 时将力与应力投影回初始空间群，可能改变可达极小值 |
| `target_pressure` | 默认 | `0.0` GPa | 各向同性静水外压；若设 `external_stress` 则被覆盖 |
| `min_distance` | 默认 | `0.5` Å | 最小原子间距安全保护，越界试探步自动回溯 |

下面四节完整展示一级主干任务的四种等价入口（INI、直接命令行、JSON、Python API）。生成一份空白标准模板也可运行 `canvas --template relax --format json --output template.json`。

<!-- primary-four:start -->

### 3.2 INI 调用

将以下输入保存为 `task.in`，或使用算例目录中的同名文件。

```ini
[SYSTEM]
task_type = 'relax'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false

[POTENTIAL]
potential_type = 'mace'
potential_file = '../../../models/mace-mh-1.model'
compute_device = 'cpu'
tensor_dtype = 'float64'
dataset_type = 'omat_pbe'

[RELAX]
relax_mode = 'both'
relax_axes = 'xyz'
force_tol = 0.001
stress_tol = 0.01
relax_steps = 200
relax_method = 'fire_lbfgs'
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

canvas --task relax \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=3 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--potential.dataset-type="omat_pbe"' \
  '--relax.relax-mode="both"' \
  '--relax.relax-axes="xyz"' \
  --relax.force-tol=0.001 \
  --relax.stress-tol=0.01 \
  --relax.relax-steps=200 \
  '--relax.relax-method="fire_lbfgs"' \
  '--relax.output-prefix="calculation"' \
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
    "task_type": "relax",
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
  "relax": {
    "relax_mode": "both",
    "relax_axes": "xyz",
    "force_tol": 0.001,
    "stress_tol": 0.01,
    "relax_steps": 200,
    "relax_method": "fire_lbfgs",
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
    'relax',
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
    relax={'relax_mode': 'both',
     'relax_axes': 'xyz',
     'force_tol': 0.001,
     'stress_tol': 0.01,
     'relax_steps': 200,
     'relax_method': 'fire_lbfgs',
     'output_prefix': 'calculation'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
```

<!-- primary-four:end -->

## 4. 输出文件

运行完成后，先打开摘要报告确认终止状态，再检查逐步曲线与最终结构文件。下表对应 `output_prefix = 'calculation'` 时的典型输出（保存在 `calculation/` 目录内）：

```{tabularcolumns} \X{34}{100}\X{46}{100}\X{20}{100}
```

| 文件名 | 内容与关键字段 | 核查顺序 |
| --- | --- | --- |
| `calculation_relax_report.txt` | 收敛状态、终止原因、分阶段步数/调用次数、最终能量/焓、`Fmax`、应力残差、静水压、晶格前后对比 | 第 1 个打开 |
| `calculation_relax_convergence.dat` | 6 列逐步迭代历史：`Step`、`Enthalpy(eV)`、`Energy(eV)`、`Fmax(eV/A)`、`Pressure(GPa)`、`Volume(A3)` | 排查震荡或停滞 |
| `relaxed.vasp` | 优化后的最终结构（路径由 `output_structure` 控制） | 传入下游 `phonon`/`soec`/`eos` |
| `trajectory.extxyz` | 多帧优化轨迹（由 `output_trajectory` 与 `traj_interval` 控制） | 可视化检查剪切与配位变化 |
| `calculation_relax_*.pdf` | 能量、力、压力演化曲线及结构示意（含 `energy`、`force`、`pressure`、`structure` 四份；启用绘图时生成） | 直观诊断曲线走势 |
| `receipt.json` | 机器可读回执（传入 `--result-file` 时生成），含 `status` 与 `data.tasks` | 批处理/自动化串联 |

以下摘录归档 `run02` 的 `calculation_relax_convergence.dat` 关键行（保留文件原始精度），用来直观感受两阶段交接与末期收敛行为：

```text
# # Step   Enthalpy(eV)       Energy(eV)         Fmax(eV/A)       Pressure(GPa)    Volume(A3)
       0       -80.01208848       -80.01208848     1.396120e+01          43.6923         222.3276
       1       -83.40867529       -83.40867529     1.228554e+01          39.2523         223.0975
       2       -86.46324178       -86.46324178     1.083069e+01          35.4364         223.8726
     ...
      20      -108.93826631      -108.93826631     9.282680e-01           5.7997         242.5040
      21      -109.94600844      -109.94600844     1.182950e+00          -0.2731         256.9818
     ...
      79      -119.24107231      -119.24107231     4.172871e-03          -0.0001         237.6399
      80      -119.24107347      -119.24107347     1.177459e-03           0.0000         237.6401
      81      -119.24107399      -119.24107399     9.508680e-04           0.0002         237.6402
```

读这几行就能看出三个关键节点：
1. **第 0–20 步（FIRE 预热）**：静水压从 43.69 GPa 迅速降到 5.80 GPa，最大力从 13.96 eV/Å 降到 0.93 eV/Å，稳健耗散了初始大应变。
2. **第 20 → 21 步（切换 L-BFGS）**：因为达到了 20 步预热上限，第 21 步起由 L-BFGS 接手；体积先短暂过冲至 256.98 Å³（压力变负），再快速回调至 237.64 Å³ 附近，属于二阶曲率探索的正常现象。
3. **第 79–81 步（末期收尾）**：第 79 步最大力短暂反弹到 4.17e-3 eV/Å，但焓仍严格单调下降（`-119.24107231 → -119.24107399 eV`），随后两步内顺利落入阈值。

## 5. 结果分析

拿到报告后，建议按下面四步做一次快速人工体检，而不是只瞄一眼 `CONVERGED`：

1. **能量归一化与降温幅度**：最终能量 `-119.24 eV` 对应 20 原子晶胞，折算后为 **-5.96 eV/原子**（**-29.81 eV/化学式单元**），相比畸变初态（`-80.01 eV`）降低了 **39.23 eV**（**1.96 eV/原子**）。因为本例 `target_pressure = 0.00 GPa`，每一行的 `Enthalpy(eV)` 与 `Energy(eV)` 完全相等；做高压优化时两者才会差出 $pV$ 项。跨不同晶胞尺寸比较能量时，必须先除以原子数或化学式单元数。
2. **代入式 {eq}`eq-residual` 核算联合残差**：把报告里的终态值代回判据公式：

   $$
   R=\max\!\left(\frac{9.51\times 10^{-4}}{1.00\times 10^{-3}},\ \frac{3.71\times 10^{-3}}{1.00\times 10^{-2}}\right)=\max(0.95,\ 0.37)=0.95\le 1
   $$

   可以看到，收尾阶段的瓶颈是**原子力**（占比 0.95），应力分量其实已经留有超过 60% 的裕量。
3. **切勿把“静水压近零”当成“应力收敛”**：报告里的最终静水压只有 `2.00e-4 GPa`，但 `Stress Residual` 却是 `3.71e-3 GPa`，两者相差一个量级以上。原因是静水压只是应力张量的迹均值 $-\frac{1}{3}\operatorname{tr}(\sigma)$，正负轴向或剪切分量完全可以在求迹时彼此抵消。判读变胞优化时一定要以 `*_relax_report.txt` 中的 `Stress Residual` 为准。
4. **正视较大的晶格形变**：晶胞体积从 **222.33 Å³** 膨胀到 **237.64 Å³**（**+6.89%**），同时 $c$ 轴从 5.92 Å 拉长到 7.56 Å、单斜角 $\beta$ 从 103.70° 变到 123.45°。遇到这种幅度的形变，老手一定会多问一句：因为本例默认 `preserve_symmetry = false` 且输出晶胞未做标准化约化，它可能是等效单斜基矢发生了剪切重选，也可能滑向了另一局部极小值。在送进第 08 章 `phonon` 之前，务必额外检查空间群（目标 β 相为 $C2/m$）及 Ga–O 配位（理想 β-Ga₂O₃ 中四面体 $\mathrm{GaO_4}$ 与八面体 $\mathrm{GaO_6}$ 各占一半）。

本例的检查建议保存在 [reference.json](../../examples/relax_Ga2O3/reference.json)；该文件不包含外部实验晶格常数，若需与文献对比，请先统一温压条件、势函数基准以及标准胞表示。

<!-- tutorial-results:start -->
### 归档结果（run02）

归档 run02 使用手册请求所指向的 MACE-MH-1 权重及 `omat_pbe` head，总耗时 199.97 s（85 次势函数调用，81 个接受步）。完成后程序报告收敛，最终最大力和应力残差同时低于输入阈值。

| 指标 | 本次结果 | 判断依据 |
| --- | ---: | --- |
| 接受步数 | 81 | 优化报告中的累计步数（FIRE 0–20，L-BFGS 20–81） |
| 最终能量 | -119.24 eV/晶胞 | 20 原子输入晶胞（折合 -5.96 eV/原子） |
| 最大力 | 9.51e-4 eV/Å | 阈值 1.00e-3 eV/Å（残差比 0.95） |
| 应力残差 | 3.71e-3 GPa | 阈值 0.01 GPa（残差比 0.37） |
| 静水压力 | 2.00e-4 GPa | 应力张量迹均值，不替代应力残差 |
| 体积变化 | 222.33 → 237.64 Å³ | 膨胀 6.89% |

优化得到的是所用势能面附近的局部极小值。由于晶胞变化较大，
应进一步核对晶体对称性和配位，才能确认它是否仍是目标 β 相。

优化报告 (本地归档 `benchmark/tutorial_runs/relax_Ga2O3/run02/calculation/calculation_relax_report.txt`) ·
逐步数据 (本地归档 `benchmark/tutorial_runs/relax_Ga2O3/run02/calculation/calculation_relax_convergence.dat`) ·
最终结构 (本地归档 `benchmark/tutorial_runs/relax_Ga2O3/run02/calculation/relaxed.vasp`) ·
完整日志 (本地归档 `benchmark/tutorial_runs/logs/relax_Ga2O3_run02.log`) ·
运行记录与哈希 (本地归档 `manual/_static/results/relax_Ga2O3_run02/provenance.json`)
<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/relax_Ga2O3/task.json`) · [绘图设置](../../examples/relax_Ga2O3/manual/plot.in)。

<!-- structure-results:start -->
### 如何比较初始和优化后结构

下表直接读取本次输入及 `run02` 的最终结构。晶格参数沿用各文件中的基矢，
没有转为标准胞；比较不同文献或其他软件的晶格参数时，应先统一晶胞表示。

| 结构 | a, b, c（Å） | α, β, γ（度） | 体积（Å³） |
| --- | --- | --- | ---: |
| 初始 | 12.47, 3.10, 5.92 | 90.00, 103.70, 90.00 | 222.33 |
| 优化后 | 11.65, 3.23, 7.56 | 90.00, 123.45, 90.00 | 237.64 |

本章的两张结构图分别显示原始晶胞和优化后的晶胞。边界镜像沿实际周期方向
绘制，只显示球心落在晶胞面、棱或顶点上的镜像，与对应原子同色。连接线按
距离阈值生成，用于观察几何关系。确定配位数
或物相时应进一步分析结构数据。

[初始 POSCAR](../../examples/relax_Ga2O3/initial.POSCAR) ·
优化后 POSCAR (本地归档 `benchmark/tutorial_runs/relax_Ga2O3/run02/calculation/relaxed.vasp`)
<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 常见问题与收敛检查

### 6.1 典型报错与异常排查

1. **能量曲线已基本变平，但撞到 `relax_steps` 上限仍未收敛**
   - *原因*：势能面非常平缓、L-BFGS 曲率历史退化，或机器学习势误用了 `tensor_dtype = 'float32'` 导致力噪声高于 `force_tol`。
   - *改法*：先确认 ML 势使用 `tensor_dtype = 'float64'`；切换或保持 `relax_method = 'fire_lbfgs'` 并酌情增大 `relax_steps` 或 `relax_restarts`；若在极小值附近来回震荡，将 `max_step` 从 `0.20` 调小到 `0.05`–`0.10` Å。
2. **迭代途中 `Fmax` 突然反弹，误以为优化发散**
   - *原因*：各向异性晶胞在 L-BFGS 试探步中可能短暂抬高最大力（本例第 75 步与第 79 步均出现了这种尖峰）。
   - *改法*：对照 `calculation_relax_convergence.dat` 的 `Enthalpy(eV)` 列；只要广义焓仍稳步下降且未触发回溯失败，就属于正常搜索，最终以报告里的 `Optimization Status` 为准。
3. **压力曲线贴近 0.00 GPa，但程序仍在不停迭代**
   - *原因*：`Pressure(GPa)` 是应力张量迹的平均值，正负剪切或轴向分量抵消后，`Stress Residual` 仍可能大于 `stress_tol`。
   - *改法*：打开 `*_relax_report.txt` 查看 `Stress Residual`，必要时查看 `trajectory.extxyz` 中的晶格角变化。
4. **二维板层或孤立分子开启 `relax_mode = 'both'` 后真空层塌缩**
   - *原因*：非周期真空方向没有被冻结，数值微应力不断压缩真空厚度。
   - *改法*：二维体系设 `pbc_dimension = 2`、`relax_axes = 'xy'`（可辅以 `in_plane_stress_tol`）；分子或团簇设 `pbc_dimension = 0`、`relax_mode = 'positions'`。
5. **设置 `optimizer_type = 'fire_lbfgs'` 报参数错误，或变胞后空间群丢失**
   - *原因*：`fire_lbfgs` 属于分阶段开关 `relax_method`，不是单阶段优化器名；另外默认 `preserve_symmetry = false` 允许任意剪切破缺对称性。
   - *改法*：改写为 `relax_method = 'fire_lbfgs'`；若研究需要保持初始晶体对称性，显式开启 `preserve_symmetry = true`（注意这会约束弛豫终点）。

### 6.2 收敛性与稳定性检查表

```{tabularcolumns} \X{18}{100}\X{36}{100}\X{46}{100}
```

| 检查维度 | 可执行的比较思路 | 重点观察量 |
| --- | --- | --- |
| 原子力阈值 | `1.00e-3 → 3.00e-4 → 1.00e-4` eV/Å | 最终晶格、能量/原子、最大力；准备算声子时宜收紧至 `1.00e-4` |
| 应力阈值 | `0.01 → 3.00e-3` GPa | 晶格长度与单斜角 $\beta$，不能只盯体积 |
| 局部极小值依赖 | 对初态施加多组小随机扰动，保持预算不变 | 是否收敛到同一能量/原子与配位环境 |
| 对称性约束 | 对比 `preserve_symmetry = false` 与 `true` | 标准化后的空间群、晶格角及能量差 |

### 源码与回归案例

- [参数 schema](../../src/relax/schema.py)
- [计算 engine](../../src/relax/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/relax.py`)

<!-- tutorial-calls:start 0:examples/mode_validation/relax_Ar/fire.json -->

## 附例：Ar 二聚体的受约束 FIRE（解析对照）

在进入复杂晶体前，用一个两原子 Lennard–Jones（LJ）Ar 二聚体可以把“非周期边界、选择性动力学约束（Selective dynamics）以及单个 FIRE 优化器的行为”剥离出来做精确手算核对。该算例位于 `examples/mode_validation/relax_Ar/`，1 号 Ar 原子在 `POSCAR` 中设为 `F F F` 固定在 `(7.0, 10.0, 10.0)` Å，2 号原子设为 `T F F` 只允许沿 $x$ 轴从 `11.1` Å 移动（初始键长 4.10 Å），势参数为 $\varepsilon = 0.01032$ eV、$\sigma = 3.405$ Å、截断平移半径 $r_c = 5.5$ Å。

### 核心算法：FIRE 的速度—力功率判断

FIRE [1] 在每一步计算活动自由度上的瞬时功率 $P$，用它的正负决定加速还是刹车：

$$
P=\mathbf v\cdot\mathbf F
$$ (eq-power)

当 $P>0$（速度与受力同向）时，把一部分速度方向温和地混向当前受力方向，并逐步放大步长；当 $P\le 0$（已经冲过势阱底部）时，立即清零速度惯性并折半步长：

$$
\mathbf v\leftarrow(1-\alpha)\mathbf v+\alpha\frac{\|\mathbf v\|}{\|\mathbf F\|}\mathbf F
$$ (eq-fire)

这里的向量仅包含未冻结的活动自由度，混合式只在受力非零时执行，最终仍由 `force_tol` 判定是否到达驻点。

### 精简操作步骤

本附例演示的是单阶段受约束 `positions` 路线；JSON、命令行及 Python API 模板与本章第 3 节结构一致，需要自动化调用时直接读取同目录的 [fire.json](../../examples/mode_validation/relax_Ar/fire.json)，或运行 `canvas --template relax --format json --output task.json` 生成模板并用 `--validate-only` 预检。进入算例目录并保存以下 `tutorial.in` 后执行 `canvas --run tutorial.in --result-file receipt.json`：

```bash
cd examples/mode_validation/relax_Ar
```

```ini
[SYSTEM]
task_type = 'relax'
input_structure = 'POSCAR'
pbc_dimension = 0
output_prefix = 'fire'

[POTENTIAL]
potential_type = 'lj'
lj_epsilon = 0.01032
lj_sigma = 3.405
lj_cutoff = 5.5

[PLOT]
auto_plot = false

[RELAX]
relax_mode = 'positions'
optimizer_type = 'fire'
relax_method = 'single'
relax_steps = 1500
force_tol = 1e-06
print_interval = 1000
fire_fmax = 0.001
```

### 解析手算核验

截断平移不改变力为零的位置，因此 LJ 势的解析平衡键长满足：

$$
r_* = 2^{1/6}\sigma
$$ (eq-lj-min)

代入 $\sigma = 3.405$ Å 手算得 $r_* \approx 3.82$ Å，归档 FIRE 终点键长同样为 **3.82 Å**，平移后势能为 **-8.13e-3 eV**。同一算例目录还备齐了 `lbfgs.json`、`cg.json`、`sd.json`、`quickmin.json`、`precon_fire.json` 与 `fire_lbfgs.json` 共七套输入配置：它们都能抵达同一驻点，但最速下降（`sd`）在初设步数下未达 `force_tol = 1e-06`，延长步数后才收敛——同一个能量极小点，不同优化器的迭代成本可能相差数倍。

<!-- tutorial-calls:end -->

## 7. 本章思考与上机练习题

第 1、2 题可直接利用仓库现有数据或配置完成，其余各题可结合复制后的算例目录或自己的材料体系练习。

1. **残差与静水压的手算辨析**\
   打开 calculation_relax_report.txt (本地归档 `benchmark/tutorial_runs/relax_Ga2O3/run02/calculation/calculation_relax_report.txt`) 与 calculation_relax_convergence.dat (本地归档 `benchmark/tutorial_runs/relax_Ga2O3/run02/calculation/calculation_relax_convergence.dat`)，分别计算终态每原子能量、相对初态的降温幅度以及联合残差 $R$；再对比第 74–81 步的 `Enthalpy(eV)` 与 `Fmax(eV/A)`，解释为什么第 79 步力值尖峰并不意味着优化发散。

   *验收思路*：终态应为 -5.96 eV/原子、降温 39.23 eV、$R \approx 0.95 \le 1$；同时指出第 79 步焓仍较第 78 步下降，且应力残差（3.71e-3 GPa）显著大于平均静水压（2.00e-4 GPa）。

2. **七种优化器的收敛效率擂台**\
   进入 `examples/mode_validation/relax_Ar/`，把其中 7 份 JSON（`fire`、`lbfgs`、`cg`、`sd`、`quickmin`、`precon_fire`、`fire_lbfgs`）分别复制到临时工作目录并执行 `canvas --run <name>.json --result-file <name>.receipt.json`。统计各自的步数、最终键长与残余力，找出收敛最快和最慢的算法。

   *验收思路*：所有收敛配置的键长均应紧贴 $2^{1/6}\sigma \approx 3.82$ Å、势能约 -8.13e-3 eV；`sd` 步数显著最多，或需延长 `relax_steps` 才能压过 `1e-06` eV/Å 阈值。

3. **开启 `preserve_symmetry = true` 对单斜晶胞的影响**\
   把 `examples/relax_Ga2O3/manual/` 复制为 `examples/relax_Ga2O3/sym_test/`，在 `task.in` 中增加 `preserve_symmetry = true` 并修改 `output_prefix = 'sym'`，先跑 `--validate-only` 再运行。比较它与 `run02` 的晶格角 $\beta$、体积、能量/原子及收敛步数。

   *验收思路*：重点观察强制保持初始空间群是否抑制了晶格剪切并改变终态单斜角 $\beta$；若能量略高于 `run02`，能用“可行域变小导致可达局部极小值受限”做出物理解释。

4. **二维材料防真空层塌缩预检**\
   假设你要弛豫一个 $z$ 方向带 15.00 Å 真空层的单层 MoS₂ 晶胞。写出 `[SYSTEM]` 与 `[RELAX]` 段中 `pbc_dimension`、`relax_mode`、`relax_axes`、`in_plane_stress_tol` 的合理组合，并用 `canvas task.in --validate-only` 验证是否合法；说明为什么不能直接套用本章 `relax_axes = 'xyz'`。

   *验收思路*：正确给出 `pbc_dimension = 2`、`relax_mode = 'both'`、`relax_axes = 'xy'`（且不可同时开启 `fix_volume = true` 或非零 `target_pressure`），能指出放开 $z$ 方向会导致真空层在应力驱动下塌缩。

5. **从 `relax` 到 `eos`：为何非立方体系不能只用 `positions` 或自由 `both`？**\
   若要为单斜 β-Ga₂O₃ 拟合零温状态方程 $E(V)$，需要构造 7–9 个不同体积的采样点。分别说明对每个采样点采用 `relax_mode = 'both'`（`fix_volume = false`）、`relax_mode = 'positions'` 以及 `relax_mode = 'both'`（`fix_volume = true`）各自会发生什么。

   *验收思路*：明确指出自由 `both` 会把所有体积点重新拉回同一平衡体积；`positions` 锁死轴比，无法弛豫不同压力下的各向异性晶胞形状；唯有 `fix_volume = true` 能在固定体积约束下给出正确的弛豫能量。

6. **把关下游 `phonon` 前的三项体检清单**\
   本章 `run02` 虽然满足了 `force_tol = 1.00e-3` eV/Å 与 `stress_tol = 0.01` GPa，但晶胞体积变化了 6.89%。在将 `relaxed.vasp` 送入第 08 章声子计算之前，你会依次执行哪三项检查来降低出现虚假软模或错误物相的风险？

   *验收思路*：至少涵盖（1）空间群与 Ga–O 配位核验（确认仍为目标 β 相）、（2）将力阈值收紧至 `1.00e-4` eV/Å 做二次弛豫、（3）检查声子谱 Γ 点声学支是否贴近零频且全布里渊区无显著虚频。

## 参考文献

1. E. Bitzek, P. Koskinen, F. Gähler, M. Moseler, and P. Gumbsch, *Structural Relaxation Made Simple*, Phys. Rev. Lett. **97**, 170201 (2006).
2. D. C. Liu and J. Nocedal, *On the limited memory BFGS method for large scale optimization*, Math. Program. **45**, 503–528 (1989).
3. D. Packwood, J. Kermode, L. Mones, N. Bernstein, J. Woolley, N. Gould, C. Ortner, and G. Csányi, *A universal preconditioner for simulating condensed phase materials*, J. Chem. Phys. **144**, 164109 (2016).
4. I. Batatia, D. P. Kovacs, G. N. C. Simm, C. Ortner, and G. Csányi, *MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields*, Adv. Neural Inf. Process. Syst. **35**, 11423–11436 (2022).
