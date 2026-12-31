# 15 · Si 对称性约束随机结构搜索

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`crystor` · 等级：Tier 1 核心主干 · 算例：`examples/crystor_Si`**

## 1. 功能用途与搜索选型

已知材料结构时，直接做弛豫与性质计算即可；真正的挑战往往出现在“给定化学式与外压，但不知基态晶型是什么”的阶段。晶体结构预测（CSP）把这个问题拆成两步：先在约束域内撒出几何合理的初始候选（随机、遗传或粒子群生成），再把每个候选局部淬火到最近的势能面极小点，最后按相同热力学条件排序并去重。

本例以单质 Si（`target_formula = "Si"`，`formula_units = "8"`，`symmetry_groups = "227"`）演示 `crystor` 的 **AIRSS 对称性约束随机结构搜索** 主线。在动手跑大预算搜索前，先对照下表选择与研究目标匹配的策略和维数：

```{tabularcolumns} \X{22}{100}\X{28}{100}\X{24}{100}\X{26}{100}
```

| 你想解决的问题 | 推荐 `search_strategy` | `lattice_dim` 与对称群范围 | 关键控制参数 |
| --- | --- | --- | --- |
| 在已知或受限群族里快速探路 | `airss`（默认） | `3D`：`1-230`；`2D`：`1-80`；`1D`：`1-75`；`0D`：`1-56` | `symmetry_groups`、`formula_units`、`max_trials` |
| 先随机撒点，再围绕低能盆地做局域微扰跳跃 | `airss_basin_hopping` / `airss_staged_basin_hopping` | 与体系周期维数一致 | `basin_hopping_fraction`、`basin_hopping_step`、`basin_hopping_temperature` |
| 在较大构型空间里利用已有低能父代交叉/演化 | `airss_genetic` | 多 Z 或多群并行探索 | `stop_on_target_phases = false`、`max_trials` |
| 团簇或固定化学式倍数下的连续位移引导 | `airss_pso`（见章末附例） | `0D`–`3D` 均可 | `force_tol`、同 Z 历史/群体最优粒子 |

::: {note}
`crystor` 的搜索结论永远受限于你划定的**允许空间群、化学式倍数 $Z$ 与尝试预算**。本例把搜索限制在空间群 `227` 与 $Z=8$，已经预先偏向金刚石型 Si 相关的对称族；若要声明“发现了全球最低能新相”，必须放开群范围、扩展 $Z$ 池，并结合多随机种子与声子/热力学稳定性检验。
:::

## 2. 算法原理与判重约定

### 2.1 能量/焓排序

AIRSS 路径从给定组成、晶胞体积范围和对称性轨道生成随机候选，利用共价半径硬球排斥剔除原子过近的废构型，再逐个调用局部弛豫。只有满足收敛条件的构型才进入可比候选集。在零压下，按每原子能量相对当前最低能候选的差值排序：

$$
\Delta e_i=\frac{E_i}{N_i}-\min_j\frac{E_j}{N_j}
$$ (eq-ranking)

若施加非零外压 `target_pressure`（单位 GPa，仅适用于 `3D` 周期体相；低维真空体系会在 schema 层拒绝非零静水压），排序量自动切换为每原子焓：

$$
h_i=\frac{E_i+PV_i}{N_i}
$$ (eq-rank-h)

比较不同候选的 $e_i$ 或 $h_i$ 时，必须保证化学组成、所用势函数（含多头模型 head 与浮点精度）以及外压完全一致。

### 2.2 几何去重与 RDF 指纹优先级

很多新用户误以为“两张径向分布函数（RDF）长得像，就一定是同一个晶体”。程序把**指纹相似**和**严格周期等价判定**拆成两层：

1. **整数扩胞与均匀应变对齐**：对相容的周期基底，先枚举整数晶胞映射 $L$（$|\det L|$ 给出周期子空间的扩胞倍数），再通过正旋转 $R$ 和受限仿射变换 $F$ 将扩胞后的源基底对齐到目标基底：

   $$
   H_{\rm target}^{\parallel}=(LH_{\rm source}^{\parallel})RF
   $$ (eq-crystor-lattice-match)

   低维体系只比较周期子空间基底，真空层厚度不进入 $|\det L|$。仿射形变的均匀性用 $F$ 的奇异值 $s_a$ 检查（代码中另加 $10^{-8}$ 的数值裕量）：

   $$
   \det F>0,\qquad\max_a|\ln s_a(F)|\le\epsilon_{\rm cell}
   $$ (eq-crystor-strain-match)

   这里容差作用在无量纲的对数主伸长上，与界面匹配 {eq}`eq-interface-misfit` 使用的工程应变口径不同。

2. **元素保持一一原子匹配**：接着搜索公共平移 $\mathbf t$ 与同元素双射 $\pi$（不允许多个目标原子同时映射到同一个最近源原子），要求最小镜像距离全部落在位置容差 $\epsilon_{\rm pos}$（Å）以内：

   $$
   \max_i d_{\rm MIC}\big(\mathbf x_i,\mathbf y_{\pi(i)}RF+\mathbf t\big)
   \le\epsilon_{\rm pos}
   $$ (eq-crystor-position-match)

   式中 $\mathbf y$ 是扩胞后的坐标。

3. **RDF 指纹平滑与余弦排序**：在进入耗时的晶格映射之前，程序先按无序元素对统计邻居距离直方图。去重排序用的 RDF 指纹将各通道计数相加，再用归一化离散高斯核平滑（$n_j$ 为合并后的第 $j$ 箱计数，$\Delta r$ 为箱宽，$\sigma_b=\sigma_r/\Delta r$）：

   $$
   h_j=\sum_{m=-R}^{R}
   \frac{\exp[-m^2/(2\sigma_b^2)]}
   {\sum_{l=-R}^{R}\exp[-l^2/(2\sigma_b^2)]}\ n_{j-m}
   $$ (eq-crystor-rdf-smoothing)

   区间外计数按零处理；缺省径向范围为 8.00 Å、80 个箱、高斯宽度 $\sigma_r = 0.10$ Å、核半径 $R = 5$。另一套独立的化学指纹则对各元素对通道分别做一箱宽平滑后拼接。两类指纹都对非零向量做欧氏归一化：

   $$
   f=\frac{h}{\|h\|_2}\qquad(\|h\|_2>0)
   $$ (eq-crystor-fingerprint-normalized)

   再用余弦相似度确定优先比对顺序（若两范数之积小于 $10^{-12}$，程序将相似度置零）：

   $$
   S(f,g)=\frac{f^{\mathsf T}g}{\|f\|_2\|g\|_2}
   $$ (eq-crystor-cosine)

**读数提醒**：`similarity_tol` 只负责优先筛查候选对，不会单独把两个结构合并；去重阈值也不是热力学相稳定性判据。报告里的命中次数 `Hits` 只统计本次有限采样与弛豫落入同一盆地的频率，不能当成该相在自然界中的生成概率。

## 3. 操作步骤

### 3.1 输入文件与核心参数对照

从项目根目录进入算例目录；完整配置见[同例 JSON](../../examples/crystor_Si/manual/task.json)与[同例 INI](../../examples/crystor_Si/manual/task.in)，参考结构见[initial.POSCAR](../../examples/crystor_Si/manual/initial.POSCAR)。重复运行时，请在同级新建工作副本以保留相对路径。

```bash
cd examples/crystor_Si/manual
```

本例使用项目归档的 MACE-MH-1 模型快照（`dataset_type = 'omat_pbe'`，`tensor_dtype = 'float64'`）。对照 `src/crystor/schema.py`，下表列出本例的关键参数与默认值差异：

```{tabularcolumns} \X{24}{100}\X{18}{100}\X{18}{100}\X{40}{100}
```

| 参数 | schema 默认值 | 本例值 | 含义与实操提醒 |
| --- | --- | --- | --- |
| `target_formula` | `""`（必填） | `"Si"` | 约化化学式；多元素时程序先按最大公约数约化，再乘 $Z$ |
| `formula_units` | `None` | `"8"` | 针对约化化学式的倍数 $Z$，支持单值、列表或区间（如 `"2-4"`） |
| `symmetry_groups` | `"1-230"` | `"227"` | 本例高度受限；低维体系自动对应层群 `1-80` / 线群 `1-75` / 点群 `1-56` |
| `target_phases` | `10` | `1` | 收集够目标独特相数后是否停下由 `stop_on_target_phases` 控制 |
| `max_trials` | `30` | `5` | 最大尝试预算上限；并非必跑满的次数 |
| `relax_method` | `"single"` | `"fire_lbfgs"` | 局部淬火器：先 FIRE 预弛豫再切 L-BFGS 精修，不改变外层搜索策略 |
| `relax_steps` | `60` | `200` | 单个候选共享的全部局部优化步数预算 |
| `force_tol` | `0.02` | `0.02`（默认） | 局部弛豫最大原子力判据（eV/Å） |
| `phase_deduplication` | `true` | `true`（默认） | 开启后按 `energy_tol`（默认 0.005 eV/atom）与几何映射合并等价相 |
| `stop_on_target_phases` | `true` | `true`（默认） | 设 `false` 可强制跑满 `max_trials`；使用 `quench_workers > 1` 并行淬火时必设 `false` |

<!-- primary-four:start -->

### 3.2 INI 调用

将以下输入保存为 `task.in`，或使用算例目录中的同名文件。

```ini
[SYSTEM]
task_type = 'crystor'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false

[POTENTIAL]
potential_type = 'mace'
potential_file = '../../../models/mace-mh-1.model'
dataset_type = 'omat_pbe'
compute_device = 'cpu'
tensor_dtype = 'float64'

[CRYSTOR]
target_formula = 'Si'
lattice_dim = '3D'
formula_units = '8'
symmetry_groups = '227'
target_phases = 1
max_trials = 5
random_seed = 42
relax_atoms = true
relax_cell = true
relax_method = 'fire_lbfgs'
relax_steps = 200
output_directory = 'results'
output_prefix = 'crystor'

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

canvas --task crystor \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=3 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.dataset-type="omat_pbe"' \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--crystor.target-formula="Si"' \
  '--crystor.lattice-dim="3D"' \
  '--crystor.formula-units="8"' \
  '--crystor.symmetry-groups="227"' \
  --crystor.target-phases=1 \
  --crystor.max-trials=5 \
  --crystor.random-seed=42 \
  --crystor.relax-atoms=true \
  --crystor.relax-cell=true \
  '--crystor.relax-method="fire_lbfgs"' \
  --crystor.relax-steps=200 \
  '--crystor.output-directory="results"' \
  '--crystor.output-prefix="crystor"' \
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
    "task_type": "crystor",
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
  "crystor": {
    "target_formula": "Si",
    "lattice_dim": "3D",
    "formula_units": "8",
    "symmetry_groups": "227",
    "target_phases": 1,
    "max_trials": 5,
    "random_seed": 42,
    "relax_atoms": true,
    "relax_cell": true,
    "relax_method": "fire_lbfgs",
    "relax_steps": 200,
    "output_directory": "results",
    "output_prefix": "crystor"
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
    'crystor',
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
    crystor={'target_formula': 'Si',
     'lattice_dim': '3D',
     'formula_units': '8',
     'symmetry_groups': '227',
     'target_phases': 1,
     'max_trials': 5,
     'random_seed': 42,
     'relax_atoms': True,
     'relax_cell': True,
     'relax_method': 'fire_lbfgs',
     'relax_steps': 200,
     'output_directory': 'results',
     'output_prefix': 'crystor'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
```

<!-- primary-four:end -->

## 4. 输出文件核查表与实录片段

运行结束后，按从总览到单构型的顺序核对输出目录 `results/`：

```{tabularcolumns} \X{34}{100}\X{66}{100}
```

| 输出文件（以前缀 `calculation_` 为例） | 应该先检查什么 |
| --- | --- |
| `*_csp_summary.txt` | `Evaluated Trials`、`Unique Candidates`、`Failed Quenches`、表头中的 `dE (meV)`、`Hits`、`Vol(A^3/at)` |
| `*_rank_01.vasp` 等候选结构 | 原子数 `Nat(Z)`、晶胞参数与最短键长；确认没有塌缩或非物理真空 |
| 逐候选弛豫报告 | 每个尝试是否真正收敛到 `force_tol`，以及是否触发了 `fire_lbfgs` 恢复重启 |

以下是归档 `run01` 的 `calculation_csp_summary.txt` 完整原文摘录：

```text
  Target Formula       : Si
  Lattice Dimension    : 3D (Periodic Bulk)
  Cell Relaxation Mode : Full Variable-Cell (relax_axes='xyz')
  Multiplicity Pool (Z): [8]
  Target Pressure      : 0.00 GPa
  Evaluated Trials     : 1 structures (from 1 attempts)
  Unique Candidates   : 1 structures retained
  Failed Quenches      : 0 (excluded)
  PES Quenching Status : ENABLED (Converged Candidates Only)
  Total Wall-Clock Time: 20.06 s
--------------------------------------------------------------------------------
  Rank | Energy (eV/at) | dE (meV) | Hits | Nat(Z) | Space Group  | Vol(A^3/at)
--------------------------------------------------------------------------------
  #1   | -5.42569       | 0.00     | 1    | 8(8)   | SG-227 Fd-3m | 20.42
```

## 5. 结果分析与人工体检

拿到排名表后，先做 4 步快速体检，再决定要不要扩大预算或送下游算声子/弹性：

1. **预算是否提前截断**：本例 `max_trials = 5`，但 `Evaluated Trials` 只有 `1` 次——因为 `target_phases = 1` 且 `stop_on_target_phases` 默认为 `true`，首个候选收敛后程序立即收工。**不要**误把 1 次命中解读成“尝试了 5 次全部落入同一相”。
2. **量级心算**：排名 #1 候选每原子能量 `-5.43 eV/atom`、总原子数 8，乘积得 `-43.41 eV`（对照弛豫摘要总能 `-43.41 eV`）；单原子体积 `20.42 Å³/atom × 8 = 163.36 Å³`（原始晶胞 `163.37 Å³`，立方边长 $163.37^{1/3} = 5.47$ Å）。
3. **几何键长核查**：金刚石型 Si 的理想键长为 $\frac{\sqrt{3}}{4} a$。把 `a = 5.47 Å` 代入得 `2.37 Å`，正好吻合下表中的最小镜像距离（MIC）`2.37 Å`。
4. **对称性标签不是弛豫后认证**：报告里的 `SG-227 Fd-3m` 反映**初始生成阶段**的对称性约束；默认 `preserve_symmetry = false` 时，变胞弛豫可能打破初始群。对低维体系（如 2D MoS2），更不能单凭初始层群就把结果认定为 H 相或 T 相，必须检查配位环境。

本例的检查建议保存在 [reference.json](../../examples/crystor_Si/reference.json)；该文件不包含实验数值。

<!-- tutorial-results:start -->
### 归档计算结果（run01）

归档运行指定 Si、8 原子、初始空间群 227、最大 5 次尝试，但由于 `target_phases = 1`，第 1 个合格候选出现后即提前结束。运行记录为：尝试 1 次、接受 1 个、失败松弛 0 次、耗时 20.06 s；报告能量 −5.43 eV/原子、体积 20.42 Å³/原子。

因为仅保留了 1 个候选，能量排序图实际只是一个单点，**不能**用来论证搜索充分或已找到全局最低能。实际课题中，应放开空间群与 $Z$ 池、提高 `target_phases` 与 `max_trials`、切换多个随机种子，再对代表候选单独检验势函数依赖与动力学稳定性。

搜索报告 (本地归档 `benchmark/tutorial_runs/crystor_Si/run01/calculation/calculation_csp_summary.txt`) ·
候选结构 (本地归档 `benchmark/tutorial_runs/crystor_Si/run01/calculation/calculation_rank_01.vasp`) ·
运行日志 (本地归档 `benchmark/tutorial_runs/logs/crystor_Si_run01.log`) ·
运行哈希 (本地归档 `manual/_static/results/crystor_Si/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/crystor_Si/task.json`) · [绘图设置](../../examples/crystor_Si/manual/plot.in)。

<!-- structure-results:start -->
### 结构结果与关键几何参数

```{tabularcolumns} \X{30}{100}\X{32}{100}\X{38}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 排名第一候选 | Si8；8 原子 | a, b, c = 5.47, 5.47, 5.47 Å |
| 晶胞夹角 α, β, γ | 度 | 90.00, 90.00, 90.00 |
| 体积 / 最短原子间距（MIC） | 163.37 Å³ | 2.37 Å |

下载排名第一候选坐标 (本地归档 `manual/_static/results/structures/crystor_Si_01.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/crystor_Si/run01/calculation/calculation_rank_01.vasp`)

本表只记录单一候选的几何参数；原始标签为 SG-227，不代表搜索完备性已获证明。

<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 排错与收敛检查

### 6.1 常见故障速查

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 直接改法 |
| --- | --- | --- |
| 设置了 `quench_workers > 1` 直接报错 | schema 要求并行淬火必须同时满足 `airss`、`relax_atoms = true` 与 `stop_on_target_phases = false` | 先关闭提前停止，或改用单进程跑遗传/粒子群策略 |
| 2D/1D 搜索设非零 `target_pressure` 被拒 | 低维体系含真空层，静水压 $PV$ 项没有物理定义 | 将 `target_pressure` 设回 `0.0`，改用 `in_plane_stress_tol`（2D）或 `axial_force_tol`（1D） |
| `Failed Quenches` 比例过高 | 初始体积过小/原子硬球重叠、ML 势在极端短距外推爆炸，或 `relax_steps` 不足 | 适当调高 `min_distance_ratio`（默认 0.70）与 `volume_factor`，并改用 `relax_method = 'fire_lbfgs'` |
| 明明是同一种晶相却未去重 | `energy_tol`（0.005 eV/atom）过紧，或弛豫未彻底收敛导致微小晶格畸变 | 先收紧代表候选的 `force_tol`，再核对 `mapping_retry_budget`（需为 0 或大于 2,000,000） |

### 6.2 扩大搜索前的收敛检查

```{tabularcolumns} \X{18}{100}\X{42}{100}\X{40}{100}
```

| 检查维度 | 可执行的比较思路 | 应盯住的变化量 |
| --- | --- | --- |
| 搜索域 | `227` 单群拓展到合理群集合（如 `1-230`）与多个 $Z$ | 是否浮现不同配位或更低能的结构族 |
| 采样统计 | `max_trials`: 5 -> 50 -> 200，切换多个 `random_seed`（或 `search_seeds`） | 新低能相发现率、命中数与未收敛比例 |
| 精修稳定 | 对前若干候选收紧 `force_tol`、增加 `relax_steps` | 能量排序是否反转、去重聚类是否稳定 |

### 源码与验证案例

- [参数 schema](../../src/crystor/schema.py)
- [计算 engine](../../src/crystor/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/crystor.py`)

<!-- tutorial-calls:start 0:examples/calculation_modes/crystor_airss_pso/task.json -->

## 附例 · Ar 团簇的 AIRSS-PSO 搜索

当搜索空间转向无周期团簇（`0D`）或希望在有限预算内利用历史最优构型引导位移时，可以把 `search_strategy` 切换到 `airss_pso`。本例使用 LJ 势（`lj_epsilon = 0.01032` eV、`lj_sigma = 3.405` Å、`lj_cutoff = 5.5` Å）搜索 `Ar` 二聚体（`formula_units = "2"`、`lattice_dim = "0D"`）。

从相同化学式倍数的粒子中挑出个体历史最优与群体最优结构，把匹配后的笛卡尔位移分别记作 $\Delta_p$ 与 $\Delta_g$，原始试探位移为：

$$
v'=0.70v+1.40r_p\odot\Delta_p+1.40r_g\odot\Delta_g
$$ (eq-pso)

随机数 $r_p, r_g$ 按分量独立抽样；更新后扣除整体漂移，并受限于约束与最大步长。当粒子池数量不足时，程序仍通过随机生成补充新候选。

### 与主例的关键差异

```{tabularcolumns} \X{26}{100}\X{22}{100}\X{24}{100}\X{28}{100}
```

| 参数 | 主例 `crystor_Si` | 本附例 `crystor_airss_pso` | 作用差异 |
| --- | --- | --- | --- |
| `search_strategy` | `"airss"`（默认） | `"airss_pso"` | 开启粒子群位移引导 |
| `lattice_dim` / `pbc_dimension` | `"3D"` / `3` | `"0D"` / `0` | 团簇模式，`relax_cell = false` |
| `stop_on_target_phases` | `true`（默认） | `false` | 强制跑满 `max_trials = 6` |
| `relax_method` / `export_format` | `"fire_lbfgs"` / `"poscar"` | `"single"` / `"extxyz"` | 精简局域弛豫并导出 ExtXYZ |

从仓库根目录进入 [task.json](../../examples/calculation_modes/crystor_airss_pso/task.json) 所在目录后直接运行（需要 INI/CLI/Python 模板时可运行 `canvas --template crystor`）：

```bash
cd examples/calculation_modes/crystor_airss_pso
canvas --run task.json --result-file receipt.json
```

**判读提醒**：`target_phases = 4` 在 `stop_on_target_phases = false` 时不再提前终止，因此仍会完成 6 次预算尝试。对于 Ar 二聚体，LJ 势能极小点距为 $2^{1/6}\sigma \approx 3.82$ Å，可直接打开导出的 `artifacts/` ExtXYZ 量取键长做物理复核。若要与 `airss_genetic` 等策略横向比较，必须统一化学式、势参数、原子数与每原子能量基准。

<!-- tutorial-calls:end -->

## 7. 练习题

1. **提前终止的陷阱**\
   把本例 `task.json` 复制到新目录，只改 `stop_on_target_phases = false` 与 `target_phases = 5`，保持 `random_seed = 42` 与 `max_trials = 5` 重跑。观察 `Evaluated Trials` 与 `Hits` 的变化，说明“尝试 5 次”和“收集 1 个相”为什么是两件不同的事。

   *验收思路*：`Evaluated Trials + Failed Quenches` 应等于 `5`；若 5 次都弛豫进同一金刚石盆地，`Hits` 会从 `1` 变为 `5`，`Unique Candidates` 仍为 `1`。

2. **放开对称群边界**\
   在工作副本里把 `symmetry_groups` 改为 `"1-230"`、`formula_units` 设为 `"2-8"` 并扩大 `max_trials` 到 `30`，比较新出现的候选与 `SG-227` 的 $\Delta e_i$ 和配位环境。

   *验收思路*：按 {eq}`eq-ranking` 核对 $\Delta e_i$ 是否出现多于一个 `Unique Candidates`；若出现低于金刚石相的怪异短距结构，先检查所用势在短键长区间的排斥分支是否足够可靠。

3. **化学式约化与 $Z$ 池核算**\
   若把 `target_formula` 写成 `"Si2"` 而 `formula_units = "4"`，根据 `src/crystor/schema.py` 的 GCD 约化逻辑，每个候选晶胞最终包含多少个 Si 原子？如果是 `"TiO2"` 配 `formula_units = "2-4"` 呢？

   *验收思路*：`"Si2"` 先被约化为 `"Si"`（1 原子/f.u.），乘 `Z = 4` 得 4 原子而非 8 原子；`"TiO2"` 约化后为 3 原子/f.u.，`Z = 2-4` 对应 6、9、12 原子。

4. **外压与焓排序**\
   在 `3D` Si 副本上分别设置 `target_pressure = 0.0` 和 `target_pressure = 12.0`（GPa），检查报告中的 `Target Pressure` 与排序基准；再尝试在 `2D` 体系上设置非零外压，观察程序报错信息。

   *验收思路*：12.00 GPa 下排序依据变为 {eq}`eq-rank-h` 的 $h_i = (E_i + PV_i)/N_i$（注意 $1\ \text{eV/Å}^3 \approx 160.22\ \text{GPa}$ 换算）；`2D` 设非零外压时 schema 应直接报错拦截。

5. **键长手算核验**\
   打开 `calculation_rank_01.vasp` 或下载的 `crystor_Si_01.extxyz`，用立方晶胞公式 $d_{\rm NN} = \frac{\sqrt{3}}{4} a$ 对比报告体积 `20.42 Å³/atom` 对应的晶格常数与实际最短镜像距离。

   *验收思路*：$a = (8 \times 20.42)^{1/3} \approx 5.47$ Å，$d_{\rm NN} \approx 2.37$ Å，与表格中的 MIC 距离一致；如果二者差出 10.00% 以上，说明弛豫可能滑入了非金刚石配位（如 $\beta$-Sn 或无定形）结构。

6. **并行淬火条件排查**\
   故意在 `task.json` 里设置 `quench_workers = 2` 而保持 `stop_on_target_phases = true`，运行 `--validate-only` 或正常启动，读懂 schema 报错并修正配置。

   *验收思路*：schema 应明确要求 `airss`、`relax_atoms = true` 与 `stop_on_target_phases = false`；修正后重新运行 `--validate-only` 不再报错，说明并行进程需要固定预算才能公平调度。

## 参考文献

1. C. J. Pickard and R. J. Needs, "Ab initio random structure searching," *J. Phys.: Condens. Matter* **23**, 053201 (2011).
2. Y. Wang, J. Lv, L. Zhu, and Y. Ma, "Crystal structure prediction via particle-swarm optimization," *Phys. Rev. B* **82**, 094116 (2010).
3. M. Valle and A. R. Oganov, "Crystal fingerprint space—a novel paradigm for studying crystal-structure sets," *Acta Cryst.* **A66**, 507–517 (2010).
