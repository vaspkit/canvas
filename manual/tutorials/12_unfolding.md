# 12 · 完美 graphene 超胞反折叠与 KDOS

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`unfolding` · 算例：`examples/unfolding_graphene` · 编辑日期：2026-12-25**

一旦在晶体里放进空位、替位杂质或非晶无序，周期性变大，超胞布里渊区跟着缩小，原本清晰的几条原胞声子色散会被“折叠”成密密麻麻几十条横线，根本没法直接对照实验非弹性散射谱。声子反折叠（unfolding）[1, 2] 把每个超胞本征态重新投影回宿主原胞的平移群 Bloch 通道，用**谱权重 $W_\nu(\mathbf q)$** 标出“哪些分支还像完美晶体、哪些被缺陷打散展宽”。本章以完美两原子石墨烯的 `3×3×1` 超胞作基准映射演示（另有[归档力常数回放](mode_independent.md#石墨烯反折叠的归档力常数回放)），并如实保留本次 DOS 积分偏低与负频现象，带你学会排查而非轻信“权重守恒”。

## 1. 功能用途

开始前先分清两个最容易写反的超胞参数，并牢记一条硬物理限制：
- **`unfold_supercell` vs `ifc_supercell`**：`unfold_supercell` 定义宿主原胞到映射超胞的几何倍数，`ifc_supercell` 控制有限位移采样范围；两者角色不同，**绝不能互相替代**。
- **纯 Γ 超胞 Hessian 无法重构连续有限 $\mathbf K$ 色散**：如果外部输入只有单一超胞 Γ 点 Hessian 而没有周期镜像分辨的 IFC2，程序只能投影折回 Γ 点的离散相容波矢；盲目增大 `omega_points` 不会凭空补出缺失的色散物理信息。

## 2. 算法原理

### 2.1 波矢折叠、投影权重与和规则

行向量约定下，超胞矩阵 $M$ 把原胞分数波矢 $\mathbf q_{\rm frac}$ 折回超胞布里渊区波矢 $\mathbf K_{\rm frac}$：

$$
\mathbf K_{\mathrm{frac}}\equiv\mathbf q_{\mathrm{frac}}M^{\mathsf T}\pmod{1}
$$ (eq-fold)

用宿主平移投影算符 $P_{\mathbf q}$ 作用于超胞本征矢 $e_{\mathbf K\nu}$，得到谱权重与展宽谱函数 $A(\mathbf q,\omega)$ [1, 3]：

$$
W_\nu(\mathbf q)=\|P_{\mathbf q}e_{\mathbf K\nu}\|^2
$$ (eq-project)

$$
A(q,\omega)=\sum_\nu W_\nu(q)\delta(\omega-\omega_\nu)
$$ (eq-spectral)

理想映射满足两条严格**和规则**：同一个超胞模式在全部折叠通道上的权重之和为 `1`；固定原胞波矢时，所有超胞模式权重之和由实际原子数决定（完美两原子石墨烯为 `6`；含空位时按实际原子数下降）：

$$
\sum_G W_\nu(K+G)=1
$$ (eq-channels)

$$
\sum_\nu W_\nu(q)=\frac{3N_{\mathrm{actual}}}{|\det M|}
$$ (eq-trace)

具体实现中，令 $N_c$ 为宿主原胞副本数、$\ell$ 标记宿主平移、$\kappa$ 标记基元，将实际原子本征矢映射到宿主位点后，折回同一超胞波矢的傅里叶投影振幅与原子通道分解为：

$$
c_{\kappa\alpha,\nu}(G)=\frac{1}{\sqrt{N_c}}
\sum_\ell e^{-2\pi i\,G\cdot R_\ell}\,e_{\ell\kappa\alpha,\nu}.
$$ (eq-unfold-amplitude)

$$
W_{\nu,S}(\mathbf q)=W_\nu(\mathbf q)\sum_{i\in S,\alpha}|e_{i\alpha,\nu}|^2
$$ (eq-unfold-atom-channel)

注意只有互不重叠且覆盖全部实际原子的通道集合 $S$，其分通道权重之和才严格等于总权重。

## 3. 操作步骤

### 3.1 输入文件与关键参数速查

进入算例目录（含[同例 JSON](../../examples/unfolding_graphene/manual/task.json)、[同例 INI](../../examples/unfolding_graphene/manual/task.in)和[初始结构](../../examples/unfolding_graphene/manual/initial.POSCAR)），先做预检：

```bash
cd examples/unfolding_graphene/manual
canvas task.in --validate-only
```

关键参数与 `src/unfolding/schema.py` 默认值对照如下：

```{tabularcolumns} \X{22}{100}\X{14}{100}\X{26}{100}\X{38}{100}
```

| 参数 | 本例取值 | schema 默认值 / 可选值 | 含义与常见误区 |
| --- | --- | --- | --- |
| `unfold_supercell` | `[3, 3, 1]` | `[2, 2, 2]` | 宿主原胞到映射超胞的倍数 |
| `ifc_supercell` | `[3, 3, 1]` | `[2, 2, 2]` | 有限位移力常数采样范围，与上者角色不同 |
| `finite_disp` | `0.01` | `0.01` Å | 位移差分幅度 |
| `qpoint_mesh` | `[12, 12, 1]` | `[12, 12, 12]` | DOS 积分网格；二维体系法向取 `1` |
| `qpath_spacing` | `0.02` | `0.015` | 高对称路径采样密度 |
| `omega_points` | `500` | `500` | 频率轴网格点数（只影响画图分辨） |
| `smear_width` | `0.035` | `0.15` THz | KDOS 展宽；过宽会掩盖缺陷带分裂 |
| `verify` | 默认 | `true` | 开启投影和规则校验，但通过不代表频率收敛 |

<!-- primary-four:start -->

### 3.2 INI 调用

下载[完整 INI](../../examples/unfolding_graphene/manual/task.in)后按原样保存（长参数保持在同一物理行），然后执行：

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

canvas --task unfolding \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=2 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--potential.dataset-type="omat_pbe"' \
  '--unfolding.unfold-supercell=[3,3,1]' \
  '--unfolding.ifc-supercell=[3,3,1]' \
  --unfolding.auto-relax=false \
  --unfolding.finite-disp=0.01 \
  '--unfolding.qpoint-mesh=[12,12,1]' \
  --unfolding.calculate-dos=true \
  --unfolding.qpath-spacing=0.02 \
  --unfolding.omega-points=500 \
  --unfolding.smear-width=0.035 \
  '--unfolding.output-prefix="calculation"' \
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
    "task_type": "unfolding",
    "input_structure": "initial.POSCAR",
    "pbc_dimension": 2,
    "resume_calc": false
  },
  "potential": {
    "potential_type": "mace",
    "potential_file": "../../../models/mace-mh-1.model",
    "compute_device": "cpu",
    "tensor_dtype": "float64",
    "dataset_type": "omat_pbe"
  },
  "unfolding": {
    "unfold_supercell": [3, 3, 1],
    "ifc_supercell": [3, 3, 1],
    "auto_relax": false,
    "finite_disp": 0.01,
    "qpoint_mesh": [12, 12, 1],
    "calculate_dos": true,
    "qpath_spacing": 0.02,
    "omega_points": 500,
    "smear_width": 0.035,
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
    'unfolding',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': 'initial.POSCAR',
     'pbc_dimension': 2,
     'resume_calc': False},
    potential={'potential_type': 'mace',
     'potential_file': '../../../models/mace-mh-1.model',
     'compute_device': 'cpu',
     'tensor_dtype': 'float64',
     'dataset_type': 'omat_pbe'},
    unfolding={'unfold_supercell': [3, 3, 1],
     'ifc_supercell': [3, 3, 1],
     'auto_relax': False,
     'finite_disp': 0.01,
     'qpoint_mesh': [12, 12, 1],
     'calculate_dos': True,
     'qpath_spacing': 0.02,
     'omega_points': 500,
     'smear_width': 0.035,
     'output_prefix': 'calculation'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
```

<!-- primary-four:end -->

## 4. 输出文件

```{tabularcolumns} \X{42}{100}\X{38}{100}\X{20}{100}
```

| 文件名 | 内容与关键字段 | 核查顺序 |
| --- | --- | --- |
| `calculation_phonon_unfolding_report.txt` | 原胞/超胞原子数、路径点数、频率范围、DOS 积分模式数与路径刻度 | 第 1 个打开 |
| `calculation_phonon_ebs.dat` | 有效色散与投影谱权重矩阵 | 查权重和与分支恢复 |
| `calculation_phonon_unfolded_dos.dat` | 投影反折叠声子态密度 | 核对模式积分是否达标 |

## 5. 结果分析

本例是“**代数恒等式无误、但物理收敛未达标**”的绝佳诊断案例：
1. **投影和规则满足**：200 个路径 q 点上每点 54 个超胞模式的权重总和均紧贴理论值 `6.00`（最大偏离仅 `5.33e-15`），证明原胞—超胞几何映射本身严丝合缝。
2. **两个不能忽视的异常**：第一，最小超胞频率低至 **`-0.82 THz`**（二维 ZA 面外弯曲支对残余面内应力与超胞尺寸极敏感）；第二，频率网格虽覆盖 `-1.94` 至 `53.60 THz`，但四面体 DOS 积分只有 **`5.51`**（较理论值 `6.00` 缺了 **`8.18%`**）。
3. **排错顺序**：因此**绝不能**因为投影权重和等于 `6` 就把这张图当成已收敛的完美石墨烯谱；下一步应先对原胞做严格面内弛豫、检查残余应力，再扩充 `ifc_supercell` 和 `qpoint_mesh`。数据契约详见 [Unfolding 文档](../../src/unfolding/README.md)，检查建议见 [reference.json](../../examples/unfolding_graphene/reference.json)。

<!-- tutorial-results:start -->
### 归档计算结果：权重守恒但 DOS 未收敛（run01）

以两原子石墨烯原胞及 18 原子超胞计算，路径包含 200 个 q 点，每点
54 个超胞模式。路径上的权重总和均接近 6，最大偏差 `5.33e-15`。

```{tabularcolumns} \X{48}{100}\X{52}{100}
```

| 量 | 本次结果 |
| --- | --- |
| 最小超胞频率 | -0.82 THz |
| 四面体 DOS 积分 / 理论模式数 | 5.51 / 6 |
| 相对于 6 的积分缺口 | 8.18% |

权重总和满足投影恒等式，但这不能证明动力学稳定或 DOS 积分充分收敛。
本次存在负频率，且 DOS 积分少约 8.18%；不要把图作为已收敛的
完美石墨烯谱。应检查结构残余应力、有限位移力常数、虚频及频率范围，
并增加超胞和积分网格；上述诊断目前没有完成，不能单独确定差异来源。

反折叠谱数据 (本地归档 `benchmark/tutorial_runs/unfolding_graphene/run01/calculation/calculation_phonon_ebs.dat`) ·
DOS 数据 (本地归档 `benchmark/tutorial_runs/unfolding_graphene/run01/calculation/calculation_phonon_unfolded_dos.dat`) ·
报告 (本地归档 `benchmark/tutorial_runs/unfolding_graphene/run01/calculation/calculation_phonon_unfolding_report.txt`) ·
日志 (本地归档 `benchmark/tutorial_runs/logs/unfolding_graphene_run01.log`) ·
运行哈希 (本地归档 `manual/_static/results/unfolding_graphene/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/unfolding_graphene/task.json`) · [绘图设置](../../examples/unfolding_graphene/manual/plot.in)。

<!-- structure-results:start -->
### 结构结果与关键几何参数

```{tabularcolumns} \X{34}{100}\X{28}{100}\X{38}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 实际计算超胞 | C18；18 原子 | a,b,c = 7.38, 7.38, 15.00 Å |
| 晶胞夹角 α,β,γ | 度 | 90.00, 90.00, 120.00 |
| 体积 / 最短原子间距（MIC） | 707.51 Å³ | 1.42 Å |

下载实际计算超胞坐标 (本地归档 `manual/_static/results/structures/unfolding_graphene_01.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/unfolding_graphene/run01/results.npz`)

从结果文件恢复的计算几何，不代表随机样本的平均结构或新的几何优化。

<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 常见问题与收敛检查

1. **投影权重和等于 `6`，但 DOS 积分明显偏低且有虚频**
   - *原因*：权重守恒只检验几何映射矩阵正交性；二维石墨烯未弛豫或力常数范围不足会引起 ZA 支虚频并让部分负频/边缘态漏出积分范围。
   - *改法*：先对原胞做严格二维弛豫，再依次增大 `ifc_supercell`（`3×3×1 → 4×4×1 → 5×5×1`）与 `qpoint_mesh`。
2. **输入只有 Γ 点超胞 Hessian 却要求画连续色散**
   - *原因*：缺乏周期镜像分辨的 IFC2，无法做有限 $\mathbf K$ 傅里叶插值。
   - *改法*：提供镜像分辨 IFC2；否则仅查询折回 Γ 点的离散公度波矢。
3. **缺陷空位体系权重和小于宿主 `3N`**
   - *原因*：正常物理结果——空位少了 1 个原子，总权重减少 3 个自由度（式 {eq}`eq-trace`）。
   - *改法*：按实际原子数 $3N_{\rm actual}/|\det M|$ 核对和规则，不要误判为报错。
4. **把 `smear_width` 当成物理寿命线宽**
   - *原因*：`smear_width` 仅是谱图高斯展宽，并不包含三声子散射。
   - *改法*：调整展宽仅检查视觉分辨，需要真实寿命请转第 09 章 `anharmonic`。

```{tabularcolumns} \X{18}{100}\X{32}{100}\X{50}{100}
```

| 检查维度 | 可执行的比较思路 | 重点观察量 |
| --- | --- | --- |
| 力常数超胞 | `3×3×1 → 4×4×1 → 5×5×1` | ZA 支虚频是否消失、DOS 积分是否贴近 `6.00` |
| 频率轴与展宽 | `omega_points`: `500 → 1000`；对比 `smear_width` | 主峰位置不应随展宽漂移 |
| 缺陷浓度 | 完美基准通过后再引入空位/掺杂 | 区分周期缺陷浓度效应与采样范围 |

### 源码与回归案例

- [参数 schema](../../src/unfolding/schema.py)
- [计算 engine](../../src/unfolding/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/unfolding.py`)

<!-- tutorial-calls:start 0:examples/calculation_modes/unfolding_dos/task.json -->

## 附例：三维周期晶体投影与反折叠 DOS（精简对照）

在完整均匀布里渊区网格上对谱函数 $A(\mathbf q,\omega)$ 加权积分，得到投影反折叠态密度：

$$
g_{\mathrm{proj}}(\omega)=\sum_{\mathbf q}w_{\mathbf q}A(\mathbf q,\omega)
$$ (eq-unfold-dos)

注意高对称路径点并不代表等体积积分单元，不能直接对路径谱求和替代 DOS。本附例用三维 LJ 晶体（`unfold_supercell = [2, 1, 1]`、`ifc_supercell = [3, 3, 3]`、`qpoint_mesh = [4, 4, 4]`）演示两者取不同超胞的写法。完整 JSON/CLI/API 结构同第 3 节，自动化调用读取 [task.json](../../examples/calculation_modes/unfolding_dos/task.json)（或 [task.tutorial.in](../../examples/calculation_modes/unfolding_dos/task.tutorial.in)）并配合 `--validate-only`。进入目录执行：

```bash
cd examples/calculation_modes/unfolding_dos
canvas --run task.tutorial.in --result-file receipt.json
```

归档计算给出的零点能为 **`8.74e-3 eV/晶胞`**，谱频率上限为 **`2.12 THz`**；验证反折叠时须逐个检查同一 $q$ 点的谱峰对齐与投影权重归一性。

<!-- tutorial-calls:end -->

## 7. 本章思考与上机练习题

1. **辨析“投影和规则通过”与“DOS 收敛”**\
   结合本章 `run01` 的两组数字（权重最大偏差 `5.33e-15` vs DOS 积分 `5.51 / 6`），说明为什么不能只凭和规则就认定结果可靠。

   *验收思路*：和规则仅验证线性投影矩阵的代数正交性，不能发现力常数截断误差、残余应力导致的 ZA 负频或积分漏算。

2. **含单空位石墨烯超胞的理论总权重计算**\
   假设在 `3×3×1` 石墨烯超胞（完美 18 原子）中挖掉 1 个碳原子得到 17 原子缺陷胞。代入式 {eq}`eq-trace` 计算每个原胞波矢处的理论总投影权重。

   *验收思路*：$3 \times 17 / 9 = 5.67$（比完美石墨烯 `6.00` 少 `3/9 = 0.33`）。

3. **排查二维体系 `qpoint_mesh` 设置**\
   说明为何在石墨烯 `unfolding` 中 `qpoint_mesh` 应设为 `[12, 12, 1]` 而非 `[12, 12, 12]`。

   *验收思路*：沿法向真空方向无色散，设成 `12` 只会白白增加 12 倍重复计算而不改善积分精度。

4. **理解 `unfold_supercell` 与 `ifc_supercell` 的独立性**\
   结合本章附例中 `[2, 1, 1]` 与 `[3, 3, 3]` 的不同取值，解释两个参数各自决定的物理量。

   *验收思路*：`unfold_supercell` 决定宿主到映射超胞的折叠关系，`ifc_supercell` 决定有限位移求力常数的实空间相互作用截断范围。

5. **为什么纯 Γ Hessian 无法画连续 KDOS？**\
   用布里渊区折叠关系（式 {eq}`eq-fold`）解释为何缺少周期镜像分辨力常数时，增大 `omega_points` 和 `qpath_spacing` 仍无法生成任意有限 $\mathbf K$ 的色散。

   *验收思路*：单一 Γ 点 Hessian 仅包含折回 Γ 点的公度信息，丢失了不同晶胞平移像之间的相位差，故无法做任意 $\mathbf q$ 傅里叶插值。

## 参考文献

1. P. B. Allen, T. Berlijn, D. A. Casavant, and J. M. Soler, *Recovering hidden Bloch character: Unfolding electrons, phonons, and slabs*, Phys. Rev. B **87**, 085322 (2013).
2. T. B. Boykin, A. Ajoy, H. Ilatikhameneh, M. Povolotskyi, and G. Klimeck, *Brillouin zone unfolding method for effective phonon dispersion curves*, Phys. Rev. B **90**, 205414 (2014).
3. A. R. Overy, A. B. Cairns, M. J. Cliffe, A. Simonov, M. G. Tucker, and A. L. Goodwin, *Design of crystal-like aperiodic solids with selective disorder–phonon coupling*, Nat. Commun. **7**, 10445 (2016).
