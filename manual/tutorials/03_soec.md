# 03 · 金刚石二阶弹性常数及二维扩展

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`soec` · 算例：`examples/soec_diamond` · 编辑日期：2026-12-25**

第 02 章的 EOS 只告诉我们晶体有多抗“均匀压缩”（一个标量 $B_0$），却回答不了它沿着 `[100]` 拉扯时硬不硬、抵抗剪切变歪的能力强不强、会不会一受剪就失稳。二阶弹性常数张量 $C_{IJ}$ 正是把这种**各向异性线性刚度**完整刻画出来的工具：对立方金刚石而言，独立分量只有 $C_{11}$、$C_{12}$ 和 $C_{44}$ 三个；对低对称晶体则更多。本章以金刚石三维弛豫离子应力法为主干示范，同时说明二维薄层按面内面积归一化（N/m）的核心注意点，并附带一个 FCC Ar 能量法对照算例。

## 1. 功能用途

启动 `soec` 前，先明确**方法、内部自由度和维数归一化**这三个开关怎么配：

```{tabularcolumns} \X{26}{100}\X{26}{100}\X{48}{100}
```

| 物理问题与体系 | 推荐设置 | 关键边界与提醒 |
| --- | --- | --- |
| 三维体相晶体标准弹性常数 | `lattice_dim = "3d"`，`soec_method = "stress"`，`relax_atoms = true` | 应力法仅需一阶导数拟合，通常比能量法对小应变噪声更不敏感 |
| 校验应力张量实现或无解析应力势 | `soec_method = "energy"` | 从 $E(\eta)$ 二次曲率恢复 $C_{IJ}$，适合与应力法交叉核对 |
| 固定内坐标（clamped-ion）vs 允许内弛豫 | `relax_atoms = false` / `true` | 两类常数物理定义不同，**绝不能混比**（对金刚石等非中心单原子基元有区别） |
| 二维单层（如石墨烯、MoS₂） | `lattice_dim = "2d"`，`pbc_dimension = 2` | 按面内面积归一化，单位 **N/m**，应不随真空厚度改变 |
| 一维纳米线/纳米管 | `lattice_dim = "1d"`，`periodic_axis` 设实际周期轴 | 按长度归一化，切勿照搬默认 `periodic_axis = "z"` |
| 有限温弹性常数 | `temperature_k > 0` | 启用 MD 采样（`thermal_npt_steps`/`thermal_nvt_steps`），需另行检查平衡与时长 |

同时牢记：满足 Born 弹性稳定性条件只说明晶体在**长波均匀弹性畸变**下稳定，并不排除布里渊区边界存在声子虚频（仍需第 08 章 `phonon` 检查），也不能自动代替有限温相稳定性分析。

## 2. 算法原理

### 2.1 弹性能展开、Voigt 约定与两种求解路线

在零压参考平衡态附近，对晶胞施加微小均匀应变 $\eta_I$（工程 Voigt 顺序 $xx, yy, zz, yz, xz, xy$，其中后三个剪切分量为对应张量分量的 2 倍），单位参考体积的二阶弹性能密度为：

$$
\frac{\Delta E^{(2)}}{V_0}=\frac12\sum_{IJ} C_{IJ}\eta_I\eta_J
$$ (eq-elastic)

- **应力—应变法（`stress`）**：对每条应变路径求应力线性斜率；在零压立方态下，单独施加 $\eta_1$ 时，纵向应力 $\sigma_1$ 的斜率直接给出 $C_{11}$，横向应力 $\sigma_2, \sigma_3$ 的斜率给出 $C_{12}$，独立剪切路径斜率给出 $C_{44}$。直观上看，等幅正负应变的中心差分会消掉微小常数残余应力：

$$
C_{IJ}\simeq\frac{\sigma_I(+h\mathbf e_J)-\sigma_I(-h\mathbf e_J)}{2h}
$$ (eq-stiffness)

- **能量—应变法（`energy`）**：直接拟合 $\Delta E(h)/V_0$ 随应变的二次项系数。实际程序用多个等距应变点做回归，以同时监控 $R^2$、RMSE 和残差。

### 2.2 立方体模量、Born 判据与多晶平均

对于立方晶系，静水压缩对应 $\eta_1=\eta_2=\eta_3$，因此弹性张量给出的体模量必须满足：

$$
B=\frac{C_{11}+2C_{12}}{3}
$$ (eq-cubic-b)

这正好提供了和第 02 章 EOS 体模量交叉体检的桥梁。零压下立方晶体的三项 Born 力学稳定性判据 [1, 3] 为：

$$
C_{44}>0,\qquad C_{11}-C_{12}>0,\qquad C_{11}+2C_{12}>0
$$ (eq-cubic-stability)

它们分别对应抗剪切（$C_{44}$ 三重简并本征值）、抗四方剪切（$C_{11}-C_{12}$ 二重简并本征值）和抗静水压缩（$C_{11}+2C_{12}$ 单重本征值）的正定性。注意在有限外压下必须改用含应力修正的稳定性判据，不能照搬上式。拿到单晶 $C_{IJ}$ 与柔度张量 $S_{IJ}=C_{IJ}^{-1}$ 后，程序按 Voigt–Reuss–Hill（VRH）平均 [2] 估算多晶等效体模量 $B$、剪切模量 $G$、杨氏模量 $E$ 和泊松比 $\nu$，并附带 Pugh 比 $B/G$、Cauchy 压力 $C_{12}-C_{44}$ 等脆韧性指标。

## 3. 操作步骤

### 3.1 输入文件与关键参数速查

从仓库根目录进入算例目录。该目录已备齐[同例 JSON](../../examples/soec_diamond/manual/task.json)、[同例 INI](../../examples/soec_diamond/manual/task.in)和[初始结构](../../examples/soec_diamond/manual/initial.POSCAR)。做应变窗口收敛或对比 `stress` 与 `energy` 时，请在 `examples/soec_diamond/` 下复制工作副本并改写 `output_prefix`。

```bash
cd examples/soec_diamond/manual
canvas task.in --validate-only
```

本例使用归档的 `mace-mh-1.model` 快照，开启 `auto_relax = true` 先把参考晶胞弛豫到近零压，再施加以 $\pm 1.00\%$ 为范围的 5 点形变路径。常用参数与 `src/soec/schema.py` 默认值对照如下：

```{tabularcolumns} \X{22}{100}\X{14}{100}\X{26}{100}\X{38}{100}
```

| 参数 | 本例取值 | schema 默认值 / 可选值 | 含义与常见误区 |
| --- | --- | --- | --- |
| `soec_method` | `"stress"` | `"stress"`（`stress` / `energy`） | 两条独立求解路线，可互作交叉核验 |
| `lattice_dim` | `"3d"` | `"3d"`（`1d` / `2d` / `3d` / `auto`） | 决定物理维数与面积/长度归一化 |
| `periodic_axis` | 默认 | `"z"`（`x` / `y` / `z`） | 仅 1D 体系生效，须与结构真实周期轴一致 |
| `strain_range` | `0.01` | `0.01` | 最大应变幅度；过大混入高阶项，过小放大数值噪声 |
| `num_points` | `5` | `4` | 每条形变路径上的采样点数 |
| `auto_relax` | `true` | `true` | 应变前是否先优化参考晶胞消除残余应力 |
| `relax_atoms` | `true` | `true` | `true` 为 relaxed-ion，`false` 为 clamped-ion |
| `force_tol` | `0.0001` | `0.0001` eV/Å | 内部优化精度；弹性响应对力残差敏感，宜保持 `1e-4` |
| `symmetry_prec` | 默认 | `0.0001` Å | 晶体对称性识别容差 |
| `temperature_k` | 默认 | `0.0` K | 大于 `0` 时进入有限温 MD 采样分支 |
| `directional_analysis` | 默认 | `true` | 是否计算各向异性模量与方向极图数据 |

下面四节完整展示一级主干任务的四种等价入口。导出空白模板可运行 `canvas --template soec --format json --output template.json`。

<!-- primary-four:start -->

### 3.2 INI 调用

下载[完整 INI](../../examples/soec_diamond/manual/task.in)后按原样保存（长参数保持在同一物理行），然后执行：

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

canvas --task soec \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=3 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.dataset-type="omat_pbe"' \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--soec.lattice-dim="3d"' \
  '--soec.soec-method="stress"' \
  --soec.strain-range=0.01 \
  --soec.num-points=5 \
  --soec.relax-atoms=true \
  --soec.auto-relax=true \
  --soec.force-tol=0.0001 \
  '--soec.output-prefix="soec"' \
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
    "task_type": "soec",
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
  "soec": {
    "lattice_dim": "3d",
    "soec_method": "stress",
    "strain_range": 0.01,
    "num_points": 5,
    "relax_atoms": true,
    "auto_relax": true,
    "force_tol": 0.0001,
    "output_prefix": "soec"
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
    'soec',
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
    soec={'lattice_dim': '3d',
     'soec_method': 'stress',
     'strain_range': 0.01,
     'num_points': 5,
     'relax_atoms': True,
     'auto_relax': True,
     'force_tol': 0.0001,
     'output_prefix': 'soec'},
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
| `calculation_soec_report.txt` | 本征值与 Born 判据、$6\times 6$ $C_{IJ}$ 矩阵、VRH 多晶模量、脆韧指标与逐分量回归 $R^2$/RMSE | 第 1 个打开 |
| `calculation_soec_tensors.dat` | 原始高精度刚度矩阵 $C_{IJ}$（GPa）与柔度矩阵 $S_{IJ}$（1/GPa） | 下游解析与核验 |
| `calculation_soec_fits_*.pdf` | 各分量应力—应变线性拟合图（启用绘图时生成） | 检查线性度与离群点 |
| `relaxed.vasp` | 应变前预优化后的参考晶胞 | 核查对称性与键长 |
| `checkpoint.json` | 应变点检查点，支持中途中断后续算 | 大超胞任务留档 |

以下摘录归档 `run01` 的 `calculation_soec_report.txt` 核心摘要（保留原始精度）：

```text
Methodology            : STRESS-STRAIN FORMULATION
Internal Relaxations   : ENABLED (Relaxed-ion)
Born Stability Status  : STABLE (All 6 eigenvalues > 0)
Universal Anisotropy A :       0.1859
Stiffness Eigenvalues  :   557.44,   557.44,   557.44,   753.99,   753.99,  1179.88 GPa
  Bulk Modulus  : Voigt =  393.293 | Reuss =  393.293 | Hill =  393.293 GPa
  Shear Modulus : Voigt =  485.264 | Reuss =  467.866 | Hill =  476.565 GPa
  Young's Modulus (E)     :   1018.367 GPa
  Poisson's Ratio (nu)    :     0.0684
```

## 5. 结果分析

拿到刚度矩阵后，建议立刻完成四步手算体检：

1. **检查立方对称性与非零元噪声**：在 `calculation_soec_tensors.dat` 中，理论为零的剪切—正应力耦合项（如 `C14`、`C15`、`C16`）数量级仅为 `1e-5` 至 `1e-4 GPa`，远低于主分量 `141.96–895.95 GPa`；说明对称性保持非常干净，无明显数值畸变。
2. **手算体模量与三个 Born 本征值**：把主分量代入式 {eq}`eq-cubic-b` 和式 {eq}`eq-cubic-stability`：

   $$
   B = \frac{895.95 + 2\times 141.96}{3} = 393.29\ \mathrm{GPa}
   $$

   同时 $C_{44} = 557.44$ GPa（三重简并）、$C_{11}-C_{12} = 753.99$ GPa（二重简并）、$C_{11}+2C_{12} = 1179.88$ GPa（单重简并），全部严格大于零，与报告中的 6 个本征值完全一致。
3. **核对物理脆韧定性**：金刚石是典型的强共价脆性超硬材料——报告给出的 Pugh 比 $B/G = 0.83$（远低于韧脆界线 `1.75`）、Cauchy 压力 $C_{12}-C_{44} = -415.48\ \text{GPa}$（强烈为负，反映强方向性共价键）以及极低的泊松比 $\nu = 0.07$，均符合物理预期。
4. **理智分析各分量与实验偏差的方向**：相对算例 `reference.json` 中的室温绝热超声参考，$C_{11}$ 偏低 `16.96%`、$C_{12}$ 偏高 `14.49%`、$C_{44}$ 偏低 `3.56%`；而 Hill 体模量 `393.29 GPa` 与第 02 章 Vinet EOS `400.83 GPa` 相差 `1.92%`（却几乎等于 `bm4` 的 `393.31 GPa`）。注意不同分量偏差**正负相反**，所以不能用一个统一缩放系数去“修正”整张弹性张量。

<!-- tutorial-results:start -->
### 归档计算结果（run01）

使用 `mace-mh-1.model` 的 `omat_pbe` head，在优化后的金刚石原胞上
采用弛豫离子应力–应变法，最大应变为 ±1.00%。

```{tabularcolumns} \X{22}{100}\X{24}{100}\X{34}{100}\X{20}{100}
```

| 常数 | 计算值（GPa） | 随算例提供的室温实验参考（GPa） | 偏差 |
| --- | ---: | ---: | ---: |
| C11 | 895.95 | 1079.00 | -16.96% |
| C12 | 141.96 | 124.00 | 14.49% |
| C44 | 557.44 | 578.00 | -3.56% |

计算张量的六个本征值均为正，对应报告中的弹性稳定性判据满足；
这不等同于已经证明动力学或有限温热力学稳定。由张量得到的 Hill 体模量
为 393.29 GPa，而另一教程的 Vinet EOS 拟合为 400.83 GPa，
相差 1.92%；两者使用的变形和拟合方式不同，
尚需应变幅度和 EOS 拟合窗口收敛来解释差异。

参考值与来源随 [算例参考文件](../../examples/soec_diamond/reference.json) 保存；
这里比较的是静态弛豫离子计算与室温绝热测量，二者条件并不完全相同。
实验来源的原文未在本次访问中核对，数值仅按算例既有参考列出。

弹性报告 (本地归档 `benchmark/tutorial_runs/soec_diamond/run01/calculation/calculation_soec_report.txt`) ·
原始张量 (本地归档 `benchmark/tutorial_runs/soec_diamond/run01/calculation/calculation_soec_tensors.dat`) ·
实验比较 (本地归档 `benchmark/tutorial_runs/soec_diamond/run01/experiment/experimental_comparison.txt`) ·
运行日志 (本地归档 `benchmark/tutorial_runs/logs/soec_diamond_run01.log`) ·
输入与结果哈希 (本地归档 `manual/_static/results/soec_diamond/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/soec_diamond/task.json`) · [绘图设置](../../examples/soec_diamond/manual/plot.in)。

### 分量差异与交叉验证

$C_{11}$ 控制轴向响应，$C_{44}$ 控制剪切，$C_{12}$ 描述泊松耦合；本例 `C11` 偏低而 `C12` 偏高，提示模型对键伸缩和键角耦合的描述精度并不均衡。后续做研究时建议固定同一个优化结构，把 `strain_range` 减半并对照 `energy` 法与 `stress` 法的结果。

<!-- structure-results:start -->
### 结构结果与关键几何参数

```{tabularcolumns} \X{34}{100}\X{28}{100}\X{38}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 力常数或应变计算参考结构 | C2；2 原子 | a,b,c = 2.51, 2.51, 2.52 Å |
| 晶胞夹角 α,β,γ | 度 | 59.84, 59.84, 59.67 |
| 体积 / 最短原子间距（MIC） | 11.20 Å³ | 1.53 Å |

下载力常数或应变计算参考结构坐标 (本地归档 `manual/_static/results/structures/soec_diamond_01.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/soec_diamond/run01/calculation/relaxed.vasp`)

表格为原始胞；结构图仅为显示重复 2×2×2，不代表新的位移超胞计算。

<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 常见问题与收敛检查

### 6.1 典型报错与异常排查

1. **零分量回归的 $R^2$ 显示 `0.000000`，误以为拟合失败**
   - *原因*：如 `C14`、`C15`、`C16` 这类因对称性严格为零的分量，斜率本身就是零，方差解释率 $R^2$ 没有意义。
   - *改法*：对零分量改看 `RMSE` 与 `Max Residual`（本例约 `4.53e-3` 至 `2.69e-2` GPa，远小于主分量应力）；只用 $R^2$ 评价主分量。
2. **二维材料改变真空厚度后刚度数值跟着缩水**
   - *原因*：误设 `lattice_dim = "3d"`，程序除以含真空层的总体积 $V_0$ 而不是面内面积 $A_0$。
   - *改法*：设 `lattice_dim = "2d"`、`pbc_dimension = 2`，输出改为 **N/m** 后再做真空厚度收敛检查。
3. **clamped-ion 与 relaxed-ion 结果混比出现巨大差值**
   - *原因*：对不含反演中心的亚晶格（如金刚石两原子原胞在剪切应变下），内部原子会通过微位移释放一部分剪切应力，令 relaxed-ion $C_{44}$ 明显低于 clamped-ion 值。
   - *改法*：横向比较文献时务必确认 `relax_atoms` 设定一致。
4. **`energy` 法在小应变下噪声极大**
   - *原因*：能量变化按 $h^2$ 缩放，在 $h = 0.005$ 时信号可能跌到 `1e-5` eV 量级，被 `float32` 或松弛力噪声淹没。
   - *改法*：确保 `tensor_dtype = "float64"`、收紧 `force_tol` 至 `1e-4` eV/Å，或优先改用 `stress` 法。
5. **非零外压下误套用零压 Born 判据**
   - *原因*：式 {eq}`eq-cubic-stability` 仅在零压参考态成立。
   - *改法*：高压弹性稳定性需先引入外压修正后的弹性刚度矩阵（Birch 系数），再检查正定性。

### 6.2 收敛性检查表

```{tabularcolumns} \X{18}{100}\X{34}{100}\X{48}{100}
```

| 检查维度 | 可执行的比较思路 | 重点观察量 |
| --- | --- | --- |
| 应变窗口 | `0.005` → `0.01` → `0.02` | 独立分量数值与拟合残差（`RMSE` / `Max Residual`） |
| 求解方法 | `stress` vs `energy` | 保持相同参考结构与 `relax_atoms` 定义 |
| 内部弛豫精度 | `1.00e-4` → `3.00e-5` eV/Å | 较小耦合分量及对称性残差 |
| 二维验证 | 石墨烯分别取 `15` / `20` / `25 Å` 真空 | 二维 `N/m` 刚度应近似不变 |

### 源码与回归案例

- [参数 schema](../../src/soec/schema.py)
- [计算 engine](../../src/soec/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/soec.py`)

<!-- tutorial-calls:start 0:examples/calculation_modes/soec_energy/task.json -->

## 附例：FCC Ar 能量法二阶弹性（对照路线）

当所使用的势函数没有解析应力接口，或者你想独立验证应力—应变法的结果时，可以切换为 `soec_method = "energy"`。本附例使用 Lennard–Jones 势的 FCC Ar（`relax_atoms = false`、`auto_relax = false`），直接从二次能量曲率提取刚度矩阵。

### 核心关系：能量曲率 vs 应力斜率

沿固定 Voigt 方向 $d$ 施加等幅正负应变 $\pm hd$，能量法约束刚度矩阵的一个二次型：

$$
\frac{E(hd)+E(-hd)-2E(0)}{V_0h^2}\simeq d^{\mathsf T}C d
$$ (eq-elastic-path)

而主算例使用的应力法则拟合每条路径的线性斜率：

$$
\left.\frac{d\sigma_I(hd)}{dh}\right|_{0}=\sum_J C_{IJ}d_J .
$$ (eq-soec-slope-design)

二维材料在换算时用参考面内面积 $A_0$ 代替体积 $V_0$（乘以 $V_0/A_0$ 消除真空层高度），从而得到单位 N/m 的本征面内刚度。

### 精简操作步骤

本附例的 CLI、JSON 与 Python API 结构与第 3 节一致；需要自动化调用时直接读取同目录的 [task.json](../../examples/calculation_modes/soec_energy/task.json)，或运行 `canvas --template soec --format json --output task.json` 生成模板并加 `--validate-only` 预检。进入目录保存以下 `tutorial.in` 后执行 `canvas --run tutorial.in --result-file receipt.json`：

```bash
cd examples/calculation_modes/soec_energy
```

```ini
[SYSTEM]
task_type = 'soec'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false
output_prefix = 'result'

[POTENTIAL]
potential_type = 'lj'
lj_epsilon = 0.01032
lj_sigma = 3.405
lj_cutoff = 5.5

[SOEC]
lattice_dim = '3d'
soec_method = 'energy'
strain_range = 0.01
num_points = 5
relax_atoms = false
auto_relax = false
force_tol = 0.0001

[EXECUTION]
cpu_threads = 1
num_workers = 1
inference_batch = 1

[PLOT]
plot_config_file = 'PLOT.json'
auto_plot = false
```

完成后打开输出的二阶刚度矩阵与报告，检查最低点两侧的抛物线采样是否对称、张量对称性残差是否足够小，并确认三个 Born 稳定不等式同时满足。由于本附例固定了参考晶胞与原子位置，结果对应 clamped-ion 弹性响应，不可直接与金刚石的 relaxed-ion 结果混比。

<!-- tutorial-calls:end -->

## 7. 本章思考与上机练习题

1. **手算立方体模量、本征值与 Cauchy 压力**\
   读取 calculation_soec_report.txt (本地归档 `benchmark/tutorial_runs/soec_diamond/run01/calculation/calculation_soec_report.txt`) 中的 $C_{11}$、$C_{12}$、$C_{44}$，手算 $B$、$C_{11}-C_{12}$、$C_{11}+2C_{12}$ 与 Cauchy 压力 $C_{12}-C_{44}$，核对它们与报告本征值及脆性判断（`BRITTLE`）是否一致。

   *验收思路*：$B = 393.29$ GPa、$C_{11}-C_{12} = 753.99$ GPa、$C_{11}+2C_{12} = 1179.88$ GPa、Cauchy 压力 `-415.48 GPa`（强烈为负，符合强方向性共价键）。

2. **用 `energy` 法交叉核验 FCC Ar 的 `stress` 法结果**\
   复制 `examples/calculation_modes/soec_energy/` 为两份独立目录，分别运行 `soec_method = "energy"` 与 `soec_method = "stress"`（其余参数完全一致）。对比 $C_{11}$、$C_{12}$、$C_{44}$ 与回归残差。

   *验收思路*：在 `float64` 精度与 `strain_range = 0.01` 下，两种方法求得的独立刚度分量应紧密一致；若减小应变至 `0.001`，观察哪种方法先受数值舍入噪声影响。

3. **应变窗口敏感性检查（金刚石）**\
   复制 `examples/soec_diamond/manual/` 并分别测试 `strain_range = 0.005`、`0.01` 与 `0.02`（保持 `num_points = 5` 与独立 `output_prefix`）。比较 `C11`、`C44` 的变化幅度及报告里的线性回归 `RMSE`。

   *验收思路*：指出当应变从 `0.01` 翻倍到 `0.02` 时，三阶非线性贡献是否开始抬高回归残差 `RMSE`。

4. **诊断报告里的 `R^2 = 0.000000` 现象**\
   在 `calculation_soec_report.txt` 中找出 `C14`、`C15`、`C16` 几行的 `R^2 Score` 与 `RMSE`，解释为什么 `R^2 = 0.000000` 完全正常，反而说明晶体对称性保持得很好。

   *验收思路*：立方对称性规定这些耦合项理论斜率为零，因此应力响应几乎为常数噪声，用 `RMSE`/`Max Residual` 评估比用 `R^2` 更有物理意义。

5. **二维石墨烯真空厚度无关性测试**\
   查看 `examples/soec_graphene/` 中的二维配置，解释为什么若误用 `lattice_dim = "3d"`，把真空层从 `15.00 Å` 改为 `30.00 Å` 会让表观 $C_{11}$ 跌成一半；而设为 `lattice_dim = "2d"` 后单位与结果如何变化。

   *验收思路*：说明三维归一化除以含真空体积 $V_0 = A_0 L_z$，而二维归一化消去 $L_z$，以 `N/m` 报告本征面内刚度。

6. **区分 Born 弹性稳定与声子动力学稳定**\
   结合本章金刚石已满足全部 Born 判据的结论，说明它还不能排除哪类失稳模式，以及应该配合本书哪一章做完整稳定性论证。

   *验收思路*：指出 Born 判据只检验长波极限（$\mathbf q \to 0$）均匀应变稳定性，无法检测有限波矢软模或光学支失稳，需配合第 08 章 `phonon` 检查全布里渊区无虚频。

## 参考文献

1. M. Born and K. Huang, *Dynamical Theory of Crystal Lattices* (Oxford University Press, Oxford, 1954).
2. R. Hill, *The Elastic Behaviour of a Crystalline Aggregate*, Proc. Phys. Soc. A **65**, 349–354 (1952).
3. F. Mouhat and F.-X. Coudert, *Necessary and sufficient elastic stability conditions in various crystal systems*, Phys. Rev. B **90**, 224104 (2014).
