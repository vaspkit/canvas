# 09 · 金刚石 IFC3、三声子散射与 RTA 热导率

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`anharmonic` · 算例：`examples/anharmonic_diamond` · 编辑日期：2026-12-25**

在纯谐近似（第 08 章）的世界里，声子波包彼此擦肩而过从不碰撞，寿命无穷大，晶格热导率也是无穷大。要算出有限的晶格热导率 $\kappa$，就必须引入势能展开的三阶项（三阶力常数 IFC3），刻画一个声子分裂为两个、或两个声子合并为一个的**三声子散射**过程。本章以金刚石 `2×2×2` 超胞（16 原子）与 `6×6×6` 网格为主干，串通“IFC3 提取 → 对称/ASR 约束 → 散射率与寿命 → RTA 热导率”完整链路；同时如实保留 `run01` 超时、`run02` 检查点续算完成的过程，并明确标注尚未完成独立 `phono3py` 归一化交叉验证与收敛研究。

## 1. 功能用途

`anharmonic` 从有限位移力差分提取实空间三阶力常数 $\Phi^{(3)}$，结合谐声子本征对求解三声子散射线宽、声子寿命与晶格热导率张量。使用前先看清两条核心近似与边界：
- **RTA vs 迭代 BTE**：`bte_solver = "rta"`（弛豫时间近似）把所有散射通道都当作“直接拉回热平衡”的阻尼，忽略了保持晶体动量的正常散射（Normal）之间的模式耦合；对金刚石这类高导热材料，完整迭代 BTE（`"iterative"`）通常会给出明显更高的 $\kappa$。
- **验证现状诚实说明**：本地[算法说明](../../src/anharmonic/ALGORITHM_NOTES.md)明确指出，当前绝对线宽与热导率归一化尚未完成独立 `phono3py` 定量交叉验证。因此本章数值用来打通流程和理解物理机制，不能直接当作最终认证的热导率基准。

## 2. 算法原理

### 2.1 三阶力常数、RTA 热导率与寿命换算

省略原子与笛卡尔指标，三阶力常数定义为势能的三阶导数（力的二阶差分）：

$$
\Phi^{(3)}=\frac{\partial^3 E}{\partial u^3}=-\frac{\partial^2 F}{\partial u^2}
$$ (eq-ifc3)

在均匀波矢网格（共 $N_q$ 个点、原胞体积 $V$）上，弛豫时间近似（RTA）给出的晶格热导率张量为 [1, 2]：

$$
\kappa_{\alpha\beta}=\frac{1}{VN_q}\sum_{q\nu} C_{q\nu}v_{q\nu,\alpha}v_{q\nu,\beta}\tau_{q\nu}
$$ (eq-rta)

其中 $C_{q\nu}$ 是单模式热容、$v_{q\nu,\alpha}$ 是群速度分量。平坦光学支即使寿命很长，因为群速度小，对总热导率的贡献通常也远小于陡峭的声学支。注意 CANVAS 中线宽 $\Gamma$ 定义为普通频率的**半高半宽（HWHM，单位 THz）**，换算寿命时有一个极其关键的 $4\pi$ 因子：

$$
\tau_{\mathrm{ps}}=\frac{1}{4\pi\Gamma_{\mathrm{THz}}}
$$ (eq-lifetime)

如果与采用 FWHM 或角频率线宽定义的文献对比，必须先重新核对齐换算因子。

### 2.2 三声子守恒律、顶角插值与散射核

三声子散射同时受晶格动量守恒（允许相差倒格矢 $\mathbf G$，即 Umklapp 过程）和能量守恒约束：

$$
\mathbf q_1+\mathbf q_2-\mathbf q_3=\mathbf G
$$ (eq-momentum)

$$
\omega_1+\omega_2-\omega_3=0
$$ (eq-three-energy)

设 $\Phi^{(3)}_{i\alpha,j\beta,k\gamma}(R,S)$ 为锚点原胞与两个平移像构成的三阶力常数块。按全入射波矢约定（$\mathbf q_0+\mathbf q_1+\mathbf q_2=\mathbf G$），三声子散射顶角 $A_{012}$ 与正则化耦合核 $C_{012}$ 为：

$$
\begin{aligned}
A_{012}={}&
\sum_{ijk,\alpha\beta\gamma}\sum_{R,S}
\frac{\Phi^{(3)}_{i\alpha,j\beta,k\gamma}(R,S)}
{\sqrt{M_iM_jM_k}}\\
&\quad{}\times e_{0,i\alpha}e_{1,j\beta}e_{2,k\gamma}
\,e^{i(\mathbf q_1\cdot R+\mathbf q_2\cdot S)} .
\end{aligned}
$$ (eq-anharmonic-vertex)

$$
C_{012}=\frac{|A_{012}|^2}{\max(\nu_0\nu_1\nu_2,\nu_{\rm reg}^{\,3})}
$$ (eq-anharmonic-coupling)

当采用联合最短镜像插值（`ifc3_interpolation = "joint"`）时，每个三元块的平均相位由其联合镜像对集合 $\mathcal J$ 给出；若与 IFC3 超胞不相容，程序还会对三种锚点重排求平均后再取模平方，以恢复置换一致性：

$$
p_{\mathcal J}(\mathbf q_1,\mathbf q_2)
=\frac{1}{|\mathcal J|}
\sum_{(R,S)\in\mathcal J}e^{i(\mathbf q_1\cdot R+\mathbf q_2\cdot S)} .
$$ (eq-ifc3-joint-phase)

$$
\bar A_{012}=\frac13\sum_{l=0}^2\mathcal R_l A^{(l)} .
$$ (eq-ifc3-anchor-average)

汇总发射核 $K_{\rm em}$（权重 $n_1+n_2+1$）与带符号吸收核 $K_{\rm abs}$（权重 $n_1-n_2$），三声子本征线宽为：

$$
\Gamma_{3,0}=c_{\rm unit}\sum_{1,2}C_{012}
\big[(n_1+n_2+1)K_{\rm em}+2(n_1-n_2)K_{\rm abs}\big].
$$ (eq-anharmonic-rate-kernel)

在内部网格点数为 $Q_{\rm int}$，顶角使用 eV、Å、amu，频率与展宽核分别使用 THz、THz⁻¹ 的约定下，单位换算前因子为：

$$
c_{\rm unit}=
\frac{\pi\hbar}{16 Q_{\rm int}}\,
\frac{u_{\rm eV}^{\,2}}
{u_{\rm \mathring A}^{\,6}u_{\rm amu}^{\,3}
 (2\pi\,10^{12})^{5}} .
$$ (eq-threephonon-prefactor)

总半高半宽叠加各启用散射通道（未启用通道为零），再经式 {eq}`eq-lifetime` 变为寿命：

$$
\Gamma=\Gamma_3+\Gamma_{\rm iso}+\sum_c\Gamma_{4,c}+\Gamma_{\rm bdy}
$$ (eq-anharmonic-width-sum)

## 3. 操作步骤

### 3.1 输入文件与关键参数速查

进入算例目录（含[同例 JSON](../../examples/anharmonic_diamond/manual/task.json)、[同例 INI](../../examples/anharmonic_diamond/manual/task.in)和[初始结构](../../examples/anharmonic_diamond/manual/initial.POSCAR)），先做预检：

```bash
cd examples/anharmonic_diamond/manual
canvas task.in --validate-only
```

关键参数与 `src/anharmonic/schema.py` 默认值对照如下：

```{tabularcolumns} \X{22}{100}\X{14}{100}\X{26}{100}\X{38}{100}
```

| 参数 | 本例取值 | schema 默认值 / 可选值 | 含义与常见误区 |
| --- | --- | --- | --- |
| `supercell_matrix` | `[2, 2, 2]` | `[2, 2, 2]` | IFC3 位移超胞（金刚石 16 原子），研究时需继续扩胞 |
| `pair_cutoff` | `2.0` | `4.5` Å | 候选三元位移图截断，**不等同于**势模型物理截断半径 |
| `triplet_cutoff` | 默认 | `None` | 可选三体截断半径 |
| `disp_step` | `0.01` | `0.03` Å | 三阶差分步长，噪声敏感度高于二阶差分 |
| `asr_mode` | `"iterative"` | `"iterative"`（`iterative` / `simple` / `none`） | 迭代投影施加平移与置换约束 |
| `ifc2_supercell` | `[2, 2, 2]` | `None` | 谐 IFC2 超胞可独立设得比 IFC3 更大 |
| `qpoint_mesh` | `[6, 6, 6]` | `[10, 10, 10]` | 三声子相空间积分网格，收敛代价最高 |
| `smearing_width` | `0.15` | `0.1` THz | 能量守恒展宽，需与 `qpoint_mesh` 联动测试 |
| `freq_cutoff_thz` | `0.1` | `0.05` THz | 低频截断阈值，明显影响高导热材料 $\kappa$ |
| `bte_solver` | 默认 | `"rta"`（`rta` / `iterative`） | 弛豫时间近似 vs 迭代玻尔兹曼方程 |

下面四节完整展示一级主干任务的四种等价入口。导出模板可运行 `canvas --template anharmonic --format json --output template.json`。

<!-- primary-four:start -->

### 3.2 INI 调用

下载[完整 INI](../../examples/anharmonic_diamond/manual/task.in)后按原样保存（长参数保持在同一物理行），然后执行：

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

canvas --task anharmonic \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=3 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--potential.dataset-type="omat_pbe"' \
  '--anharmonic.supercell-matrix=[2,2,2]' \
  --anharmonic.pair-cutoff=2.0 \
  --anharmonic.disp-step=0.01 \
  --anharmonic.sparse-threshold=1e-06 \
  '--anharmonic.asr-mode="iterative"' \
  --anharmonic.asr-iters=15 \
  --anharmonic.asr-tol=1e-06 \
  --anharmonic.calculate-scattering=true \
  '--anharmonic.ifc2-supercell=[2,2,2]' \
  --anharmonic.ifc2-disp=0.01 \
  '--anharmonic.qpoint-mesh=[6,6,6]' \
  '--anharmonic.temperatures=[300.0,600.0,1000.0]' \
  --anharmonic.reference-temperature=300.0 \
  --anharmonic.smearing-width=0.15 \
  --anharmonic.freq-cutoff-thz=0.1 \
  '--anharmonic.output-prefix="calculation"' \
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
    "task_type": "anharmonic",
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
  "anharmonic": {
    "supercell_matrix": [2, 2, 2],
    "pair_cutoff": 2.0,
    "disp_step": 0.01,
    "sparse_threshold": 1e-06,
    "asr_mode": "iterative",
    "asr_iters": 15,
    "asr_tol": 1e-06,
    "calculate_scattering": true,
    "ifc2_supercell": [2, 2, 2],
    "ifc2_disp": 0.01,
    "qpoint_mesh": [6, 6, 6],
    "temperatures": [300.0, 600.0, 1000.0],
    "reference_temperature": 300.0,
    "smearing_width": 0.15,
    "freq_cutoff_thz": 0.1,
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
    'anharmonic',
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
    anharmonic={'supercell_matrix': [2, 2, 2],
     'pair_cutoff': 2.0,
     'disp_step': 0.01,
     'sparse_threshold': 1e-06,
     'asr_mode': 'iterative',
     'asr_iters': 15,
     'asr_tol': 1e-06,
     'calculate_scattering': True,
     'ifc2_supercell': [2, 2, 2],
     'ifc2_disp': 0.01,
     'qpoint_mesh': [6, 6, 6],
     'temperatures': [300.0, 600.0, 1000.0],
     'reference_temperature': 300.0,
     'smearing_width': 0.15,
     'freq_cutoff_thz': 0.1,
     'output_prefix': 'calculation'},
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
| `calculation_report.txt` | IFC3 张量维度、ASR 投影前后残差、平均相空间、300.00 K 线宽/寿命与 $\kappa$ 张量 | 第 1 个打开 |
| `calculation_scattering.dat` | 逐模式频率、群速度、热容、线宽与寿命 | 查异常长寿命模式 |
| `calculation_force_constants_3rd.npz` | 保存的三阶力常数二进制文件 | 续算/重绘复用 |
| `calculation_prerelax_relax_report.txt` | 预弛豫收敛摘要 | 确认零残余力起步 |

以下摘录归档 `run02` 的 `calculation_report.txt` 核心段落（保留原精度）：

```text
  Tensor Dimensions           : (2, 3, 16, 3, 16, 3)
  Max |Phi_ijk| Element       :     103.071278 eV/Å³
  ASR Drift (Pre-Projection)  :   2.436363e+00 eV/Å³
  ASR Drift (Post-Projection) :   5.259270e-07 eV/Å³
  Mean Linewidth (  300 K)    :       0.003766 THz
  Median Lifetime (  300 K)   :        27.7131 ps
    Temp (K)   |    kappa_xx    |    kappa_yy    |    kappa_zz    |  kappa_iso (W/mK)
         300.0 |      4056.6201 |      4112.3048 |      4072.6476 |          4080.5242
         600.0 |      1515.5955 |      1536.9400 |      1527.2705 |          1526.6020
        1000.0 |       900.0746 |       912.7356 |       907.6845 |           906.8316
```

## 5. 结果分析

做三步快速人工体检：
1. **核对各向同性平均与立方对称性**：300.00 K 下三个对角分量均在 `4056.62–4112.30 W/(m·K)`，算术平均 `(4056.62 + 4112.30 + 4072.65)/3 = 4080.52 W/(m·K)`，吻合报告值；三个分量约 `1.36%` 的微小差异来源于粗网格离散性。
2. **用式 {eq}`eq-lifetime` 校验线宽与寿命量级**：把 300.00 K 平均线宽 `3.77e-3 THz` 代入得 `1/(4π × 0.003766) ≈ 21.13 ps`，与中位寿命 `27.71 ps` 同量级（偏斜分布使中位数高于均值倒数）。
3. **正视 ASR 小残差不等于 $\kappa$ 收敛**：尽管投影后 ASR 残差压到了 `5.26e-7 eV/Å³`，当前 300.00 K 热导率仍明显高于实验天然丰度与同位素富集样品（见下方实验比较表）。

检查计划保存在 [reference.json](../../examples/anharmonic_diamond/reference.json)。

<!-- tutorial-results:start -->
### 归档计算结果（run02：继承检查点后完成）

使用 `mace-mh-1.model` 的 `omat_pbe` head，三阶力常数超胞为 2×2×2，
位移幅度 0.01 Å、候选对截断 2.00 Å。run01 在 900.00 秒时限内未完成；run02
读取并继承其中 60 个已保存的位移块，完成剩余 IFC3、二阶力常数和散射计算。
日志最后打印的进度与已保存块数不同，不能将它们视为同一计数。

```{tabularcolumns} \X{38}{100}\X{62}{100}
```

| 温度（K） | 本次 RTA 各向平均热导率（W/(m·K)） |
| ---: | ---: |
| 300 | 4080.52 |
| 600 | 1526.60 |
| 1000 | 906.83 |

三阶 ASR 投影前后最大残差分别为 2.44 和 `5.26e-7` eV/Å³；
后者满足本例设定的 `1e-6` eV/Å³ 阈值。平均三声子运动学相空间为
0.26 THz⁻¹。所列热导率随温度升高而下降，但当前仅使用 6×6×6 q 网格、
有限超胞及指定展宽，**尚未完成网格、超胞、截断和展宽收敛**。

项目的[算法说明](../../src/anharmonic/ALGORITHM_NOTES.md)明确指出：绝对线宽和
热导率归一化尚未与独立 `phono3py` 计算完成交叉验证。因此这些数值和曲线只能
用于理解计算流程，不应直接当作已经验证的金刚石研究结论。
ASR 小残差或数值随温度合理变化都不能替代独立对照。

IFC3 二进制数据 (本地归档 `benchmark/tutorial_runs/anharmonic_diamond/run02/calculation/calculation_force_constants_3rd.npz`) ·
散射数据 (本地归档 `benchmark/tutorial_runs/anharmonic_diamond/run02/calculation/calculation_scattering.dat`) ·
报告 (本地归档 `benchmark/tutorial_runs/anharmonic_diamond/run02/calculation/calculation_report.txt`) ·
第一次超时日志 (本地归档 `benchmark/tutorial_runs/logs/anharmonic_diamond_run01.log`) ·
续算日志 (本地归档 `benchmark/tutorial_runs/logs/anharmonic_diamond_run02.log`) ·
续算输入 (本地归档 `benchmark/tutorial_runs/configs/anharmonic_diamond/resume.json`) ·
运行哈希 (本地归档 `manual/_static/results/anharmonic_diamond/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/anharmonic_diamond/task.json`) · [绘图设置](../../examples/anharmonic_diamond/manual/plot.in)。

<!-- experimental-comparison:start -->
### 与实测金刚石热导率比较

[Olson 等，Physical Review B 47, 14850 (1993)](https://doi.org/10.1103/PhysRevB.47.14850)
测量了天然和合成单晶。以下实验值采用
[NIST SCD Z00554 表格](https://srdata.nist.gov/CeramicDataPortal/Scd/Z00554)
收录数据（访问日期 2026-10-28）；该数据库的数值由原文图 4、5 数字化得到。

```{tabularcolumns} \X{18}{100}\X{24}{100}\X{34}{100}\X{24}{100}
```

| 温度（K） | 本次计算 | 天然丰度/天然 IIa 实验 | 相对偏差 |
| ---: | ---: | ---: | ---: |
| 300 | 4080.52 | 2200 | 85.48% |
| 600 | 1526.60 | 1000 | 52.66% |
| 1000 | 906.83 | 510 | 77.81% |

热导率单位均为 W/(m·K)，偏差定义为：

$$
\delta_\kappa=\left(\frac{\kappa_{\mathrm{calc}}}{\kappa_{\mathrm{exp}}}-1\right)\times100\%
$$ (eq-kappa-error)

300.00 K 天然丰度样品含 1.10% 的碳-13；600.00 K 与 1000.00 K 标记为天然 IIa。300.00 K、碳-13 为 0.07% 的富集样品另有 `3200.00` 和 `3300.00 W/(m·K)` 两个表列点（非误差上下限）。本次 300.00 K 结果高于天然丰度记录约 `85.48%`，也高于富集记录约 `23.65%–27.52%`；三温度点比值并不恒定，不可用单一缩放因子修正。

**建议排查顺序**：先用同一套 IFC2/IFC3 与独立实现核对模式频率、群速度、线宽及 $\kappa$；再分别扫描超胞/截断、位移、q 网格和展宽；最后按目标样品开启 `isotope_scattering` 或 `boundary_mfp_nm` 做同条件对比。

实验数据与条件 JSON (外部参考 `manual/references/diamond_thermal_conductivity.json`) ·
可重复生成脚本 (外部参考 `manual/tools/publish_experimental_comparisons.py`)
<!-- experimental-comparison:end -->

<!-- structure-results:start -->
### 结构结果与关键几何参数

```{tabularcolumns} \X{34}{100}\X{28}{100}\X{38}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 力常数或应变计算参考结构 | C2；2 原子 | a,b,c = 2.51, 2.51, 2.51 Å |
| 晶胞夹角 α,β,γ | 度 | 60.00, 60.00, 60.00 |
| 体积 / 最短原子间距（MIC） | 11.20 Å³ | 1.54 Å |

下载力常数或应变计算参考结构坐标 (本地归档 `manual/_static/results/structures/anharmonic_diamond_01.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/anharmonic_diamond/run02/calculation/relaxed.vasp`)

表格为原始胞；结构图仅为显示重复 2×2×2，不代表新的位移超胞计算。

<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 常见问题与收敛检查

### 6.1 典型报错与异常排查

1. **三阶计算在中途超时丢失进度**
   - *原因*：IFC3 位移数远超二阶声子，默认时限容易截断。
   - *改法*：保留 `checkpoint.json` 与 `checkpoint_interval = 20`，续算时设 `resume_calc = true` 并核对相对路径。
2. **只增大 `qpoint_mesh` 后 $\kappa$ 突然暴涨或剧烈震荡**
   - *原因*：未同步调小 `smearing_width`，或低频截断 `freq_cutoff_thz` 吞掉了主导热输运的长寿命声学模。
   - *改法*：将 `qpoint_mesh` 与 `smearing_width` 联动扫描，同时记录 `freq_cutoff_thz` 敏感度。
3. **误以为 `ASR Drift` 极小就代表 IFC3 准确**
   - *原因*：`pair_cutoff = 2.00 Å` 只覆盖最近邻，ASR 只能强行保证平移守恒，无法补回缺失的次近邻力常数。
   - *改法*：同步扩大 `supercell_matrix` 与 `pair_cutoff`/`triplet_cutoff`。
4. **忽略 `isotope_scattering` 直接对比天然金刚石**
   - *原因*：天然金刚石含 1.10% $^{13}\mathrm{C}$，在室温下同位素质量无序散射已相当显著。
   - *改法*：与天然样品对比时显式开启 `isotope_scattering = true`，与富集样品分开制表。

### 6.2 收敛性检查表

```{tabularcolumns} \X{18}{100}\X{34}{100}\X{48}{100}
```

| 检查维度 | 可执行的比较思路 | 重点观察量 |
| --- | --- | --- |
| 空间范围 | 同步扩大 `supercell_matrix` 与 `pair_cutoff`/`triplet_cutoff` | IFC3 范数、低频散射率与 $\kappa$ |
| 差分步长 | `0.005` → `0.01` → `0.02` Å | 三阶张量噪声与代表模式线宽 |
| 积分网格与展宽 | `6³` → `8³` → `10³` 并扫 `smearing_width` | $\kappa$ 张量各向异性与低频寿命尾部 |

### 源码与回归案例

- [参数 schema](../../src/anharmonic/schema.py)
- [计算 engine](../../src/anharmonic/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/anharmonic.py`)
- [IFC3 算法说明](../../src/anharmonic/ALGORITHM_NOTES.md)

<!-- tutorial-calls:start 0:examples/calculation_modes/anharmonic_rta/task.json -->

## 附例：FCC Ar 三声子散射与平均自由程（精简对照）

在均匀网格下，每个模式对热导率的贡献同时取决于热容、群速度与寿命；沿方向 $a$ 的声子平均自由程为：

$$
\Lambda_{\lambda a}=|v_{\lambda a}|\tau_\lambda
$$ (eq-mean-path)

本附例用轻量 LJ FCC Ar（`supercell_matrix = [2, 2, 2]`、`ifc2_supercell = [3, 3, 3]`、`qpoint_mesh = [3, 3, 3]`）演示独立设置谐/非谐超胞的写法。完整 JSON/CLI/API 结构同第 3 节，自动化调用读取 [task.json](../../examples/calculation_modes/anharmonic_rta/task.json) 或用 `canvas --template anharmonic --format json` 配合 `--validate-only`。进入目录保存 `tutorial.in` 后执行 `canvas --run tutorial.in --result-file receipt.json`：

```bash
cd examples/calculation_modes/anharmonic_rta
```

```ini
[SYSTEM]
task_type = 'anharmonic'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false
output_prefix = 'result'

[POTENTIAL]
potential_type = 'lj'
lj_epsilon = 0.01032
lj_sigma = 3.405
lj_cutoff = 5.5

[ANHARMONIC]
auto_relax = false
supercell_matrix = [2, 2, 2]
ifc2_supercell = [3, 3, 3]
pair_cutoff = 4.1
triplet_cutoff = 4.1
calculate_scattering = true
qpoint_mesh = [3, 3, 3]
temperatures = [20.0, 35.0]
reference_temperature = 35.0
```

核对结果时先确认模式贡献之和能精确重建汇总 $\kappa$，并留心平坦分支寿命长却贡献小的典型特征。

<!-- tutorial-calls:end -->

## 7. 本章思考与上机练习题

1. **手算核对线宽—寿命转换与 `kappa_iso`**\
   从 calculation_report.txt (本地归档 `benchmark/tutorial_runs/anharmonic_diamond/run02/calculation/calculation_report.txt`) 读取 300.00 K 的 `Mean Linewidth` 与三个对角 `kappa` 分量，分别验证 `tau = 1/(4πΓ)` 和 `kappa_iso` 的算术平均值。

   *验收思路*：`kappa_iso = 4080.52 W/(m·K)`；`1/(4π × 0.003766) ≈ 21.13 ps`，解释为何与中位寿命 `27.71 ps` 存在合理偏斜差异。

2. **区分“ASR 残差小”与“截断范围完整”**\
   为什么本例投影后 ASR 残差已低至 `5.26e-7 eV/Å³`，却仍然不能据此宣称 `pair_cutoff = 2.00 Å` 和 `2×2×2` 超胞已经收敛？

   *验收思路*：ASR 投影只是数学上消除了刚体平移违背，不能凭空恢复被截断掉的长程三体相互作用。

3. **比较 `rta` 与 `iterative` BTE 的物理差异**\
   说明对于室温高纯金刚石（几乎没有杂质与晶界散射），为什么 `bte_solver = "rta"` 通常低于 `"iterative"` 解？

   *验收思路*：金刚石声子散射中保持晶体动量的 Normal 过程占相当比例，RTA 把 Normal 过程误计为纯热阻，而迭代 BTE 保留了模式间动量耦合。

4. **天然金刚石 vs $^{13}\mathrm{C}$ 富集样品对照**\
   利用本章实验比较表，计算 300.00 K 计算值相对天然丰度样品（`2200`）与富集样品（`3200`/`3300`）的偏差，并说明为什么不能用一个统一比例因子修正 300–1000.00 K 的三个点。

   *验收思路*：相对偏差依次约 `85.48%` vs `23.65%–27.52%`；且 300/600/1000.00 K 偏差百分比分别为 `85.48%`/`52.66%`/`77.81%`，并非恒定倍数。

5. **设计一次最小成本的 `qpoint_mesh` 收敛实验**\
   在 FCC Ar 附例（`examples/calculation_modes/anharmonic_rta/`）的副本中，把 `qpoint_mesh` 从 `[3, 3, 3]` 加密到 `[5, 5, 5]`（其余不变），对比 35.00 K 下的 $\kappa$ 与计算耗时。

   *验收思路*：记录网格翻倍带来的相空间通道增密、各向异性收敛以及耗时增长标度。

6. **识别 `checkpoint` 续算的正确用法**\
   结合 `run01` 超时与 `run02` 续算成功的日志，说明续算时绝不能随意改动哪三类输入参数。

   *验收思路*：至少指出结构/超胞矩阵、势函数模型/head 以及位移步长/截断半径必须保持与 `run01` 一致。

## 参考文献

1. W. Li, J. Carrete, N. A. Katcho, and N. Mingo, *ShengBTE: A solver of the Boltzmann transport equation for phonons*, Comput. Phys. Commun. **185**, 1747–1758 (2014).
2. A. Togo, L. Chaput, and I. Tanaka, *Distributions of phonon lifetimes in Brillouin zones*, Phys. Rev. B **91**, 094306 (2015).
3. A. Ward, D. A. Broido, D. A. Stewart, and G. Deinzer, *Ab initio theory of the lattice thermal conductivity in diamond*, Phys. Rev. B **80**, 125203 (2009).
