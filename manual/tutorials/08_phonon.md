# 08 · Si 声子色散、DOS 与 Γ 点拉曼参考

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`phonon` · 算例：`examples/phonon_Si` · 编辑日期：2026-12-25**

晶体的弹性常数（第 03 章）只检验了长波极限（$\mathbf q \to 0$）下的均匀形变；如果晶胞内部原子要错动起来、或者某个布里渊区边界波矢出现了软模失稳，就必须靠声子谱来把关。声子色散沿高对称路径辨认各支振动与虚频，声子态密度（DOS）在均匀网格上统计频率分布并通往振动自由能与热容，而 Γ 点光学模还可以直接对接实验拉曼峰。本章以两原子 Si 原胞的有限位移（FD）计算为主干示范，另附带一个直接读取归档 `FORCE_CONSTANTS` 文件的精简对照算例。

## 1. 功能用途

启动 `phonon` 前先理清两条基本决策：**求解路线**（零温 FD vs 有限温 TDEP）和**采样对象**（高对称色散路径 vs 均匀积分网格）：

```{tabularcolumns} \X{26}{100}\X{24}{100}\X{50}{100}
```

| 物理问题 / 场景 | 推荐设置 | 关键边界与提醒 |
| --- | --- | --- |
| 零温谐声子色散、虚频筛查、Γ 拉曼参考 | `phonon_method = "fd"`，`supercell_matrix` 扩胞 | 位移前晶胞必须严格弛豫；`qpath_spacing` 只影响画图密度 |
| DOS、振动熵、热容、原子均方位移（ADP） | `calculate_dos = true`，均匀 `qpoint_mesh` + `tetrahedron` | 增加高对称路径点数**不会**提高 DOS 积分精度 |
| 有限温强非谐有效谐力常数 | `phonon_method = "tdep"`，`tdep_mode = "stochastic"`/`"md"` | 有限温有效频率不同于零温 FD，不可混同对比 |
| 已有外部/归档力常数文件快速重算谱 | 指定 `input_fc_file` 与 `ifc_supercell_file` | 见本章末尾精简附例，无需重跑有限位移力计算 |

同时明确边界：**声学和规则（ASR）只修正刚性平移产生的微小残余力**，它不能弥补过小的超胞截断，更不能掩盖未弛豫结构引起的真实虚频。

### 1.1 选择力常数的求导方法

在零温声子任务中，`phonon_method = "fd"` 保留原有的静态声子入口。
用同一小节的 `derivative_method` 选择力常数的求法。旧输入无需修改。

```ini
[phonon]
phonon_method = "fd"
derivative_method = "auto"
```

| 取值 | 何时使用 | 实际行为 |
| --- | --- | --- |
| `finite_difference`（默认） | 复现已有计算、比较位移步长 | 沿用有限位移与已有差分格式 |
| `autodiff` | 明确要求从能量计算图求导 | 不支持时报告错误，求导失败也不会换算法 |
| `auto` | 同一输入需要适配多个势函数 | 预检通过时使用自动微分，否则沿用原流程 |

对于支持自动微分的双精度 MACE 和 LJ 势，`displacement_symmetry = true`
允许程序从少数方向的 Hessian 向量积重建 FC2。例如，金刚石结构 Si 的
2 原子原胞有 6 个笛卡尔方向，在保持立方对称性的 $2 \times 2 \times 2$
采样超胞中只需求 1 个独立方向。对称性不足时保留全部方向。将该参数设为
`false` 可直接计算全部原胞行，作为对照。两种方法通常都只需要一次模型
前向计算，节省的时间主要来自反向求导。可从日志的 `Hessian symmetry`
或 `Hessian auto` 查看实际方案。

`auto` 优先保持导数精度。即使单步长有限差分耗时更短，也不会据此切换到差分。
QHA 和反折叠在提取 FC2 时沿用同一规则，但默认关闭对称约简。
性能与精度对照 (本地归档 `benchmark/ad-perf-20261229-1722/REPORT.md`)给出了各体系的计时和误差。

`finite_disp` 控制位移量，单位为 Å。自动微分直接求取
$K_{i\alpha,j\beta}=-\partial F_{i\alpha}/\partial u_{j\beta}$，
不使用该步长。超胞尺寸、邻居截断和声学和规则仍会影响结果。
TDEP 拟合与导入力常数各有独立的数据来源，不能用瞬时 Hessian 代替。

[Ar 小算例](../../examples/phonon_Ar/README.md) 只需一个原胞原子和 8 个超胞原子。
在各自的副本中执行 `canvas task.in`、`canvas --run task.json` 或 `python run.py`。
查看 `ar_phonon_band.dat`，Γ 点之后的第一个点为
$(1/28,0,0)$，三支频率依次为 1.430562、1.430562 和 3.117081 THz。
这里用简化的 LJ 参数检验数值流程，频率不用于对照真实氩的实验谱。

## 2. 算法原理

### 2.1 有限位移 IFC2、Wigner–Seitz 动力学矩阵与 ASR

在平衡超胞中对第 $j$ 个原子的 $\beta$ 方向分别施加 $\pm\delta$（`finite_disp`）的微小位移，中心差分给出二阶力常数（单位 eV/Å²）[1, 2]：

$$
\Phi_{i\alpha,j\beta}\simeq-\frac{F_{i\alpha}(+\delta)-F_{i\alpha}(-\delta)}{2\delta}
$$ (eq-ifc2)

按原胞原子质量加权并对最短 Wigner–Seitz 镜像平均相位作傅里叶变换，得到动力学矩阵（单位 eV/(amu Å²)；若启用 Wang 非解析修正 [3] 则额外加入长程偶极项，组装后检验非 Hermitian 残差并取 Hermitian 部分）：

$$
D_{i\alpha,j\beta}(\mathbf q)=\frac{1}{\sqrt{M_iM_j}}\sum_{s\mapsto j}\Phi_{0i\alpha,s\beta}\,\overline p_{is}(\mathbf q)
$$ (eq-dynamical)

$$
\overline p_{is}(\mathbf q)=\frac{1}{|\mathcal W_{is}|}
\sum_{\mathbf R\in\mathcal W_{is}}e^{i\mathbf q\cdot\mathbf R}
$$ (eq-phonon-ws-phase)

其中 $\mathcal W_{is}$ 为力常数块所有等距最短镜像对应的 Bravais 平移集合。求解本征方程得到频率平方与偏振矢量：

$$
D(\mathbf q)e_{\mathbf q\nu}=\omega_{\mathbf q\nu}^2 e_{\mathbf q\nu}
$$ (eq-phonon)

若 $\omega^2 < 0$，表示模式沿该方向失稳，输出按惯例以负频率标记虚频。在精确的 Γ 点（$\mathbf q=0$），令 $T$ 为质量加权的三个刚体平移列矩阵：

$$
T_{i\alpha,b}=\sqrt{\frac{M_i}{\sum_jM_j}}\delta_{\alpha b}
$$ (eq-phonon-rigid)

仅当 IFC2 已施加 ASR 且平移残差处于装配舍入误差预算内时（$A_{\rm asm}$ 为抵消前绝对和尺度，$n_{\rm term}$ 为超胞原子数，$n_D$ 为矩阵维数），程序才在正交补空间 $Q$ 上约化求解内部模式并回填三个零模，绝不会把真正的内部软模误置为零：

$$
\max_{i,b}|(DT)_{ib}|\le
8\epsilon_{\rm mach}(n_{\rm term}+n_D)A_{\rm asm}
$$ (eq-phonon-rigid-tol)

$$
(Q^\dagger DQ)y=\lambda y,\qquad e=Qy
$$ (eq-phonon-gamma-reduced)

刚性平移不产生净恢复力，对应声学和规则（ASR）：

$$
\sum_{\mathbf R,j}\Phi_{0i\alpha,\mathbf Rj\beta}=0
$$ (eq-asr)

### 2.2 态密度归一化与不可约表示分解

含 $n$ 个原子的原胞共有 $3n$ 条声子支，因此完整声子态密度积分严格等于 $3n$（对两原子 Si 为 `6`）：

$$
g(\nu)=\sum_{\mathbf q,s}w_{\mathbf q}\delta(\nu-\nu_{\mathbf q s})
$$ (eq-dos)

$$
\int g(\nu)\,d\nu=3n,\qquad\sum_{\mathbf q}w_{\mathbf q}=1
$$ (eq-dos-count)

判别模式的对称性标签时，只有把分数波矢映回自身（差一个整数倒格矢）的空间群操作 $g=(R|t)$ 才属于该波矢的小群：

$$
\mathbf q R^{-1}-\mathbf q\in\mathbb Z^3
$$ (eq-little-group)

设同元素原子映射为 $p(i)$、整数胞移为 $L_i$：

$$
Rf_i+t=f_{p(i)}+L_i
$$ (eq-phonon-atom-map)

在 Bravais 相位约定下，操作矩阵的非零块（$\mathbf q'_f=\mathbf q_f R^{-1}$）与简并子空间字符 $\chi(g)$ 为：

$$
(D_g)_{p(i),i}=R_{\rm cart}\,e^{-2\pi i\mathbf q'_f\cdot L_i}
$$ (eq-phonon-bloch-op)

$$
\chi(g)=\operatorname{tr}(U^\dagger D_g U)
$$ (eq-mode-character)

注意子空间内任意换基不改变迹，单独挑简并组中某一列的对角元则会随本征矢选取而变。对于存在非平凡滑移/螺旋平移的布里渊区边界有限波矢，点群代表乘积与 Seitz 乘积之间相差整数胞移 $\Delta L(g,h)$，由此带来扭曲乘法因子 $\omega(g,h)$：

$$
\Delta L(g,h)=t_g+R_gt_h-t_{gh}
$$ (eq-phonon-seitz-difference)

$$
\omega(g,h)=\exp[-2\pi i\,\mathbf q_f\cdot\Delta L(g,h)]
$$ (eq-phonon-factor)

$$
D_gD_h=\omega(g,h)D_{gh}
$$ (eq-phonon-twisted-product)

程序据此按小表示字符 $\chi_\mu$ 在小群 $\mathcal G_q$ 上计算不可约表示重数 $m_\mu$，同时监控子空间泄漏残差 $\ell$；唯有重数接近非负整数、总维数吻合且泄漏极小时才输出确定标签，否则保留未识别状态而非猜测：

$$
m_\mu=\frac{1}{|\mathcal G_q|}\sum_{g\in\mathcal G_q}\chi_\mu(g)^*\chi(g)
$$ (eq-phonon-irrep-count)

$$
\ell=\max_g\frac{\|D_gU-U(U^\dagger D_gU)\|_F}{\sqrt{\dim U}}
$$ (eq-phonon-irrep-leak)

谐声子矩阵与热力学定义亦可对照 [Phonopy formulations](https://phonopy.github.io/phonopy/formulation.html)。

## 3. 操作步骤

### 3.1 输入文件与关键参数速查

本例直接使用 `run01` 预先优化好的两原子 Si 原胞（[relaxed.vasp](../../examples/phonon_Si/manual/initial.POSCAR)），因此显式设 `auto_relax = false` 避免重复优化。先预检再运行：

```bash
cd examples/phonon_Si/manual
canvas task.in --validate-only
```

关键参数与 `src/phonon/schema.py` 默认值对照如下：

```{tabularcolumns} \X{22}{100}\X{14}{100}\X{26}{100}\X{38}{100}
```

| 参数 | 本例取值 | schema 默认值 / 可选值 | 含义与常见误区 |
| --- | --- | --- | --- |
| `phonon_method` | 默认 | `"fd"`（`fd` / `tdep`） | 零温有限位移 vs 有限温有效力常数 |
| `supercell_matrix` | `[3, 3, 3]` | `[4, 4, 4]` | 控制实空间 IFC 截断范围，**不是** q 点网格 |
| `finite_disp` | `0.01` | `0.01` Å | 位移过小易受噪声干扰，过大混入非谐高阶项 |
| `asr_type` | `"simple"` | `"simple"`（`none` / `simple` / `iterative` / `reciprocal` / `stress_free`） | `"none"` 是字符串而非 JSON `null` |
| `qpoint_mesh` | `[16, 16, 16]` | `[20, 20, 20]` | DOS 与热力学积分均匀网格，需独立收敛 |
| `smearing_method` | `"tetrahedron"` | `"tetrahedron"`（`tetrahedron` / `blochl` / `ltm` / `gaussian` / `lorentzian`） | 晶体静态 DOS 推荐线性四面体法 |
| `qpath_spacing` | `0.02` | `0.02` | 色散路径画图采样密度，不提高 IFC 精度 |
| `hermitian_tol` | `0.05` | `0.005` | 非 Hermitian 诊断容差，切勿放大以掩盖误差 |
| `auto_relax` | `false` | `true` | 已有严格前置优化时设为 `false` |
| `calculate_velocity` | `false` | `false` | 热导率或声速分析时开启 |

下面四节完整展示一级主干任务的四种等价入口。导出空白模板可执行 `canvas --template phonon --format json --output template.json`。

<!-- primary-four:start -->

### 3.2 INI 调用

```ini
[SYSTEM]
task_type = 'phonon'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false

[POTENTIAL]
potential_type = 'mace'
potential_file = '../../../models/mace-mh-1.model'
dataset_type = 'omat_pbe'
compute_device = 'cpu'
tensor_dtype = 'float64'

[PHONON]
supercell_matrix = [3, 3, 3]
finite_disp = 0.01
asr_type = 'simple'
qpoint_mesh = [16, 16, 16]
smearing_method = 'tetrahedron'
auto_relax = false
hermitian_tol = 0.05
qpath_spacing = 0.02
calculate_velocity = false
output_prefix = 'phonon'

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

canvas --task phonon \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=3 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.dataset-type="omat_pbe"' \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--phonon.supercell-matrix=[3,3,3]' \
  --phonon.finite-disp=0.01 \
  '--phonon.asr-type="simple"' \
  '--phonon.qpoint-mesh=[16,16,16]' \
  '--phonon.smearing-method="tetrahedron"' \
  --phonon.auto-relax=false \
  --phonon.hermitian_tol=0.05 \
  --phonon.qpath-spacing=0.02 \
  --phonon.calculate-velocity=false \
  '--phonon.output-prefix="phonon"' \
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
    "task_type": "phonon",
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
  "phonon": {
    "supercell_matrix": [3, 3, 3],
    "finite_disp": 0.01,
    "asr_type": "simple",
    "qpoint_mesh": [16, 16, 16],
    "smearing_method": "tetrahedron",
    "auto_relax": false,
    "hermitian_tol": 0.05,
    "qpath_spacing": 0.02,
    "calculate_velocity": false,
    "output_prefix": "phonon"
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
    'phonon',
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
    phonon={'supercell_matrix': [3, 3, 3],
     'finite_disp': 0.01,
     'asr_type': 'simple',
     'qpoint_mesh': [16, 16, 16],
     'smearing_method': 'tetrahedron',
     'auto_relax': False,
     'hermitian_tol': 0.05,
     'qpath_spacing': 0.02,
     'calculate_velocity': False,
     'output_prefix': 'phonon'},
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
| `phonon_phonon_modes.txt` | Γ 及高对称点频率（THz / cm⁻¹ / meV）、原子权重与偏振相位 | 第 1 个查零模与简并 |
| `phonon_phonon_band.dat` | 高对称路径声子色散（含 1 行 `NaN` 用于断开不连续路径段） | 检查虚频与连续性 |
| `phonon_phonon_dos.dat` | 6 列数据：`nu(THz)`、`wavenumber(cm-1)`、`energy(meV)`、`Total_DOS`、`PDOS_Si_1`、`PDOS_Si_2` | 核对总积分 `3n = 6` |
| `phonon_phonon_modes_irreps.txt` | 小群不可约表示分解标签 | 排查 `N/A` 标签原因 |
| `phonon_force_constants.txt` | 实空间二阶力常数矩阵 IFC2 | 供下游 `unfolding`/`anharmonic` 复用 |

以下摘录归档 `run01` 的 `phonon_phonon_dos.dat` 前几行（保留原精度）：

```text
#          nu(THz) wavenumber(cm-1)      energy(meV)        Total_DOS        PDOS_Si_1        PDOS_Si_2
  0.00000000e+00   0.00000000e+00   0.00000000e+00   0.00000000e+00   0.00000000e+00   0.00000000e+00
  2.75621485e-02   9.19374314e-01   1.13987887e-01   4.74957287e-06   2.37478643e-06   2.37478643e-06
  5.51242971e-02   1.83874863e+00   2.27975775e-01   1.89983020e-05   9.49915101e-06   9.49915101e-06
```

注意到低频区满足三维德拜标度 $g(\nu) \propto \nu^2$（频率翻倍 `0.0276 → 0.0551 THz`，DOS 正好增大 4 倍：`4.75e-6 → 1.90e-5`），且两个等效 Si 原子的 PDOS 严格各占一半！

## 5. 结果分析

按四步快速完成 Si 声子谱体检：
1. **频率单位换算心算**：Γ 点三重简并光学模为 `15.29 THz`，乘以 `33.36 cm⁻¹/THz` 得 **`509.91 cm⁻¹`**，与报告表完全一致；相对 300.00 K 拉曼实验 `520.20±0.50 cm⁻¹` 低 `10.29 cm⁻¹`（`-1.98%`）。
2. **模式数守恒与对称性**：两原子原胞总支数 `3n = 6`，DOS 积分正好 `6.00`；Γ 声学三重简并（`T1u`）频率在数值精度内归零，光学三重简并（`T2g`）为拉曼活性模；全路径小于 `-0.05 THz` 的模式数为 `0`。
3. **内部数值卫生**：IFC2 平移和规则最大残差为 `2.06e-13 eV/Å²`，动力学矩阵 Hermitian 相对残差为 `1.13e-16`；路径文件里的那 1 行全 `NaN` 是绘图分段符，不是异常模式。
4. **切忌“一峰定全谱”**：Γ 光学模误差只有 `-1.98%` 并不能说明声学支斜率（声速）或区边界峰位也同样准确；需要完整对照实验中子散射色散，并补做 `4×4×4` / `5×5×5` 超胞与更密 q 网格收敛。

<!-- tutorial-results:start -->
### 归档计算结果（run01）

先优化两原子 Si 原胞，再使用 `mace-mh-1.model` 的 `omat_pbe` head、
3×3×3 超胞及 ±0.01 Å 位移计算 IFC；DOS 采用 16×16×16 网格。

```{tabularcolumns} \X{48}{100}\X{52}{100}
```

| 量 | 本次结果 |
| --- | --- |
| Γ 光学三重简并频率 | 15.29 THz；509.91 cm⁻¹ |
| Γ 声学表示 / 光学表示 | T1u / T2g |
| DOS 积分 | 6.00 / 6 个模式 |
| 小于 −0.05 THz 的路径模式数 | 0 |

Γ 点声学频率在数值精度内为零；声学和光学三重简并符合本次对称性分析。
本次路径数据中有 1 行全 NaN，用于分隔不连续路径段；它不是一个声子模式。
IFC 平移和规则最大残差为 `2.06e-13 eV/Å²`，动力学矩阵 Hermiticity
相对残差为 `1.13e-16`，这些是内部一致性检查，不能替代超胞与网格收敛。

[300.00 K Raman 实验](https://doi.org/10.1103/PhysRev.155.712)给出
520.20±0.50 cm⁻¹，本次谐近似结果低 10.29 cm⁻¹（-1.98%）。
此比较涉及静态谐频率与室温测量，差异不能简单等同于单一算法误差。
本例尚未完成超胞尺寸和 DOS 网格的系统收敛检查。

色散原始数据 (本地归档 `benchmark/tutorial_runs/phonon_Si/run01/phonon/phonon_phonon_band.dat`) ·
DOS 原始数据 (本地归档 `benchmark/tutorial_runs/phonon_Si/run01/phonon/phonon_phonon_dos.dat`) ·
Γ 模式报告 (本地归档 `benchmark/tutorial_runs/phonon_Si/run01/phonon/phonon_phonon_modes.txt`) ·
实验比较 (本地归档 `benchmark/tutorial_runs/phonon_Si/run01/experiment/experimental_comparison.txt`) ·
运行日志 (本地归档 `benchmark/tutorial_runs/logs/phonon_Si_run01.log`) ·
输入与结果哈希 (本地归档 `manual/_static/results/phonon_Si/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/phonon_Si/task.json`) · [绘图设置](../../examples/phonon_Si/manual/plot.in)。

### 从一个 Raman 峰扩展到整条色散

声学群速度由 Γ 附近斜率决定，不能用光学峰误差推断声速误差。比较完整色散时应按实验波矢、支序与偏振逐点对齐；遇到能带交叉或简并时不要单纯按频率排序强行连线。

<!-- structure-results:start -->
### 结构结果与关键几何参数

```{tabularcolumns} \X{34}{100}\X{28}{100}\X{38}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 优化后参考原胞 | Si2；2 原子 | a,b,c = 3.87, 3.87, 3.87 Å |
| 晶胞夹角 α,β,γ | 度 | 60.00, 60.00, 60.00 |
| 体积 / 最短原子间距（MIC） | 40.84 Å³ | 2.37 Å |

下载优化后参考原胞坐标 (本地归档 `manual/_static/results/structures/phonon_Si_01.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/phonon_Si/run01/results.npz`)

表格为两原子原胞；图中重复 2×2×2，仅用于几何显示。

<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 常见问题与收敛检查

### 6.1 典型报错与异常排查

1. **出现大面积负频率（虚频）**
   - *原因*：参考晶胞残余力/应力太大、超胞过小导致力常数截断，或该物相在零温下确实动力学不稳定。
   - *改法*：先回第 01 章把 `force_tol` 收紧到 `1.00e-4` eV/Å 重新弛豫，再依次扩大 `supercell_matrix`（如 `3³ → 4³`）；不要只调 `asr_type` 强行抹平虚频。
2. **DOS 曲线锯齿严重或低频积分不到 `3n`**
   - *原因*：`qpoint_mesh` 太稀，或只加密了 `qpath_spacing`。
   - *改法*：保持 `smearing_method = "tetrahedron"` 并加密均匀 `qpoint_mesh`（如 `16³ → 20³ → 24³`）。
3. **色散文件出现一行全 `NaN`**
   - *原因*：高对称路径不连续分段（如 `U|K`）时的绘图分隔标记。
   - *改法*：解析数据时跳过 `NaN` 分隔行，不要把它当作坏点报警。
4. **不可约表示输出 `N/A`**
   - *原因*：小群简并判定未通过泄漏阈值或非平凡滑移相位正交性检查。
   - *改法*：检查参考结构对称性容差与力精度，切勿凭感觉手动填标签。
5. **开启 `asr_type = "none"` 报错**
   - *原因*：JSON 中误写成 `null` 而非字符串 `"none"`。
   - *改法*：改为 `"asr_type": "none"`。

### 6.2 收敛性检查表

```{tabularcolumns} \X{18}{100}\X{32}{100}\X{50}{100}
```

| 检查维度 | 可执行的比较思路 | 重点观察量 |
| --- | --- | --- |
| 实空间超胞 | `3³` → `4³` → `5³` | Γ 光学频率、区边界频率与软模位置 |
| 有限位移幅度 | `0.005` → `0.01` → `0.02` Å | 区分数值噪声（过小）与非谐污染（过大） |
| 倒空间网格 | `16³` → `20³` → `24³` | DOS 峰位、总积分 `3n` 与热容收敛 |

### 源码与回归案例

- [参数 schema](../../src/phonon/schema.py)
- [计算 engine](../../src/phonon/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/phonon.py`)

<!-- tutorial-calls:start 0:examples/calculation_modes/phonon_external-ifc/task.json -->

## 附例：由归档力常数直接求声子谱（精简对照）

当手头已经算好 `FORCE_CONSTANTS` 与对应 `supercell.POSCAR` 时，无需重跑有限位移力计算：只需传入 `input_fc_file` 与 `ifc_supercell_file`，程序即可直接按式 {eq}`eq-dynamical` 重建动力学矩阵并验证本征方程残差：

$$
r_\nu=\|D(\mathbf q)e_\nu-\omega_\nu^2e_\nu\|_2
$$ (eq-eigen-residual)

注意简并子空间内本征矢允许任意幺正旋转，逐列比对复数振型容易误判，应核查子空间投影或本征残差。JSON/CLI/API 结构同第 3 节，自动化调用读取 [task.json](../../examples/calculation_modes/phonon_external-ifc/task.json) 或用 `canvas --template phonon --format json` 配合 `--validate-only`。进入目录保存 `tutorial.in` 后执行 `canvas --run tutorial.in --result-file receipt.json`：

```bash
cd examples/calculation_modes/phonon_external-ifc
```

```ini
[SYSTEM]
task_type = 'phonon'
pbc_dimension = 3
output_prefix = 'result'
input_structure = 'initial.POSCAR'

[PHONON]
auto_relax = false
supercell_matrix = [[-2, 2, 2], [2, -2, 2], [2, 2, -2]]
qpoint_mesh = [4, 4, 4]
qpath_spacing = 0.16
input_fc_file = 'FORCE_CONSTANTS'
ifc_supercell_file = 'supercell.POSCAR'
calculate_velocity = false

[POTENTIAL]
potential_type = 'lj'
lj_epsilon = 0.01032
lj_sigma = 3.405
lj_cutoff = 5.5
```

对照外部力常数结果时，先确保原子质量、原子顺序、`asr_type` 与 $q$ 路径完全一致，再优先核查 Γ 点三条声学支是否贴近零频。

<!-- tutorial-calls:end -->

## 7. 本章思考与上机练习题

1. **手算德拜 $\nu^2$ 标度与双原子 PDOS 分配**\
   从 phonon_phonon_dos.dat (本地归档 `benchmark/tutorial_runs/phonon_Si/run01/phonon/phonon_phonon_dos.dat`) 的前 6 行中，比较 `0.0276 THz` 与 `0.0551 THz` 处的 `Total_DOS` 比值，并解释为什么 `PDOS_Si_1` 与 `PDOS_Si_2` 严格相等。

   *验收思路*：频率翻倍后 DOS 比值应接近 `4.00`（三维德拜律 $\propto\nu^2$）；两原子晶体学等效，各贡献总态密度的 `50.00%`。

2. **验证频率单位换算与 Γ 简并模式**\
   把 `15.29 THz` 换算成 cm⁻¹ 和 meV（`1 THz = 33.36 cm⁻¹ = 4.14 meV`），再打开 phonon_phonon_modes.txt (本地归档 `benchmark/tutorial_runs/phonon_Si/run01/phonon/phonon_phonon_modes.txt`) 核对前 3 条声学支的权重。

   *验收思路*：得约 `509.91 cm⁻¹` 与 `63.24 meV`；三条声学支频率近零且两 Si 原子同相振动（相位差 `0°`）。

3. **对比 `3×3×3` 与 `4×4×4` 超胞收敛**\
   复制 `examples/phonon_Si/manual/` 到新目录，将 `supercell_matrix` 改为 `[4, 4, 4]` 并更换 `output_prefix` 运行。对比 Γ 光学频率与 DOS 主峰位置的变化。

   *验收思路*：定量记录两次 Γ 光学频移（cm⁻¹）及区边界 TA/TO 分支变化，判断 `3×3×3` 对你的目标精度是否足够。

4. **辨析 `supercell_matrix`、`qpoint_mesh` 与 `qpath_spacing`**\
   有同学发现色散图上有锯齿且 DOS 峰很尖，于是把 `qpath_spacing` 改得极小重跑。说明这样做各自能否解决“虚频不准”和“DOS 不收敛”两个问题。

   *验收思路*：指出 `qpath_spacing` 只决定高对称线插值绘图点数，既不增加实空间力常数截断（需改 `supercell_matrix`），也不改善布里渊区积分（需改 `qpoint_mesh`）。

5. **排查 `phonon_phonon_band.dat` 中的 `NaN` 行**\
   在 Python 中读取 `phonon_phonon_band.dat` 并统计负频率模式数时，如果不先过滤全 `NaN` 行会发生什么？

   *验收思路*：解释该行是路径不连续段（如 `U|K`）的绘图分隔符，未过滤会导致求极值/积分返回 `NaN`。

6. **理解 Γ 点刚体平移约化与真软模的区分**\
   根据式 {eq}`eq-phonon-rigid-tol`，解释为什么程序只在残差足够小且已施加 ASR 时才在正交补 $Q$ 上回填三个零模，而不是无条件把 Γ 点最低三条频率强制置零。

   *验收思路*：无条件置零会掩盖严重力常数截断误差、未弛豫结构残余应力或真实的铁电/极化光学软模。

## 参考文献

1. K. Parlinski, Z. Q. Li, and Y. Kawazoe, *First-Principles Determination of the Soft Mode in Cubic $\mathrm{ZrO_2}$*, Phys. Rev. Lett. **78**, 4063–4066 (1997).
2. A. Togo and I. Tanaka, *First principles phonon calculations in materials science*, Scr. Mater. **108**, 1–5 (2015).
3. Y. Wang, J. J. Wang, W. Y. Wang, Z. G. Mei, S. L. Shang, L. Q. Chen, and Z. K. Liu, *A mixed-space approach to first-principles calculations of phonon frequencies for polar materials*, J. Phys.: Condens. Matter **22**, 202201 (2010).
