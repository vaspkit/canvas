# 11 · Al 随机自洽谐力常数演示

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`sscha` · 算例：`examples/sscha_Al` · 编辑日期：2026-12-25**

第 08 章的零温有限位移法只探查势能面极小点附近极小的曲率（$\pm 0.01\ \text{Å}$），到了高温或强非谐体系（例如氢化物超导体、软模钙钛矿、接近熔点的金属），原子真实热振动幅度远超谐区，零温声子甚至会出现虚频。随机自洽谐近似（SSCHA）[1] 用一个带温度参数的高斯试探系综去“采样”真实非谐势能面，迭代更新出一组最接近平均恢复力的**有效二阶力常数**。本章以 300.00 K、8 原子 Al 超胞为诊断示范（另见 128 构型的[独立频谱复核](mode_independent.md#有效-al-sscha-力常数的频谱复核)），并坦诚保留本次 `max_iters = 5` 未收敛的真实迭代曲线，教你一眼识别“还在噪声里抖动”和“真正自洽收敛”的区别。

## 1. 功能用途

使用 `sscha` 前务必先划清两条概念红线：
- **辅助谐矩阵 ≠ 自由能 Hessian**：迭代更新出来的 $\Phi$ 用于生成下一轮高斯热采样，它的频率叫辅助谐频率；要严格判定有限温自由能二阶相稳定性，必须再考虑三阶/四阶导数修正的自由能 Hessian [2, 3]。**切勿仅凭辅助软模转正就宣称体系热力学稳定**。
- **`auto_relax` / `relax_cell` 只是预优化**：它们作用于 SSCHA 循环开始前的初始构型，并非完整的自洽自由能变胞优化。

## 2. 算法原理

### 2.1 高斯试探系综、残差力更新与阻尼混合

在给定温度 $T$ 的谐参考系中，频率为 $\omega$ 的模式坐标量子热涨落方差为：

$$
\langle(\Delta Q)^2\rangle\propto\frac{\hbar}{2\omega}\coth\left(\frac{\hbar\omega}{2k_BT}\right)
$$ (eq-variance)

据此生成一组随机构型位移 $\mathbf u_s$，计算真实力 $\mathbf F_s$ 并扣除上一轮试探谐力得到去均值力残差 $\mathbf r_s$：

$$
\mathbf r_s=\mathbf F_s-\mathbf F_{{\rm harm},s}
=\mathbf F_s+\Phi_{\rm old}\mathbf u_s .
$$ (eq-sscha-harmonic-residual)

如果真实势能面本身就是完美的谐势，那么每个样本的 $\mathbf r_s$ 严格为零，不会产生虚假修正。记内部模方差精度矩阵为 $\Upsilon_0$：

$$
\Upsilon_0=M^{1/2}U_{\rm int}\operatorname{diag}(a_\mu^{-2})
U_{\rm int}^{\mathsf T}M^{1/2}
$$ (eq-sscha-precision)

则在内部子空间内，有效力常数修正量为：

$$
\Delta\Phi=-\mathcal S\!\left[\big\langle(\mathbf r-\bar{\mathbf r})\,\mathbf u^{\mathsf T}\big\rangle_s\,\Upsilon_0\right]
$$ (eq-effective-ifc)

为保证刚体平移不产生净力，设 $B=-\langle(\mathbf r-\bar{\mathbf r})\mathbf u^{\mathsf T}\rangle_s\Upsilon_0$、超胞原子数为 $N$，用均匀投影算符 $P_0$ 在转置对称化后施加声学和规则：

$$
P_0=\bigl(I_N-\mathbf 1\mathbf 1^{\mathsf T}/N\bigr)\otimes I_3
$$ (eq-sscha-asr-projector)

$$
\Delta\Phi=P_0\,\frac{B+B^{\mathsf T}}{2}\,P_0 .
$$ (eq-sscha-asr-projection)

最后以混合因子 $\alpha$（`mixing_alpha`）阻尼更新，避免随机采样噪声直接把力常数震飞：

$$
\Phi_{\mathrm{new}}=\mathcal P\!\left(\Phi_{\mathrm{old}}+\alpha\Delta\Phi\right)
$$ (eq-mix)

## 3. 操作步骤

### 3.1 输入文件与关键参数速查

进入算例目录（含[同例 JSON](../../examples/sscha_Al/manual/task.json)、[同例 INI](../../examples/sscha_Al/manual/task.in)与[初始结构](../../examples/sscha_Al/manual/initial.POSCAR)），先做预检：

```bash
cd examples/sscha_Al/manual
canvas task.in --validate-only
```

关键参数与 `src/sscha/schema.py` 默认值对照如下：

```{tabularcolumns} \X{22}{100}\X{14}{100}\X{26}{100}\X{38}{100}
```

| 参数 | 本例取值 | schema 默认值 / 可选值 | 含义与常见误区 |
| --- | --- | --- | --- |
| `supercell_matrix` | `[2, 2, 2]` | `[3, 3, 3]` | 随机位移采样超胞 |
| `temperature_k` | `300.0` | `300.0` K | 决定量子热涨落幅度 |
| `num_samples` | `32` | `100` | 每轮随机构型数；`32` 仅作教学演示，噪声偏大 |
| `max_iters` | `5` | `15` | 自洽轮数上限；撞上限不代表收敛 |
| `mixing_alpha` | 默认 | `0.4` | 阻尼混合比例；太小容易制造“假收敛平台” |
| `freq_conv_tol` | 默认 | `0.02` THz | RMS 频率收敛判据，需结合种子散布解读 |
| `cutoff_freq_thz` | 默认 | `0.05` THz | 低频正则化阈值 |
| `seed` | `42` | `42` | 随机种子；定量研究至少跑 2–3 个独立种子 |
| `relax_positions` | `false` | `false` | 是否同时更新平均质心坐标 |
| `extract_fc3` | `false` | `true` | 二阶未收敛前切勿提取定量 FC3 |

<!-- primary-four:start -->

### 3.2 INI 调用

```ini
[SYSTEM]
task_type = 'sscha'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false

[POTENTIAL]
potential_type = 'mace'
potential_file = '../../../models/mace-mh-1.model'
dataset_type = 'omat_pbe'
compute_device = 'cpu'
tensor_dtype = 'float64'

[SSCHA]
supercell_matrix = [2, 2, 2]
temperature_k = 300.0
num_samples = 32
max_iters = 5
seed = 42
extract_fc3 = false
calculate_scattering = false
relax_positions = false
output_prefix = 'sscha'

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

canvas --task sscha \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=3 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.dataset-type="omat_pbe"' \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--sscha.supercell-matrix=[2,2,2]' \
  --sscha.temperature-k=300.0 \
  --sscha.num-samples=32 \
  --sscha.max-iters=5 \
  --sscha.seed=42 \
  --sscha.extract-fc3=false \
  --sscha.calculate-scattering=false \
  --sscha.relax-positions=false \
  '--sscha.output-prefix="sscha"' \
  --execution.cpu-threads=null \
  --execution.num-workers=1 \
  --execution.inference_batch=1 \
  --plot.plot-config-file="$(parameter plot plot_config_file)" \
  --result-file receipt.json
```

### 3.4 JSON 调用

```json
{
  "schema_version": "1.0",
  "system": {
    "task_type": "sscha",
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
  "sscha": {
    "supercell_matrix": [2, 2, 2],
    "temperature_k": 300.0,
    "num_samples": 32,
    "max_iters": 5,
    "seed": 42,
    "extract_fc3": false,
    "calculate_scattering": false,
    "relax_positions": false,
    "output_prefix": "sscha"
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
    'sscha',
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
    sscha={'supercell_matrix': [2, 2, 2],
     'temperature_k': 300.0,
     'num_samples': 32,
     'max_iters': 5,
     'seed': 42,
     'extract_fc3': False,
     'calculate_scattering': False,
     'relax_positions': False,
     'output_prefix': 'sscha'},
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
| `calculation_report.txt` | 终止状态（如 `MAX_ITERS_REACHED`）、逐轮最高/最低频、RMS 频移、RMS 位移与平均力 | 第 1 个打开 |
| `calculation_force_constants_2nd.npz` | 末轮有效二阶力常数 | 仅收敛后下游复用 |

以下摘录归档 `run01` 的逐轮迭代历史（保留原精度），这是最直观的“未收敛教学样本”：

```text
  Convergence Status          : MAX_ITERS_REACHED (5 iterations)
  Iter |  Min Freq (THz) |  Max Freq (THz) |  RMS dFreq (THz) |  RMS Disp (Å)  | Max |<F>| (eV/Å)
     1 |         -0.0000 |         10.3976 |          0.37869 |        0.08570 |       0.0000e+00
     2 |         -0.0000 |         10.8755 |          0.32305 |        0.08766 |       0.0000e+00
     3 |         -0.0000 |         11.6638 |          0.34281 |        0.08466 |       0.0000e+00
     4 |         -0.0000 |         11.6593 |          0.41984 |        0.09496 |       0.0000e+00
     5 |         -0.0000 |         10.7468 |          0.47415 |        0.08927 |       0.0000e+00
```

## 5. 结果分析

盯着上面 5 行看，就能立刻诊断出三个关键事实：
1. **为什么断定未收敛**：`RMS dFreq` 非但没有单调下降向 `0.02 THz` 靠近，反而在第 2 轮后一路反弹（`0.32 → 0.34 → 0.42 → 0.47 THz`），最高频率也在 `10.40–11.66 THz` 之间来回晃荡——这是典型的 **`num_samples = 32` 样本噪声远大于物理更新量**。
2. **为什么 `Max |<F>|` 全是 `0.0000e+00`**：因为本例设了 `relax_positions = false`，平均力栏显示零并不代表完成了质心位置弛豫，绝不能被那排零误导。
3. **热位移尺度很合理**：300.00 K 下 Al 的 `RMS Disp` 约为 `0.09 Å`（约占最近邻间距 `2.86 Å` 的 `3.15%`），远大于零温有限位移的 `0.01 Å`，这正是 SSCHA 能探查非谐势壁的原因。

检查建议保存在 [reference.json](../../examples/sscha_Al/reference.json)（不含实验频率合格线）。

<!-- tutorial-results:start -->
### 归档计算结果：未收敛（run01）

300.00 K、2×2×2 超胞、每轮 32 个随机构型。运行达到 5 次迭代上限后结束，
结果对象明确标记 `converged = false`。

```{tabularcolumns} \X{46}{100}\X{54}{100}
```

| 量 | 本次结果 |
| --- | --- |
| 最后一轮 RMS 频率变化 | 0.47 THz |
| 最终辅助谐频率最大值 | 10.75 THz |
| 科学验收状态 | **未收敛，不能作为有限温定量结论** |

最后几轮 RMS 变化未持续减小，显示这个教学样本量和迭代预算不足以支持
稳定的收敛结论。输入 `relax_positions = false`，不要把表中显示的零平均力
解读为已经完成独立的质心力收敛检查。应增加样本和迭代、改变随机种子，
并检查超胞和混合参数；辅助频率变正也不能替代自由能 Hessian 稳定性分析。

迭代报告 (本地归档 `benchmark/tutorial_runs/sscha_Al/run01/calculation/calculation_report.txt`) ·
力常数 (本地归档 `benchmark/tutorial_runs/sscha_Al/run01/calculation/calculation_force_constants_2nd.npz`) ·
日志 (本地归档 `benchmark/tutorial_runs/logs/sscha_Al_run01.log`) ·
运行哈希 (本地归档 `manual/_static/results/sscha_Al/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/sscha_Al/task.json`) · [绘图设置](../../examples/sscha_Al/manual/plot.in)。

<!-- structure-results:start -->
### 结构结果与关键几何参数

```{tabularcolumns} \X{34}{100}\X{28}{100}\X{38}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 实际计算超胞 | Al8；8 原子 | a,b,c = 5.73, 5.73, 5.73 Å |
| 晶胞夹角 α,β,γ | 度 | 60.00, 60.00, 60.00 |
| 体积 / 最短原子间距（MIC） | 132.86 Å³ | 2.86 Å |

下载实际计算超胞坐标 (本地归档 `manual/_static/results/structures/sscha_Al_01.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/sscha_Al/run01/results.npz`)

从结果文件恢复的计算几何，不代表随机样本的平均结构或新的几何优化。

<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 常见问题与收敛检查

1. **`RMS dFreq` 反复横跳、始终下不去**
   - *原因*：每轮随机样本数 `num_samples` 太少，统计方差盖过了物理梯度。
   - *改法*：把 `num_samples` 逐步加大到 `128 → 512`，并同时适当调小 `mixing_alpha`（如 `0.20–0.40`）。
2. **调小 `mixing_alpha` 后一两步看似“没变化了”**
   - *原因*：步长被强行缩小造成的假收敛平台。
   - *改法*：用多个独立 `seed` 对照最终频率的均值与散布，不以单轮小步长为准。
3. **看到辅助谐频率全部为正就宣称体系相稳定**
   - *原因*：混淆辅助谐矩阵与包含三/四阶气泡修正的自由能 Hessian [2, 3]。
   - *改法*：对疑似软模相变体系需进一步核验自由能曲率与独立实验/MD 证据。
4. **未收敛就开启 `extract_fc3 = true`**
   - *原因*：噪声主导的三阶力常数残差会把散射率算得毫无意义。
   - *改法*：先关闭 `extract_fc3` 把二阶有效力常数收敛稳妥，再开启高阶提取。

```{tabularcolumns} \X{18}{100}\X{32}{100}\X{50}{100}
```

| 检查维度 | 可执行的比较思路 | 重点观察量 |
| --- | --- | --- |
| 样本与种子 | `32 → 128 → 512`，每档多 `seed` | 有效频率均值及种子间标准差 |
| 迭代轮数 | `5 → 15 → 30` | `RMS dFreq` 是否稳定衰减进阈值 |
| 混合与截断 | 调整 `mixing_alpha` 与 `cutoff_freq_thz` | 稳定频率对数值控制的敏感度 |

### 源码与回归案例

- [参数 schema](../../src/sscha/schema.py)
- [计算 engine](../../src/sscha/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/sscha.py`)

<!-- tutorial-calls:start 0:examples/calculation_modes/sscha_converged-ifc3/task.json -->

## 附例：有限温有效力常数与三阶残差（精简对照）

当有效二阶力常数收敛后，扣除谐力剩余的力主要由三阶项支配：

$$
F_i+\sum_j\Phi^{(2)}_{ij}u_j\simeq-\frac12\sum_{jk}\Phi^{(3)}_{ijk}u_ju_k
$$ (eq-ifc3-force)

本附例用轻量 LJ 体系（`temperature_k = 20.0` K、`num_samples = 48`、`max_iters = 12`、`extract_fc3 = true`）演示从有效二阶衔接三阶提取与散射计算的设置。JSON/CLI/API 结构同第 3 节，自动化调用读取 [task.json](../../examples/calculation_modes/sscha_converged-ifc3/task.json) 或用 `canvas --template sscha --format json` 配合 `--validate-only`。进入目录保存 `tutorial.in` 后执行 `canvas --run tutorial.in --result-file receipt.json`：

```bash
cd examples/calculation_modes/sscha_converged-ifc3
```

```ini
[SYSTEM]
task_type = 'sscha'
input_structure = 'initial.POSCAR'
pbc_dimension = 3
resume_calc = false
output_prefix = 'result'

[POTENTIAL]
potential_type = 'lj'
lj_epsilon = 0.01032
lj_sigma = 3.405
lj_cutoff = 5.5

[SSCHA]
supercell_matrix = [2, 2, 2]
temperature_k = 20.0
num_samples = 48
max_iters = 12
seed = 42
extract_fc3 = true
calculate_scattering = true
relax_positions = false
auto_relax = false
qpoint_mesh = [3, 3, 3]
freq_conv_tol = 0.15
```

阅读结果时记住：**二阶频率稳定不自动代表三阶统计已收敛**，三阶项仍需更大样本量和多种子验证。

<!-- tutorial-calls:end -->

## 7. 本章思考与上机练习题

1. **从迭代日志一眼识别未收敛**\
   查看 calculation_report.txt (本地归档 `benchmark/tutorial_runs/sscha_Al/run01/calculation/calculation_report.txt`) 的 5 轮记录，描述 `RMS dFreq` 与 `Max Freq` 的走势，并说明为什么即使 `Max |<F>| = 0.0000` 也不能认定计算收敛。

   *验收思路*：`RMS dFreq` 反而从 `0.32` 升到 `0.47 THz` 震荡；`Max |<F>|` 为零是因为 `relax_positions = false` 未更新质心。

2. **估算随机样本噪声的 $1/\sqrt{N}$ 缩减代价**\
   若想把每轮蒙特卡洛力常数估计的统计误差缩小为 `num_samples = 32` 时的 1/4，需要把 `num_samples` 提高到多少？

   *验收思路*：误差按 $1/\sqrt{N}$ 衰减，需将样本量扩大 `16` 倍至 `512`。

3. **比较 `seed = 42` 与 `seed = 7` 的频率散布**\
   复制 `examples/sscha_Al/manual/` 并在新目录将 `seed` 改为 `7`（其余不变）运行，对比末轮最高频率与第 1 轮 `run01`（`10.75 THz`）的差值。

   *验收思路*：若两种子结果相差显著（零点几 THz 量级），直接证明 `32` 个样本不足以支撑定量结论。

4. **辨析辅助谐频率 vs 自由能 Hessian**\
   阅读 [SSCHA 官方稳定性教程](https://sscha.eu/Tutorials/StructuralInstability/)，说明为什么某材料在 SSCHA 迭代中辅助谐频率全部大于零，仍有可能发生二阶结构相变。

   *验收思路*：辅助谐频率仅反映高斯变分矩阵曲率，真实自由能曲率还含三/四阶非谐气泡项，可能产生软化乃至失稳。

5. **为何 `extract_fc3 = false` 是初学者推荐起步设置？**\
   对比本章主算例与附例，解释先收敛有效二阶再开启三阶提取的两个好处。

   *验收思路*：节省算力且避免把未收敛二阶协方差产生的噪声直接污染三阶力常数回归。

## 参考文献

1. I. Errea, M. Calandra, and F. Mauri, *Anharmonic free energies and phonon dispersions from the stochastic self-consistent harmonic approximation: Application to platinum and palladium hydrides*, Phys. Rev. B **89**, 064302 (2014).
2. R. Bianco, I. Errea, L. Paulatto, M. Calandra, and F. Mauri, *Second-order structural phase transitions, free energy curvature, and temperature-dependent anharmonic phonons in the self-consistent harmonic approximation*, Phys. Rev. B **96**, 014111 (2017).
3. L. Monacelli, R. Bianco, M. Cherubini, M. Calandra, I. Errea, and F. Mauri, *The stochastic self-consistent harmonic approximation: calculating vibrational properties of materials with full quantum and anharmonic effects*, J. Phys.: Condens. Matter **33**, 363001 (2021).
