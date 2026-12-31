# 07 · NH₃ 伞形反转的 CI-NEB 路径

[教程目录](README.md) · [鞍点、跃迁速率与自由能](reaction_paths.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`neb` · 算例：`examples/neb_NH3` · 编辑日期：2026-12-25**

只要知道反应前后的两个稳定构型（初态 IS 和终态 FS），怎样找出它们之间能量门槛最低的那条“翻山路径”以及山顶处的过渡态（鞍点）？微动弹性带方法（NEB）[1] 在两端之间串起一排通过虚拟弹簧相连的中间像（images），把真实原子力投影到路径法向以顺坡滑入最小能量路径（MEP）；开启爬山像（CI-NEB）后，能量最高的像会摆脱弹簧牵引、反着梯度方向精确爬到鞍点。本章以非周期 NH₃ 分子伞形反转（`omol` head）为主干示范，另附带一个 IDPP + QuickMin 精简对照算例。

## 1. 功能用途

在配置 `neb` 前，先核对三个最容易出错的前置条件：

```{tabularcolumns} \X{26}{100}\X{24}{100}\X{50}{100}
```

| 配置项 / 场景 | 正确做法 | 为什么不能随便填 |
| --- | --- | --- |
| 初态与终态端点 | 先各自跑 `relax` 收敛，再传入 | 未弛豫端点会把伪力灌进整个路径，`final_structure` 是**终态输入**而非输出 |
| 原子编号顺序 | 确保 IS 与 FS 一一对应 | NEB 默认按相同索引插值，顺序错位会让分子“炸开” |
| 周期 vs 非周期体系 | 分子设 `pbc_dimension = 0`、`use_mic = false`；晶体迁移设 `use_mic = true` | 对孤立 NH₃ 开启最小镜像可能让原子沿着错误的周期副本翻转 |
| 插值初始化 `interp_method` | 优先 `idpp`（成对距离插值） | `linear` 在转动/反转路径上容易造成原子过度靠近 |

还要认清 `neb` 的物理边界：它计算的是**零温势能面上的静态势垒 $E_a$**，不包含有限温熵效应（自由能垒）、零点振动能（ZPE）修正或量子隧穿劈裂；单条 MEP 也不能证明它是所有可能反应通道中势垒最低的一条。

## 2. 算法原理

### 2.1 势垒定义与 CI-NEB 投影力

正向反应势能垒定义为鞍点与初态之差（反向势垒则减去终态能量）：

$$
E_a=E_{\mathrm{saddle}}-E_{\mathrm{initial}}
$$ (eq-barrier)

令第 $i$ 幅中间像的单位路径切向为 $\hat{\tau}_i$，与前后相邻像的距离为 $d_i^\pm$。普通 NEB 像保留真实原子力在路径**垂直方向**的分量，并在**切向**仅施加虚拟弹簧力来保持图像间距均匀 [1]：

$$
\mathbf F_i^{\mathrm{NEB}}=\mathbf F_i-(\mathbf F_i\cdot\hat{\tau}_i)\hat{\tau}_i+k(d_i^+-d_i^-)\hat{\tau}_i
$$ (eq-neb-force)

启用爬山像（`climb_image = true`）后，能量最高的内部像会撤掉虚拟弹簧，并**反转真实力在切向的分量**——在法向上继续下坡、在切向上主动上坡，直接收敛至一阶鞍点：

$$
\mathbf F_i^{\mathrm{CI}}=\mathbf F_i-2(\mathbf F_i\cdot\hat{\tau}_i)\hat{\tau}_i
$$ (eq-ci)

因此判断路径收敛绝不能只看“能量曲线画出来像个平滑抛物线”，必须核查最大垂直投影力残差 `MaxF_perp` 是否压进 `force_tol`。

## 3. 操作步骤

### 3.1 输入文件与关键参数速查

本例直接读取归档已弛豫的 NH₃ 两端构型（[初态](../../examples/neb_NH3/manual/initial.POSCAR)），采用 `mace-mh-1.model` 的 **`omol` head**（分子体系务必对应分子 head 而非晶体 `omat_pbe`）。先预检再运行：

```bash
cd examples/neb_NH3/manual
canvas task.in --validate-only
```

关键参数与 `src/neb/schema.py` 默认值对照如下：

```{tabularcolumns} \X{22}{100}\X{14}{100}\X{26}{100}\X{38}{100}
```

| 参数 | 本例取值 | schema 默认值 / 可选值 | 含义与常见误区 |
| --- | --- | --- | --- |
| `final_structure` | 终态 `relaxed.vasp` | `'POSCAR_FS'` | NEB 里的**终态输入文件**，不是输出路径 |
| `image_count` | `5` | `7` | **中间像**个数（加 2 个端点后总像数为 `7`） |
| `interp_method` | `"idpp"` | `"idpp"`（`idpp` / `linear`） | 初始路径插值方法，复杂构型推荐 `idpp` [2] |
| `climb_image` | `true` | `true` | 是否开启爬山像精确收敛鞍点 |
| `spring_constant` | `3.0` | `5.0` | 虚拟切向弹簧刚度（非真实化学键常数） |
| `adaptive_springs` | 默认 | `true` | 高能区是否加密弹簧权重 |
| `optimizer_type` | `"fire"` | `"fire"`（`fire` / `quickmin` / `fire2` / `lbfgs`） | NEB 带整体优化器 |
| `force_tol` | `0.02` | `0.03` eV/Å | 投影力收敛阈值，**不同于**端点弛豫的 `force_tol` |
| `max_iters` | `250` | `300` | NEB 路径优化最大步数 |
| `use_mic` | `false` | `true` | 孤立分子务必设 `false`，周期晶体迁移设 `true` |
| `run_vibrational` | 默认 | `false` | 是否对候选鞍点做振动分析（核验唯一虚频） |

下面四节完整展示一级主干任务的四种等价入口。导出模板可执行 `canvas --template neb --format json --output template.json`。

<!-- primary-four:start -->

### 3.2 INI 调用

```ini
[SYSTEM]
task_type = 'neb'
input_structure = 'initial.POSCAR'
pbc_dimension = 0
resume_calc = false

[POTENTIAL]
potential_type = 'mace'
potential_file = '../../../models/mace-mh-1.model'
compute_device = 'cpu'
tensor_dtype = 'float64'
dataset_type = 'omol'

[NEB]
final_structure = 'final.POSCAR'
image_count = 5
climb_image = true
spring_constant = 3.0
interp_method = 'idpp'
force_tol = 0.02
max_iters = 250
optimizer_type = 'fire'
print_interval = 5
use_mic = false
output_prefix = 'neb'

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

canvas --task neb \
  --system.input-structure="$(parameter system input_structure)" \
  --system.pbc-dimension=0 \
  --system.resume-calc=false \
  '--potential.potential-type="mace"' \
  --potential.potential-file="$(parameter potential potential_file)" \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float64"' \
  '--potential.dataset-type="omol"' \
  --neb.final-structure="$(parameter neb final_structure)" \
  --neb.image-count=5 \
  --neb.climb-image=true \
  --neb.spring-constant=3.0 \
  '--neb.interp-method="idpp"' \
  --neb.force-tol=0.02 \
  --neb.max-iters=250 \
  '--neb.optimizer-type="fire"' \
  --neb.print-interval=5 \
  --neb.use-mic=false \
  '--neb.output-prefix="neb"' \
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
    "task_type": "neb",
    "input_structure": "initial.POSCAR",
    "pbc_dimension": 0,
    "resume_calc": false
  },
  "potential": {
    "potential_type": "mace",
    "potential_file": "../../../models/mace-mh-1.model",
    "compute_device": "cpu",
    "tensor_dtype": "float64",
    "dataset_type": "omol"
  },
  "neb": {
    "final_structure": "final.POSCAR",
    "image_count": 5,
    "climb_image": true,
    "spring_constant": 3.0,
    "interp_method": "idpp",
    "force_tol": 0.02,
    "max_iters": 250,
    "optimizer_type": "fire",
    "print_interval": 5,
    "use_mic": false,
    "output_prefix": "neb"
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
    'neb',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': 'initial.POSCAR',
     'pbc_dimension': 0,
     'resume_calc': False},
    potential={'potential_type': 'mace',
     'potential_file': '../../../models/mace-mh-1.model',
     'compute_device': 'cpu',
     'tensor_dtype': 'float64',
     'dataset_type': 'omol'},
    neb={'final_structure': 'final.POSCAR',
     'image_count': 5,
     'climb_image': True,
     'spring_constant': 3.0,
     'interp_method': 'idpp',
     'force_tol': 0.02,
     'max_iters': 250,
     'optimizer_type': 'fire',
     'print_interval': 5,
     'use_mic': False,
     'output_prefix': 'neb'},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
```

<!-- primary-four:end -->

## 4. 输出文件

```{tabularcolumns} \X{32}{100}\X{48}{100}\X{20}{100}
```

| 文件名 | 内容与关键字段 | 核查顺序 |
| --- | --- | --- |
| `neb_report.txt` | 收敛状态、总像数/爬山像序号、正反向能垒、反应能及每幅像垂直力 | 第 1 个打开 |
| `neb_mep.dat` | 6 列路径轮廓：`Image`、`RxnCoord (A)`、`Energy (eV)`、`Delta_E (eV)`、`MaxF_perp`、`MaxF_proj` | 核对对称性与鞍点力 |
| `neb_ts_poscar.vasp` | 爬山像候选鞍点结构 | 送入振动分析核验虚频 |
| `neb_trajectory.extxyz` | 完整路径 7 帧构型轨迹 | 可视化检查是否绕远或碰撞 |

以下摘录归档 `run01` 的 `neb_mep.dat` 全部 7 行（保留原精度）：

```text
# Image    RxnCoord (A)       Energy (eV)    Delta_E (eV)    MaxF_perp (eV/A)    MaxF_proj (eV/A)
      0        0.000000      -1538.804585        0.000000            0.000000            0.000000
      1        0.180340      -1538.796964        0.007620            0.019375            0.039126
      2        0.335794      -1538.681026        0.123559            0.006018            0.027530
      3        0.485983      -1538.604817        0.199768            0.008073            0.008073
      4        0.636172      -1538.681026        0.123559            0.006018            0.027530
      5        0.791626      -1538.796964        0.007620            0.019375            0.039126
      6        0.971966      -1538.804585        0.000000            0.000000            0.000000
```

## 5. 结果分析

把 `neb_mep.dat` 读下来做三步快速体检：
1. **镜像对称性与势垒手算**：IS（#0）与 FS（#6）能量严格相等（`-1538.804585 eV`），反应能 $\Delta E = 0.00$ eV；中间像 #1 与 #5、#2 与 #4 严格对称，#3 为能量最高的平面过渡态，正向/反向势垒均为：

   $$
   E_a = -1538.604817 - (-1538.804585) = 0.199768\ \mathrm{eV} \approx 0.20\ \mathrm{eV}\ (19.27\ \mathrm{kJ/mol})
   $$

2. **核对爬山像的力签名**：注意 #3 行的 `MaxF_perp` 与 `MaxF_proj` **完全相等**（均为 `8.07e-3 eV/Å`），远低于阈值 `0.02 eV/Å`——正因为爬山像撤掉了弹簧力，总投影力只含反转后的真实力，模长等于法向力模长！
3. **几何体检（平面构型）**：N 原子相对 H₃ 平面的垂直高度从初态 `0.38 Å` 归零至鞍点 `0.00 Å`，再对称翻到终态 `0.38 Å`；N–H 键长在过渡态略微收缩（`1.01 → 1.00 Å`），符合伞形反转时杂化趋向 $sp^2$ 的化学直觉。

检查建议保存在 [reference.json](../../examples/neb_NH3/reference.json)（不含实验势垒合格线）。若要与 NH₃ 微波反转能级劈裂对照，需另建一维双阱量子隧穿模型，不能把经典势垒值直接等同于劈裂能。

<!-- tutorial-results:start -->
### 归档计算结果（run01）

本次先分别优化 NH₃ 两个端点，再使用 `mace-mh-1.model` 的 `omol` head、
5 个中间像及 CI-NEB 计算反转路径。日志记录第 74 次迭代达到
0.02 eV/Å 的力收敛阈值；两端点及鞍点结构均有独立输出。

```{tabularcolumns} \X{46}{100}\X{54}{100}
```

| 量 | 本次结果 |
| --- | --- |
| 路径总像数 | 7（其中 5 个为中间像） |
| 正向 / 反向能垒 | 0.20 / 0.20 eV |
| 反应能 | 0.00 eV |
| 报告的最大收敛力 | 0.02 eV/Å |
| 最大垂直力 | 0.02 eV/Å |

两端点能量和正反向能垒相同，符合本例镜像反转路径的对称性。
路径达到当前力阈值，但还没有进行中间像数量、端点优化阈值和势函数依赖检查，
也没有执行振动分析，因此不能仅凭此结果确认唯一虚频或量子隧穿速率。

路径数据 (本地归档 `benchmark/tutorial_runs/neb_NH3/run01/neb/neb_mep.dat`) ·
鞍点结构 (本地归档 `benchmark/tutorial_runs/neb_NH3/run01/neb/neb_ts_poscar.vasp`) ·
报告 (本地归档 `benchmark/tutorial_runs/neb_NH3/run01/neb/neb_report.txt`) ·
运行日志 (本地归档 `benchmark/tutorial_runs/logs/neb_NH3_run01.log`) ·
输入与结果哈希 (本地归档 `manual/_static/results/neb_NH3/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/neb_NH3/task.json`) · [绘图设置](../../examples/neb_NH3/manual/plot.in)。

<!-- structure-results:start -->
### 结构结果与关键几何参数

```{tabularcolumns} \X{34}{100}\X{24}{100}\X{42}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 初态 | H3N；4 原子 | 平均 N–H = 1.01 Å；N 至 H₃ 平面 = 0.38 Å |

下载初态坐标 (本地归档 `manual/_static/results/structures/neb_NH3_01.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/neb_NH3/run01/neb/neb_trajectory.extxyz`)

孤立 NH₃；显示 N 相对 H₃ 平面高度，不将攀爬像视为已完成振动验证的鞍点。

```{tabularcolumns} \X{34}{100}\X{24}{100}\X{42}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 攀爬像候选鞍点 | H3N；4 原子 | 平均 N–H = 1.00 Å；N 至 H₃ 平面 = 0.00 Å |

下载攀爬像候选鞍点坐标 (本地归档 `manual/_static/results/structures/neb_NH3_02.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/neb_NH3/run01/neb/neb_ts_poscar.vasp`)

孤立 NH₃；显示 N 相对 H₃ 平面高度，不将攀爬像视为已完成振动验证的鞍点。

```{tabularcolumns} \X{34}{100}\X{24}{100}\X{42}{100}
```

| 阶段 / 量 | 组成或结果 | 几何参数 |
| --- | --- | --- |
| 终态 | H3N；4 原子 | 平均 N–H = 1.01 Å；N 至 H₃ 平面 = 0.38 Å |

下载终态坐标 (本地归档 `manual/_static/results/structures/neb_NH3_03.extxyz`) · 原始来源 (本地归档 `benchmark/tutorial_runs/neb_NH3/run01/neb/neb_trajectory.extxyz`)

孤立 NH₃；显示 N 相对 H₃ 平面高度，不将攀爬像视为已完成振动验证的鞍点。

<!-- structure-results:end -->

<!-- manual-figures -->

## 6. 常见问题与收敛检查

### 6.1 典型报错与异常排查

1. **中间像原子飞散或能量暴涨到数千 eV**
   - *原因*：IS 与 FS 的原子索引顺序不一致，或误用了 `interp_method = "linear"` 造成插值重叠。
   - *改法*：先校验两文件元素与顺序完全一致，并保持 `interp_method = "idpp"`。
2. **孤立分子反转走了绕远路的怪异路径**
   - *原因*：忘记关闭 `use_mic`（默认为 `true`），某些原子被周期边界折返拉动。
   - *改法*：非周期体系务必显式设 `pbc_dimension = 0` 与 `use_mic = false`。
3. **路径曲线看着挺平滑，但始终无法确认真鞍点**
   - *原因*：未开启 `climb_image` 或只看能量未核查 `MaxF_perp`，亦或未做振动分析。
   - *改法*：开启 `climb_image = true`、收紧 `force_tol`，并对 `neb_ts_poscar.vasp` 执行振动分析确认有且仅有 **1 个虚频**（排除平动/转动零模）。
4. **把晶体 `omat_pbe` head 拿去算孤立分子**
   - *原因*：多头模型不同 head 针对不同化学域训练，错选 head 会引入系统能量偏置。
   - *改法*：孤立分子体系确认使用 `dataset_type = "omol"`。
5. **路径两端能量斜坡陡峭，出现多余拐点**
   - *原因*：IS 或 FS 未事先用同一势函数优化干净。
   - *改法*：先把两端点单独用 `relax` 收敛到比 NEB 更严的力阈值（如 `1.00e-3` eV/Å），再启动 NEB。

### 6.2 收敛性检查表

```{tabularcolumns} \X{18}{100}\X{32}{100}\X{50}{100}
```

| 检查维度 | 可执行的比较思路 | 重点观察量 |
| --- | --- | --- |
| 中间像数 | `5` → `7` → `9`（`image_count`） | 峰顶曲率、反应坐标分辨率与正/反能垒 |
| 投影力阈值 | `0.02` → `0.01` → `5.00e-3` eV/Å | 鞍点几何（如 N–H 键长）与能垒稳定度 |
| 初始猜测 | `idpp` vs 人工构造绕行路径 | 排除掉进更高能的局部反应通道 |

### 源码与回归案例

- [参数 schema](../../src/neb/schema.py)
- [计算 engine](../../src/neb/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/neb.py`)

<!-- tutorial-calls:start 0:examples/calculation_modes/neb_idpp-quickmin/task.json -->

## 附例：IDPP 初始化、改进切线与 QuickMin 路径（精简对照）

本附例拆解 `neb` 内部三条最关键的数值机制：IDPP 距离插值 [2]、能量权重改进切线以及自适应弹簧系数。

### 核心方程

给定路径分数 $s\in[0,1]$，IDPP 先线性插值每对原子 $(a,b)$ 的目标距离，再用带 $d^{-4}$ 权重的代价函数惩罚近距冲突（$d_{\rm cut} = 1.00\times 10^{-4}$ Å）：

$$
d_{ab}^*(s)=(1-s)d_{ab}^{(0)}+s d_{ab}^{(1)}
$$ (eq-idpp-target)

$$
\mathcal L(s)=\frac12\sum_{a<b}\frac{[d_{ab}(s)-d_{ab}^*(s)]^2}{\max(d_{ab}(s),d_{\rm cut})^4}
$$ (eq-idpp)

令 $\Delta = d - d^*$，单对径向导数（单位 Å⁻³）为：

$$
\frac{\partial\mathcal L_{ab}}{\partial d}=
\begin{cases}
\Delta d^{-4}(1-2\Delta/d),&d>d_{\rm cut},\\
\Delta d_{\rm cut}^{-4},&0<d<d_{\rm cut}.
\end{cases}
$$ (eq-idpp-radial-grad)

切回真实势能面后，在极值附近用前后绝对能差的较大值 $d_E^{\max}$ 与较小值 $d_E^{\min}$ 加权前后弦向量 $\tau^\pm$，消除扭结振荡（前一像能量低于后一像时如下式，反之交换权重）：

$$
\tau=d_E^{\max}\tau^++d_E^{\min}\tau^-
$$ (eq-neb-tangent-ext)

若启用自适应弹簧，则在高于端点参考能 $E_{\rm ref}$ 的高能区自动增强弹簧刚度以加密鞍点附近像点（$D_E=\max(E_{\max}-E_{\rm ref},10^{-6}\ {\rm eV})$）：

$$
k_i=
\begin{cases}
k_{\max}-(k_{\max}-k_{\min})(E_{\max}-E_i)/D_E, & E_i>E_{\rm ref},\\
k_{\min}, & E_i\le E_{\rm ref}.
\end{cases}
$$ (eq-neb-adaptive-k)

### 精简操作步骤

本附例改用 `optimizer_type = "quickmin"`、`image_count = 3`、`adaptive_springs = false`；完整 JSON/CLI/API 结构同第 3 节，自动化调用读取 [task.json](../../examples/calculation_modes/neb_idpp-quickmin/task.json) 或用 `canvas --template neb --format json` 配合 `--validate-only`。进入目录保存 `tutorial.in` 后执行 `canvas --run tutorial.in --result-file receipt.json`：

```bash
cd examples/calculation_modes/neb_idpp-quickmin
```

```ini
[SYSTEM]
task_type = 'neb'
input_structure = 'initial.extxyz'
pbc_dimension = 0
resume_calc = false
output_prefix = 'result'

[POTENTIAL]
potential_type = 'mace'
potential_file = '../../../models/mace-mh-1.model'
dataset_type = 'omol'
compute_device = 'cpu'
tensor_dtype = 'float64'

[NEB]
final_structure = 'final.extxyz'
image_count = 3
climb_image = true
climb_min_iters = 0
interp_method = 'idpp'
use_mic = false
adaptive_springs = false
force_tol = 0.03
max_iters = 25
spring_constant = 1.0
run_vibrational = false
optimizer_type = 'quickmin'
```

运行时按像序核对 `Delta_E` 与 `MaxF_perp`，确认最高像形成明显单峰后再读取势垒；定量分析与 NH₃ 对照以本章主算例为准。

<!-- tutorial-calls:end -->

## 7. 本章思考与上机练习题

1. **解读 `neb_mep.dat` 中爬山像的力特征**\
   打开 neb_mep.dat (本地归档 `benchmark/tutorial_runs/neb_NH3/run01/neb/neb_mep.dat`)，解释为什么 #1、#2 像的 `MaxF_proj` 大于 `MaxF_perp`，而唯有 #3（爬山像）的两列数值严格相等（`8.07e-3 eV/Å`）。

   *验收思路*：普通像的投影力包含切向弹簧力，故 `MaxF_proj >= MaxF_perp`；爬山像撤掉了弹簧力且切向真实力仅反转符号，范数与原受力相同。

2. **核验反应能与镜像对称性**\
   根据 `neb_mep.dat` 计算正向能垒、反向能垒与反应能，并检查 #1/#5 与 #2/#4 的反应坐标间距是否对称。

   *验收思路*：正/反能垒均为 `0.20 eV`（`19.27 kJ/mol`），反应能 `0.00 eV`，符合 NH₃ 两个镜像等价伞形构型。

3. **加密中间像数量（`5 → 7`）**\
   复制 `examples/neb_NH3/manual/` 到新目录，将 `image_count` 改为 `7` 并更换 `output_prefix` 运行。对比峰顶形状、收敛步数和最终能垒。

   *验收思路*：观察总像数变为 `9`（含两端点）后，能垒变化幅度是否很小，同时峰顶两侧采样更密。

4. **判断何时必须开启或关闭 `use_mic`**\
   分别针对（a）孤立 NH₃ 分子反转、（b）fcc Al 超胞中单个空位跳跃，说明 `pbc_dimension` 与 `use_mic` 的正确组合及误设后果。

   *验收思路*：（a）`pbc_dimension = 0`、`use_mic = false`；（b）`pbc_dimension = 3`、`use_mic = true`（否则跨周期边界的原子会错误横穿整胞）。

5. **为何能量曲线“看起来很平滑”仍不算确认过渡态？**\
   给出两项在 CI-NEB 收敛之后仍然建议执行的物理验证。

   *验收思路*：一是核查候选鞍点（`neb_ts_poscar.vasp`）的振动本征值是否恰有 **1 个虚频**且对应反应坐标方向；二是用 `relax` 沿虚频正负小扰动确认确实分别滑回 IS 和 FS。

6. **区分经典势垒与量子隧穿劈裂**\
   为什么本章算出的 `0.20 eV` 不能直接与实验测得的 NH₃ 微波反转频率（约 `23.79 GHz`）简单按玻尔兹曼因子互换？

   *验收思路*：指出轻原子 H 存在显著零点振动能（ZPE）与量子隧穿效应，微波谱直接反映双势阱基态分裂而非经典过垒活化能。

## 参考文献

1. G. Henkelman, B. P. Uberuaga, and H. Jónsson, *A climbing image nudged elastic band method for finding saddle points and minimum energy paths*, J. Chem. Phys. **113**, 9901–9904 (2000).
2. S. Smidstrup, A. Pedersen, K. Stokbro, and H. Jónsson, *Improved initial guess for minimum energy path calculations*, J. Chem. Phys. **140**, 214106 (2014).
