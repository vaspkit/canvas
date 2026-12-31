# 17 · Ar 单点能量、力和应力

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`single_point` · 等级：Tier 2 专题参考 · 算例：`examples/single_point_Ar`**

## 1. 功能用途与适用场景

在投入耗时的结构弛豫、分子动力学或声子有限位移之前，最省时间的习惯是先对单帧构型做一次 `single_point` **冒烟测试**：几毫秒内即可核实势函数文件能否加载、元素顺序与原子单位是否正确、周期像有没有越界，以及受力符号和应力张量定义是否符合你的预期。

本主例用最干净的一对 Ar 原子（间距 `3.75 Å`，置于 `15.00 Å` 周期立方盒中）配 Lennard–Jones（LJ）势，演示如何用手算解析公式逐位核对能量与力；章末附例则切换到带三体键角项的 Stillinger–Weber（SW）势与变形 Si 晶胞，说明不同势函数切换时需要注意的物理边界。

```{tabularcolumns} \X{28}{100}\X{28}{100}\X{44}{100}
```

| 你的核查需求 | 推荐用法 | 重点关注的回执量 |
| --- | --- | --- |
| 新势函数首次接入/排查报错 | `single_point` 单帧冒烟 | `data.tasks[0].scalars.energy`、力数组与加载日志 |
| 核对符号、单位与周期像截断 | LJ 双原子解析基准（本主例） | 手算 $U(r)$、$F_r$ 与周期盒尺寸改变后的应力/virial |
| 多体共价势或外加应变张量检查 | SW 变形 Si（见章末附例） | 总能、残余力与对称晶胞的应力张量 |
| 需要批量评估多帧轨迹的误差 | 改用 `train` / 推理工具 | 逐帧 parity 统计，不要用单一构型代替回归评估 |

## 2. 算法原理与符号约定

本主例采用**截断处能量平移**的 Lennard–Jones 对势。对于距离 $r < r_c$ 的原子对，势能写为：

$$
U(r)=4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12}-\left(\frac{\sigma}{r}\right)^6\right]-U_{\mathrm{LJ}}(r_c)
$$ (eq-shifted)

超出截断半径 $r_c$ 时能量贡献严格为零。因为平移常数 $-U_{\mathrm{LJ}}(r_c)$ 对坐标的导数为零，截断内的径向力仍由 $-\nabla U$ 给出。约定从原子 $j$ 指向原子 $i$ 的方向为正，径向力为：

$$
F_r=\frac{24\varepsilon}{r}\left[2\left(\frac{\sigma}{r}\right)^{12}-\left(\frac{\sigma}{r}\right)^6\right]
$$ (eq-lj-force)

**两个容易忽略的细节**：
1. 在势能极小点 $r_{\min} = 2^{1/6}\sigma \approx 3.82$ Å 处，排斥项与吸引项精确抵消（$F_r = 0$）。当 $r < r_{\min}$ 时 $F_r > 0$（相互推开）；当 $r > r_{\min}$ 时 $F_r < 0$（相互吸引）。
2. 仅平移能量**不能**消除截断处 $r = r_c$ 的力跳变。若用于高精度动力学，应选足够大的 $r_c$ 或改用带力平移/光滑开关的势函数。
3. 能量单位为 `eV`，力单位为 `eV/Å`；应力由 virial 除以晶胞体积 $V$ 得到。对带大真空间距的“分子-in-box”构型，改变盒子大小会直接稀释应力，因此排查周期像时应优先对照**力和 virial**。

## 3. 操作步骤

### 3.1 输入文件与说明

从项目根目录进入算例目录；配置见[同例 JSON](../../examples/single_point_Ar/manual/task.json)和[同例 INI](../../examples/single_point_Ar/manual/task.in)，结构见[initial.POSCAR](../../examples/single_point_Ar/initial.POSCAR)。`single_point` 本身没有专属物理子节参数（JSON 中 `"single_point": {}`），全部控制量都在 `[SYSTEM]`、`[POTENTIAL]` 与 `[EXECUTION]` 中。

```bash
cd examples/single_point_Ar/manual
```

<!-- primary-four:start -->

### 3.2 INI 调用

将以下输入保存为 `task.in`，或使用算例目录中的同名文件。

```ini
[SYSTEM]
task_type = 'single_point'
input_structure = '../initial.POSCAR'
output_prefix = 'run'

[POTENTIAL]
potential_type = 'lj'
lj_epsilon = 0.01032
lj_sigma = 3.405
lj_cutoff = 5.5

[EXECUTION]
cpu_threads = None
num_workers = 1
inference_batch = 1
```

```bash
canvas task.in --result-file receipt.json
```

### 3.3 直接命令行

```bash
canvas --task single_point \
  '--system.input-structure="../initial.POSCAR"' \
  '--system.output-prefix="run"' \
  '--potential.potential-type="lj"' \
  --potential.lj-epsilon=0.01032 \
  --potential.lj-sigma=3.405 \
  --potential.lj-cutoff=5.5 \
  --execution.cpu-threads=null \
  --execution.num-workers=1 \
  --execution.inference-batch=1 \
  --result-file receipt.json
```

### 3.4 JSON 调用

```json
{
  "schema_version": "1.0",
  "system": {
    "task_type": "single_point",
    "input_structure": "../initial.POSCAR",
    "output_prefix": "run"
  },
  "potential": {
    "potential_type": "lj",
    "lj_epsilon": 0.01032,
    "lj_sigma": 3.405,
    "lj_cutoff": 5.5
  },
  "single_point": {},
  "execution": {"cpu_threads": null, "num_workers": 1, "inference_batch": 1}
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
    'single_point',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    system={'input_structure': '../initial.POSCAR', 'output_prefix': 'run'},
    potential={'potential_type': 'lj',
     'lj_epsilon': 0.01032,
     'lj_sigma': 3.405,
     'lj_cutoff': 5.5},
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
)
print(result["status"])
```

<!-- primary-four:end -->

## 4. 输出文件与回执定位

`single_point` 不生成复杂多阶段摘要目录，核心标量与数组索引直接写入 `receipt.json`：

```{tabularcolumns} \X{36}{100}\X{64}{100}
```

| 回执字段 | 含义与检查要点 |
| --- | --- |
| `data.tasks[0].scalars.energy` | 该构型总势能（eV），先检查量级与符号是否合理 |
| `data.tasks[0].arrays` | 列出原子力（eV/Å）、应力张量与 virial 在结果 NPZ 文件中的键名 |
| 关联 NPZ 数组文件 | 核对两原子受力是否满足牛顿第三定律（$\mathbf{F}_1 + \mathbf{F}_2 = \mathbf{0}$） |

## 5. 结果分析与手算复核

把本例参数（$\varepsilon = 0.01032$ eV、$\sigma = 3.405$ Å、$r_c = 5.50$ Å、$r = 3.75$ Å）直接代入 {eq}`eq-shifted` 和 {eq}`eq-lj-force` 做一次独立手算：

1. **能量核对**：$U_{\mathrm{LJ}}(3.75) \approx -1.02 \times 10^{-2}$ eV，$U_{\mathrm{LJ}}(5.50) \approx -2.19 \times 10^{-3}$ eV，相减得截断平移势能 **$-7.98 \times 10^{-3}$ eV**。
2. **力大小与方向核对**：由于 $r = 3.75$ Å 小于极小点 $3.82$ Å，原子处于**弱排斥区**。沿 Ar–Ar 连线，两原子受力大小相等、方向相反，各为 **$\mp 4.47 \times 10^{-3}$ eV/Å**，合力为零。
3. **周期像边界核对**：盒子边长 `15.00 Å`，半盒长 `7.50 Å > r_c = 5.50 Å`，因此不存在周期镜像二次相互作用；应力按 $15.00^3 = 3375.00$ Å³ 的立方晶胞体积归一。

需要查看四入口实算记录时，请参阅 single_point_Ar 实算说明 (本地归档 `benchmark/documentation/tutorials/primary-cases/single_point_Ar/README.md`)。同时要区分“内部回归自洽”与“物理势精度”：双原子 Ar 算例只负责检验代码对 LJ 公式、周期边界与单位换算的执行，并不代表 LJ 足以精确描述真实高压或低温固态 Ar。

## 6. 常见排错

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 直接改法 |
| --- | --- | --- |
| 放大真空盒后应力变小好几倍 | 应力定义为 virial 除以总晶胞体积 | 排查孤立分子/团簇时改看力与 virial，不要盲目比较应力 |
| 改变截断后能量突然跳跃一大截 | `lj_cutoff` 缩小导致未截断的吸引尾被切掉，或平移基准 $U_{\mathrm{LJ}}(r_c)$ 改变 | 比较能量时必须固定同一组 $(\varepsilon, \sigma, r_c)$；做势能曲线避免 $r_c < 2.5\sigma$ |
| 盒子太小时力不再满足预期解析值 | 周期半盒长小于 `lj_cutoff`，原子开始感受到自身的周期镜像 | 增大晶胞使 $L/2 > r_c$，或按开边界（`pbc_dimension = 0`）单独建模 |

<!-- tutorial-calls:start 0:examples/mode_validation/sw_Si/task.json -->

## 附例 · 变形 Si 的 Stillinger–Weber 单点计算

从惰性气体的纯二体 LJ 切换到共价半导体 Si 时，必须引入键角惩罚才能稳定四面体配位。Stillinger–Weber（SW）势把总能量拆为二体项与三体项：

$$
E=\sum_{i<j}\phi_2(r_{ij})+\sum_i\sum_{j<k;\,j,k\ne i}\phi_3(r_{ij},r_{ik},\theta_{jik})
$$ (eq-sw)

其中角度因子在理想金刚石四面体角 $\theta_0 = \arccos(-1/3) \approx 109.47^\circ$ 处严格归零：

$$
g(\theta)=\left(\cos\theta+\tfrac13\right)^2
$$ (eq-sw-angle)

### 与 Ar LJ 主例的配置差异

```{tabularcolumns} \X{24}{100}\X{24}{100}\X{24}{100}\X{28}{100}
```

| 字段 | 主例 `single_point_Ar` | 本附例 `sw_Si` | 物理意义 |
| --- | --- | --- | --- |
| `input_structure` | `../initial.POSCAR`（Ar2） | `POSCAR`（变形 Si 晶胞） | 从气相二体转向周期共价晶体 |
| `potential_type` | `"lj"` | `"sw"` | 引入三体键角项 |
| 势参数字段 | `lj_epsilon` / `lj_sigma` / `lj_cutoff` | `potential_file = "Si.sw"` | 读取外部 SW 参数表 |

进入 [task.json](../../examples/mode_validation/sw_Si/task.json) 所在目录后直接运行（如需完整 INI/CLI/Python 模板可执行 `canvas --template single_point`）：

```bash
cd examples/mode_validation/sw_Si
canvas --run task.json --result-file receipt.json
```

**结果判读**：归档变形 Si 晶胞的 SW 总势能为 **−34.62 eV/胞**。使用 SW 等经验势时，绝对能量只在**同一套 `.sw` 参数文件与同一原子数**之间可比；因晶胞已被施加变形，还应同时查看应力张量非对角分量和原子净力是否符合对称性预期。

<!-- tutorial-calls:end -->

## 7. 练习题

1. **跨越极小点的力学符号翻转**\
   在工作副本中把两个 Ar 原子间距分别改为 `3.60 Å`、`3.82 Å` 和 `4.20 Å`，保持 `lj_cutoff = 5.5` Å 重跑 `single_point`，记录能量与沿键方向的力。

   *验收思路*：`3.60 Å` 处为正（排斥），`3.82 Å` 附近力接近零且能量达最低点（约 $-1.03 \times 10^{-2} - (-2.19 \times 10^{-3}) \approx -8.13 \times 10^{-3}$ eV），`4.20 Å` 处反号为负（吸引）。

2. **核查平移项对力的零贡献**\
   把 `lj_cutoff` 从 `5.5` 改为 `8.5` Å（仍需增大晶胞使 $L/2 > 8.5$ Å）再运行一次 `r = 3.75 Å`，比较总能量变化和原子力变化。

   *验收思路*：能量会因 $-U_{\mathrm{LJ}}(r_c)$ 变小而明显更负，但原子力在截断内应保持 `±4.47 × 10^-3 eV/Å` 不变，直接印证常数平移不影响梯度。

3. **周期镜像污染实验**\
   把立方晶胞边长从 `15.00 Å` 压到 `9.00 Å`（此时半盒长 `4.50 Å < lj_cutoff = 5.50 Å`），观察能量与力如何偏离孤立 Ar 对解析值。

   *验收思路*：沿键方向两原子不仅通过 `3.75 Å` 直接相互作用，还会看到 `9.00 - 3.75 = 5.25 Å < 5.50 Å` 的周期像吸引尾，使能量和力同时偏移。

4. **盒体积与应力缩放检查**\
   在保持 `r = 3.75 Å` 不变的情况下把晶胞边长从 `15.00 Å` 放大到 `20.00 Å`，读取 NPZ 中的 virial 和 stress 张量，计算二者的比值。

   *验收思路*：virial 应保持不变，而 stress 按体积比 $(15.00 / 20.00)^3 \approx 0.42$ 倍缩小。

5. **SW 理想四面体角验算**\
   对照 `eq-sw-angle`，解释为什么处于理想金刚石晶格（无剪切畸变）的 Si 晶胞中三体能量项为零，而一旦施加剪切应变三体能量立刻变为正值。

   *验收思路*：理想金刚石键角严格为 $\arccos(-1/3)$，使 $(\cos\theta + 1/3)^2 = 0$；剪切变形破坏四面体角对称性后，三体惩罚平方项必然严格大于零，提供抵抗剪切的刚度。

## 参考文献

1. J. E. Lennard-Jones, "On the determination of molecular fields. II. From the equation of state of a gas," *Proc. R. Soc. Lond. A* **106**, 463–477 (1924).
2. F. H. Stillinger and T. A. Weber, "Computer simulation of local order in condensed phases of silicon," *Phys. Rev. B* **31**, 5262–5271 (1985).
