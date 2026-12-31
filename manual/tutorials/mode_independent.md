# 计算模式实操 · 独立结果对照

[直接 CLI、JSON 与 Python API](entry_points.md)给出同一算例的三种调用。

从下面指定的 `examples/mode_validation/` 子目录运行命令。输入结构、
势文件或归档数组均随算例提供。表中给出便于阅读的两位小数，数量级很小的
误差用科学计数法表示。计算输入与原始输出保留原精度。

::: {note}
**Tier 3 归档说明**：本章汇总 29 个跨实现/独立参考对照回放（力常数交换、Ar 多优化器、Al/NiAl 点缺陷、石墨/Cu/Cu–Ni 界面与断裂、钴酸锂组成采样与电压、石墨烯反折叠、金刚石三阶弹性与 Al SSCHA 等），保留全部 26 个公式标签与数值解读。
:::

## Si 力常数交换与声子 DOS

在 `examples/mode_validation/ifc_Si` 安装 Phonopy、phono3py 和
h5py 后执行。`POSCAR` 为金刚石 Si 原胞，`SPOSCAR` 是对应有序的
3×3×3 超胞。两个输入张量来自同一 Stillinger–Weber 位移计算。

```bash
python roundtrip.py
python dos.py
```

先打开 `roundtrip.json`。IFC2 经过紧凑和全量 Phonopy 文本、HDF5
以及 CANVAS NPZ 往返，IFC3 经过紧凑和全量 Phono3py HDF5 以及 NPZ
往返。外部读取器核对矩阵元素，重读检查使用同一原胞、超胞和原子顺序。
14 项检查的最大绝对差均为零。IFC3 的文本报告可供查阅，三阶张量的
交换入口使用 HDF5 或 NPZ。

第二步用同一 5×5×5 Γ 中心网格比较五种 DOS 设置。`tetrahedron`
与 `ltm` 共用线性四面体积分。`blochl` 更改投影权重，在该实现中
总 DOS 与线性四面体相同。Gaussian 的 0.25 THz 是标准差，Lorentzian
的 0.25 THz 是半高全宽。两种展宽都在输出的正频区间内按单模面积归一。

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 积分设置 | 积分态数／原胞 | 对独立积分的最大差（THz⁻¹） |
| --- | ---: | ---: |
| Gaussian | 6.00 | $2.22\times10^{-15}$ |
| Lorentzian | 6.00 | $5.11\times10^{-15}$ |
| tetrahedron | 6.00 | $5.81\times10^{-14}$ |
| ltm | 6.00 | $5.81\times10^{-14}$ |
| Blöchl | 6.00 | $5.81\times10^{-14}$ |

打开 DOS 对比数据 JSON。第三列在共享频率上检验积分，参考端使用
SciPy 概率分布或 B 样条累积分布。单独用 Phonopy 核对网格频率，
最大差为 $1.59\times10^{-4}$ THz，零点能相差
$1.26\times10^{-6}$ eV/原胞。这两个误差各自包含不同的数值来源。
Blöchl 的原子投影在这里核对了求和规则。 力常数交换 (本地归档 `benchmark/documentation/tutorials/mode-runs/followup/ifc_Si/roundtrip.json`)

:::{only} latex
```{figure} /_static/results/precision/manual/mode-followup/si_dos.pdf
:width: 86%

Si 的三种总 DOS 曲线。实线为 CANVAS，空心点为共享频率的独立积分。LTM、tetrahedron 和 Blöchl 的总 DOS 重合。
```
:::

:::{only} html
```{figure} /_static/results/manual/mode-followup/si_dos.png
:width: 86%

Si 的三种总 DOS 曲线。实线为 CANVAS，空心点为共享频率的独立积分。
```
:::

## Ar 二聚体的约束优化

进入 `examples/mode_validation/relax_Ar` 执行 `python run.py`。
`POSCAR` 固定第一个 Ar 原子，并仅释放第二个 Ar 原子沿键方向的坐标。
脚本在相同初始键长、Lennard–Jones 势和力阈值
$1.00\times10^{-6}$ eV/Å 下运行 L-BFGS、CG、最速下降、FIRE、
QuickMin、预条件 FIRE 和 FIRE–L-BFGS。

打开该目录的归档结果 JSON。七种设置均到达解析驻点 3.82 Å，
最大距离误差 $1.97\times10^{-5}$ Å。截断平移后的二体势能为
$-8.13\times10^{-3}$ eV。最速下降在首轮 1,500 步内未到阈值，
延长后用 10,288 步收敛。本例检查固定分量和同一势阱内的收敛，
耗时比较限于这条一维路径。 <!-- tutorial-calls:start 16:examples/mode_validation/relax_Ar/cg.json -->

### relax_Ar · cg

共轭梯度把当前负梯度和上一步方向组合，再沿新方向做线搜索。

$$
d_k=-g_k+\beta_k d_{k-1}
$$ (eq-cg)

这里 $g_k$ 是活动自由度的能量梯度。每步都沿负梯度更新对应最速下降极限。

**运行与参数**：操作：`relax`；输入：[cg.json](../../examples/mode_validation/relax_Ar/cg.json)；本例的关键设置为 `relax_mode = "positions"`、`optimizer_type = "cg"`、`force_tol = 1e-06`。；完整四入口模板：`canvas --template relax`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/relax_Ar
canvas --run cg.json --result-file receipt.json
```

**结果与判读**：

用同组优化器归档核对键长：解析驻点为 **3.82 Å**，七种方法最大距离误差为 $1.97\times10^{-5}$ Å。比较本方法的残余力与接受步数，结束标志本身无法衡量迭代效率。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 17:examples/mode_validation/relax_Ar/fire.json -->

### relax_Ar · fire

用式 {eq}`eq-power` 判断速度是否仍沿降能方向，按式 {eq}`eq-fire` 调整速度。到达驻点后用式 {eq}`eq-lj-min` 对照键长。

**运行与参数**：操作：`relax`；输入：[fire.json](../../examples/mode_validation/relax_Ar/fire.json)；本例的关键设置为 `relax_mode = "positions"`、`optimizer_type = "fire"`、`force_tol = 1e-06`。；完整四入口模板：`canvas --template relax`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/relax_Ar
canvas --run fire.json --result-file receipt.json
```

**结果与判读**：

用同组优化器归档核对键长：解析驻点为 **3.82 Å**，七种方法最大距离误差为 $1.97\times10^{-5}$ Å。比较本方法的残余力与接受步数，结束标志本身无法衡量迭代效率。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 18:examples/mode_validation/relax_Ar/fire_lbfgs.json -->

### relax_Ar · fire_lbfgs

FIRE 先抑制初始大力，达到切换条件后用拟牛顿方向细化。两阶段共用式 {eq}`eq-residual` 中适用的物理收敛条件，内部优化器停止时仍须检查末态力。

**运行与参数**：操作：`relax`；输入：[fire_lbfgs.json](../../examples/mode_validation/relax_Ar/fire_lbfgs.json)；本例的关键设置为 `relax_mode = "positions"`、`optimizer_type = "lbfgs"`、`force_tol = 1e-06`。；完整四入口模板：`canvas --template relax`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/relax_Ar
canvas --run fire_lbfgs.json --result-file receipt.json
```

**结果与判读**：

用同组优化器归档核对键长：解析驻点为 **3.82 Å**，七种方法最大距离误差为 $1.97\times10^{-5}$ Å。比较本方法的残余力与接受步数，结束标志本身无法衡量迭代效率。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 19:examples/mode_validation/relax_Ar/lbfgs.json -->

### relax_Ar · lbfgs

L-BFGS 保留有限组位置增量和梯度增量，用它们近似逆 Hessian 对梯度的作用。

$$
d_k=-H_k g_k
$$ (eq-lbfgs)

$$
H_{k+1}(g_{k+1}-g_k)\simeq x_{k+1}-x_k
$$ (eq-secant)

约束自由度不参与更新。线搜索提前停止时，残余力仍可能超过目标。

**运行与参数**：操作：`relax`；输入：[lbfgs.json](../../examples/mode_validation/relax_Ar/lbfgs.json)；本例的关键设置为 `relax_mode = "positions"`、`optimizer_type = "lbfgs"`、`force_tol = 1e-06`。；完整四入口模板：`canvas --template relax`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/relax_Ar
canvas --run lbfgs.json --result-file receipt.json
```

**结果与判读**：

用同组优化器归档核对键长：解析驻点为 **3.82 Å**，七种方法最大距离误差为 $1.97\times10^{-5}$ Å。比较本方法的残余力与接受步数，结束标志本身无法衡量迭代效率。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 20:examples/mode_validation/relax_Ar/precon_fire.json -->

### relax_Ar · precon_fire

以近邻间距 $r_0$ 定标，邻接刚度随距离指数衰减。

$$
w_{ij}=\mu\exp[-A(r_{ij}/r_0-1)]
$$ (eq-exp-pre)

由此构造式 {eq}`eq-precondition` 的矩阵，再按 FIRE 的功率判据调整步长。

**运行与参数**：操作：`relax`；输入：[precon_fire.json](../../examples/mode_validation/relax_Ar/precon_fire.json)；本例的关键设置为 `relax_mode = "positions"`、`optimizer_type = "precon_fire"`、`force_tol = 1e-06`。；完整四入口模板：`canvas --template relax`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/relax_Ar
canvas --run precon_fire.json --result-file receipt.json
```

**结果与判读**：

用同组优化器归档核对键长：解析驻点为 **3.82 Å**，七种方法最大距离误差为 $1.97\times10^{-5}$ Å。比较本方法的残余力与接受步数，结束标志本身无法衡量迭代效率。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 21:examples/mode_validation/relax_Ar/quickmin.json -->

### relax_Ar · quickmin

QuickMin 保留沿力方向且有利于降能的速度分量。对非零力，投影可写为

$$
\mathbf v_\parallel=\max(0,\mathbf v\cdot\hat{\mathbf F})\hat{\mathbf F}
$$ (eq-quickmin)

速度与力反向时清除惯性。迭代步对应优化过程，不能用来解释真实振动周期。

**运行与参数**：操作：`relax`；输入：[quickmin.json](../../examples/mode_validation/relax_Ar/quickmin.json)；本例的关键设置为 `relax_mode = "positions"`、`optimizer_type = "quickmin"`、`force_tol = 1e-06`。；完整四入口模板：`canvas --template relax`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/relax_Ar
canvas --run quickmin.json --result-file receipt.json
```

**结果与判读**：

用同组优化器归档核对键长：解析驻点为 **3.82 Å**，七种方法最大距离误差为 $1.97\times10^{-5}$ Å。比较本方法的残余力与接受步数，结束标志本身无法衡量迭代效率。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 22:examples/mode_validation/relax_Ar/sd.json -->

### relax_Ar · sd

最速下降按当前负梯度更新位置。

$$
x_{k+1}=x_k-\alpha_k\nabla E(x_k)
$$ (eq-sd)

步长过大时需缩短试探步。接近曲率差别较大的极小值时，下降方向可能反复改变。

**运行与参数**：操作：`relax`；输入：[sd.json](../../examples/mode_validation/relax_Ar/sd.json)；本例的关键设置为 `relax_mode = "positions"`、`optimizer_type = "sd"`、`force_tol = 1e-06`。；完整四入口模板：`canvas --template relax`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/relax_Ar
canvas --run sd.json --result-file receipt.json
```

**结果与判读**：

同一 Lennard–Jones 势的解析平衡键长为 **3.82 Å**。最速下降首轮用完 1,500 步仍未达阈值，延长后 10,288 步收敛。将最终键长与解析驻点比较，再以残余力核对停止原因。

<!-- tutorial-calls:end -->

## Al 和 NiAl 的点缺陷

Al 单空位和最近邻双空位均从四原子 FCC 常规胞构建 32 原子参考超胞。
分别进入 `defect_vacancy_Al` 与 `defect_divacancy_Al`，执行 `canvas task.in`。
`sample_defects.json` 给出 0.74 eV 的单空位形成能与 10.37 meV 的双空位
结合能。后者为正，表示相邻空位比无限稀释组合更有利。与同势、同晶胞的
LAMMPS 独立最小化相比，两个差分别为 $2.12\times10^{-9}$ eV 与
$7.13\times10^{-9}$ eV。 独立最小化 (本地归档 `benchmark/defect/Al/n2/lammps/reference.json`)

其他家族从 `examples/mode_validation/defect_families` 运行。
Al 使用 FCC 胞，NiAl 使用 B2 胞。为保留初始缺陷家族，以下输入固定
构型，空位与间隙原子不会在运行中复合。Ni 对 Al 的替位与反位选中了
同一个 B2 晶格位点，因此两行能量相同。

```bash
(cd Al && canvas interstitial.in && canvas dumbbell.in \
  && canvas frenkel.in && canvas cluster.in)
(cd NiAl && canvas substitution.in && canvas antisite.in \
  && canvas schottky.in)
python reference.py
```

最后一步使用 LAMMPS Python 模块和 ASE，逐项重算同一位点几何的
能量，并通过独立原子计数和能量公式检查形成能与结合能。

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 算例 | CANVAS（eV） | LAMMPS（eV） |
| --- | ---: | ---: |
| Al 八面体间隙 | 5.67 | 5.67 |
| Al [100] 哑铃 | 3.72 | 3.72 |
| Al Frenkel 对 | 6.44 | 6.44 |
| Al 三空位团簇 | 2.42 | 2.42 |
| NiAl 替位 | 1.32 | 1.32 |
| NiAl 反位 | 1.32 | 1.32 |
| NiAl Schottky 对 | 3.07 | 3.07 |

固定几何形成能最大差小于 $4.00\times10^{-13}$ eV。NiAl 替位和反位
输入使用显式储库能量，表中数值随储库选择改变。Schottky 对按主体
化学计量扣除一个 NiAl 单元。 <!-- tutorial-calls:start 1:examples/mode_validation/defect_divacancy_Al/task.json -->

### defect_divacancy_Al

双空位移除两个相同元素的原子。若把正值定义为结合有利，可用相同超胞和参考下的单空位形成能比较。

$$
E_b=2E_f(V)-E_f(V_2)
$$ (eq-divac)

储库项相消。独立空位和相邻空位必须采用相同的弛豫条件。

**运行与参数**：操作：`defect`；输入：[task.json](../../examples/mode_validation/defect_divacancy_Al/task.json)；本例的关键设置为 `defect_type = "divacancy"`、`force_tol = 0.0001`。；完整四入口模板：`canvas --template defect`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/defect_divacancy_Al
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

用同一组成的完美晶胞和缺陷晶胞作参照，核对化学势及原子数修正。形成能应在相同缺陷浓度和弛豫约束下比较。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 2:examples/mode_validation/defect_families/Al/cluster.json -->

### defect_families · cluster

把团簇的所有增删原子合并为式 {eq}`eq-defect` 中的成分变化。比较孤立缺陷之和与团簇的形成能时须保留每种缺陷的重数。

$$
E_b=\sum_\alpha n_\alpha E_f^\alpha-E_f^{\mathrm{cluster}}
$$ (eq-cluster)

**运行与参数**：操作：`defect`；输入：[cluster.json](../../examples/mode_validation/defect_families/Al/cluster.json)；本例的关键设置为 `defect_type = "cluster"`。；完整四入口模板：`canvas --template defect`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/defect_families/Al
canvas --run cluster.json --result-file receipt.json
```

**结果与判读**：

用同一组成的完美晶胞和缺陷晶胞作参照，核对化学势及原子数修正。形成能应在相同缺陷浓度和弛豫约束下比较。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 3:examples/mode_validation/defect_families/Al/dumbbell.json -->

### defect_families · dumbbell

哑铃中心两侧放置一对原子。若间距为 $d$、轴向为单位向量 $\hat n$，初始坐标为

$$
\mathbf r_\pm=\mathbf r_0\pm\tfrac12d\hat n
$$ (eq-dumbbell)

相对原位点净增加一个同种原子，按式 {eq}`eq-defect` 扣除一个原子的化学势。

**运行与参数**：操作：`defect`；输入：[dumbbell.json](../../examples/mode_validation/defect_families/Al/dumbbell.json)；本例的关键设置为 `defect_type = "dumbbell"`。；完整四入口模板：`canvas --template defect`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/defect_families/Al
canvas --run dumbbell.json --result-file receipt.json
```

**结果与判读**：

用同一组成的完美晶胞和缺陷晶胞作参照，核对化学势及原子数修正。形成能应在相同缺陷浓度和弛豫约束下比较。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 4:examples/mode_validation/defect_families/Al/frenkel.json -->

### defect_families · frenkel

Frenkel 对将同种原子从晶格位移至间隙位，成分不变。

$$
E_f^{\mathrm{Fr}}=E_{\mathrm{pair}}-E_{\mathrm{host}}
$$ (eq-frenkel)

与孤立空位、间隙形成能之和的差异还包含缺陷间相互作用。

**运行与参数**：操作：`defect`；输入：[frenkel.json](../../examples/mode_validation/defect_families/Al/frenkel.json)；本例的关键设置为 `defect_type = "frenkel"`。；完整四入口模板：`canvas --template defect`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/defect_families/Al
canvas --run frenkel.json --result-file receipt.json
```

**结果与判读**：

用同一组成的完美晶胞和缺陷晶胞作参照，核对化学势及原子数修正。形成能应在相同缺陷浓度和弛豫约束下比较。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 5:examples/mode_validation/defect_families/Al/interstitial.json -->

### defect_families · interstitial

插入一个额外原子，原子库向体系提供该元素。

$$
E_f^{i}=E_{\mathrm{host}+i}-E_{\mathrm{host}}-\mu_i
$$ (eq-interstitial)

不同间隙构型间的能差可在相同化学势下直接比较。

**运行与参数**：操作：`defect`；输入：[interstitial.json](../../examples/mode_validation/defect_families/Al/interstitial.json)；本例的关键设置为 `defect_type = "interstitial"`。；完整四入口模板：`canvas --template defect`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/defect_families/Al
canvas --run interstitial.json --result-file receipt.json
```

**结果与判读**：

用同一组成的完美晶胞和缺陷晶胞作参照，核对化学势及原子数修正。形成能应在相同缺陷浓度和弛豫约束下比较。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 6:examples/mode_validation/defect_families/NiAl/antisite.json -->

### defect_families · antisite

交换两个子晶格上的异种原子形成反位对时，式 {eq}`eq-defect` 的储库项抵消。若只替换一个位点，必须按式 {eq}`eq-substitution` 处理成分变化。

**运行与参数**：操作：`defect`；输入：[antisite.json](../../examples/mode_validation/defect_families/NiAl/antisite.json)；本例的关键设置为 `defect_type = "antisite"`。；完整四入口模板：`canvas --template defect`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/defect_families/NiAl
canvas --run antisite.json --result-file receipt.json
```

**结果与判读**：

用同一组成的完美晶胞和缺陷晶胞作参照，核对化学势及原子数修正。形成能应在相同缺陷浓度和弛豫约束下比较。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 7:examples/mode_validation/defect_families/NiAl/schottky.json -->

### defect_families · schottky

当化学计量比为 1 比 1 时，移走一对不同元素，用体相每化学式能量作参考。

$$
E_f=E_{\mathrm{def}}-\frac{N-2}{N}E_{\mathrm{host}}
$$ (eq-schottky)

这里 $N$ 是完整超胞的原子数。

**运行与参数**：操作：`defect`；输入：[schottky.json](../../examples/mode_validation/defect_families/NiAl/schottky.json)；本例的关键设置为 `defect_type = "schottky"`。；完整四入口模板：`canvas --template defect`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/defect_families/NiAl
canvas --run schottky.json --result-file receipt.json
```

**结果与判读**：

用同一组成的完美晶胞和缺陷晶胞作参照，核对化学势及原子数修正。形成能应在相同缺陷浓度和弛豫约束下比较。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 8:examples/mode_validation/defect_families/NiAl/substitution.json -->

### defect_families · substitution

用元素 $B$ 替代元素 $A$，体系失去一个 $A$ 并增加一个 $B$。

$$
E_f=E_{\mathrm{sub}}-E_{\mathrm{host}}+\mu_A-\mu_B
$$ (eq-substitution)

化学势的选择影响形成能，报告时需说明元素参考态。

**运行与参数**：操作：`defect`；输入：[substitution.json](../../examples/mode_validation/defect_families/NiAl/substitution.json)；本例的关键设置为 `defect_type = "substitution"`。；完整四入口模板：`canvas --template defect`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/defect_families/NiAl
canvas --run substitution.json --result-file receipt.json
```

**结果与判读**：

用同一组成的完美晶胞和缺陷晶胞作参照，核对化学势及原子数修正。形成能应在相同缺陷浓度和弛豫约束下比较。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 9:examples/mode_validation/defect_vacancy_Al/task.json -->

### defect_vacancy_Al

从单质体相移除一个原子，以完整超胞每原子能量为化学势。

$$
E_f^v=E_{N-1}-\frac{N-1}{N}E_N
$$ (eq-vacancy)

比较固定几何和弛豫几何时保持晶胞边界一致。

**运行与参数**：操作：`defect`；输入：[task.json](../../examples/mode_validation/defect_vacancy_Al/task.json)；本例的关键设置为 `defect_type = "vacancy"`、`force_tol = 0.0001`。；完整四入口模板：`canvas --template defect`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/defect_vacancy_Al
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

用同一组成的完美晶胞和缺陷晶胞作参照，核对化学势及原子数修正。形成能应在相同缺陷浓度和弛豫约束下比较。

<!-- tutorial-calls:end -->

## 石墨片层、Cu 解理和 Cu/Ni 界面

每个子目录均执行 `canvas task.in`。石墨使用刚性 AB 片层及
相同 LJ 参数，沿层间法向分离。`sample_surface.json` 中的
`group_ids` 决定哪些层随位移移动，`work_j_m2` 以初始堆叠为参照，
按界面面积归一。

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 子目录 | 几何与操作 | 功（mJ/m²） |
| --- | --- | ---: |
| `surface_binding_C` | 两层分开，结合 | 80.83 |
| `surface_cleavage_C` | 四层从中央分开，解理 | 87.34 |
| `surface_exfoliation_C` | 从四层剥离最外一层 | 84.08 |

与独立 LAMMPS 刚性扫描相比，三种功的误差均小于
$5.00\times10^{-10}$ J/m²。功的差异来自分离后各片层组保留的相互作用。
该 LJ 算例的用途是核查分组、牵引和面积归一。 层间扫描的独立输出 (本地归档 `benchmark/surface/README.md`)

进入 `fracture_relaxed_Cu` 和 `fracture_adaptive_Cu`。
两个输入均在 12 层 Cu(001) 中每侧固定外部 5 层。打开
`sample_fracture.json` 的 `curves.clean`。固定步长为 1.00 Å，
取到的峰值为 18.26 GPa，自适应在加载过程中细分并取到 22.81 GPa。
同一位移下与独立 LAMMPS 弛豫的牵引最大差分别为
$1.92\times10^{-4}$ GPa 和 $1.57\times10^{-3}$ GPa。两条曲线的解理功
均为 4.00 J/m²。读峰值时也读采样间距和 `step_events`。 固定与自适应差异 (本地归档 `benchmark/documentation/tutorials/mode-runs/followup/archive-comparisons.json`)

:::{only} latex
```{figure} /_static/results/precision/manual/mode-followup/cu_traction.pdf
:width: 86%

Cu(001) 牵引与张开位移。实线为 CANVAS 的受约束计算，空心点为同位移的 LAMMPS 独立弛豫。
```
:::

:::{only} html
```{figure} /_static/results/manual/mode-followup/cu_traction.png
:width: 86%

Cu(001) 牵引与张开位移。空心点为同位移的 LAMMPS 独立弛豫。
```
:::

`interface_relaxed_CuNi` 的 `sample_interface.json` 给出四个平移注册。
零平移黏附功为 5.11 J/m²，独立比较的最大绝对差为
$4.21\times10^{-8}$ J/m²。`segregation_relaxed_CuNi` 的
`sample_segregation.json` 以位点 31 为零，位点 1 的 Ni 偏析能为
−16.18 meV，18 个位点的最大差为 $5.69\times10^{-7}$ eV。
若报告显示 `cutoff_stationary`，应同时读取两侧力和切向残差。 黏附与偏析的力残差 (本地归档 `benchmark/interface_segregation_20261212/README.md`)

<!-- tutorial-calls:start 10:examples/mode_validation/fracture_adaptive_Cu/task.json -->

### fracture_adaptive_Cu

按式 {eq}`eq-traction-opening` 在牵引变化快的区间加密位移点。比较峰值时检查峰的两侧都有采样点，避免把窗口端点误当峰值。

**运行与参数**：操作：`fracture`；输入：[task.json](../../examples/mode_validation/fracture_adaptive_Cu/task.json)；本例的关键设置为 `force_tol = 0.0001`。；完整四入口模板：`canvas --template fracture`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/fracture_adaptive_Cu
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

自适应步进取到峰值 **22.81 GPa**，高于固定步长的 **18.26 GPa**；两条曲线的解理功均为 **4.00 J/m²**。位移细分主要改善峰值采样。对齐位移后的 LAMMPS 最大牵引差为 $1.57\times10^{-3}$ GPa。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 11:examples/mode_validation/fracture_relaxed_Cu/task.json -->

### fracture_relaxed_Cu

在每个给定开度下优化允许弛豫的自由度，再按式 {eq}`eq-opening` 计算能量增量。原子重构可能使相邻开度落在不同局部极小值。

**运行与参数**：操作：`fracture`；输入：[task.json](../../examples/mode_validation/fracture_relaxed_Cu/task.json)；本例的关键设置为 `force_tol = 0.0001`。；完整四入口模板：`canvas --template fracture`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/fracture_relaxed_Cu
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

固定 1.00 Å 步长的离散牵引峰为 **18.26 GPa**，与同位移的 LAMMPS 最大牵引差为 $1.92\times10^{-4}$ GPa。自适应轨迹取到 **22.81 GPa**，比较时须同时报告位移采样步长。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 12:examples/mode_validation/interface_relaxed_CuNi/task.json -->

### interface_relaxed_CuNi

按式 {eq}`eq-adhesion` 对比同一面内应变下的接触和分离参考。弛豫引起的界面间距变化会同时影响接触能和黏附功。

**运行与参数**：操作：`interface`；输入：[task.json](../../examples/mode_validation/interface_relaxed_CuNi/task.json)；本例的关键设置为 `force_tol = 1e-05`。；完整四入口模板：`canvas --template interface`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/interface_relaxed_CuNi
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

零平移黏附功为 **5.11 J/m²**。四个平移注册与归档独立计算的最大绝对差为 $4.21\times10^{-8}$ J/m²。应以相同法向间隙及公共面内晶胞比较注册间的差别。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 23:examples/mode_validation/segregation_relaxed_CuNi/task.json -->

### segregation_relaxed_CuNi

按式 {eq}`eq-seg` 逐个比较弛豫后的位点。每个位点应使用相同的固定层和弛豫阈值，以免把约束差异计入偏析能。

**运行与参数**：操作：`segregation`；输入：[task.json](../../examples/mode_validation/segregation_relaxed_CuNi/task.json)；本例的关键设置为 `force_tol = 0.0001`。；完整四入口模板：`canvas --template segregation`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/segregation_relaxed_CuNi
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

以位点 31 为参考，位点 1 的 Ni 偏析能为 **−16.18 meV**。18 个位点的独立对照最大差为 $5.69\times10^{-7}$ eV。负号表示在此约束下，Ni 更倾向位点 1。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 24:examples/mode_validation/surface_binding_C/task.json -->

### surface_binding_C

逐层增大间隔，各间隙共同贡献能量变化。按实际分开的界面数 $n$ 归一。

$$
W(d)=\frac{E(d)-E(0)}{nA}
$$ (eq-layer-binding)

应检查大间隔端是否形成平台，避免把有限分离距离的残余相互作用忽略。

**运行与参数**：操作：`surface`；输入：[task.json](../../examples/mode_validation/surface_binding_C/task.json)；本例的关键设置为 `surface_type = "binding"`。；完整四入口模板：`canvas --template surface`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/surface_binding_C
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

归档读数为两层分开，结合。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 25:examples/mode_validation/surface_cleavage_C/task.json -->

### surface_cleavage_C

将层堆垛沿指定切口分成两组，分别刚性移动。用式 {eq}`eq-layer-binding` 归一，只有被打开的界面计入分母。

**运行与参数**：操作：`surface`；输入：[task.json](../../examples/mode_validation/surface_cleavage_C/task.json)；本例的关键设置为 `surface_type = "cleavage"`。；完整四入口模板：`canvas --template surface`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/surface_cleavage_C
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

归档读数为四层从中央分开，解理。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 26:examples/mode_validation/surface_exfoliation_C/task.json -->

### surface_exfoliation_C

剥离最外层并保持其余层的相对间距。按式 {eq}`eq-layer-binding` 比较分离后的能量差，参考为原始堆垛。

**运行与参数**：操作：`surface`；输入：[task.json](../../examples/mode_validation/surface_exfoliation_C/task.json)；本例的关键设置为 `surface_type = "exfoliation"`。；完整四入口模板：`canvas --template surface`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/surface_exfoliation_C
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

归档读数为从四层剥离最外一层。

<!-- tutorial-calls:end -->

## 钴酸锂的组成采样与插层电压

进入 `battery_LixCoO2`，执行 `canvas --run task.json`。
输入来自同一 DFT 归档的五个组成点及 Li 金属参考。
打开 `sample_battery.json`，先读 `stable_vertices` 再读 `steps`。
独立凸包检查给出 $x=0.25$、0.50、0.75 三点分别高出下凸包
7.16、23.46、6.43 meV/CoO₂。本例得到一个 4.14 V 台阶，加载终态的
容量为 273.84 mAh/g，体积膨胀 2.66%。台阶电压与独立计算在保存
数值吻合。只有进入下凸包的中间相才会增加平衡平台。 原始 DFT 能量及独立凸包 (本地归档 `benchmark/paper_20261215/battery/CoO2.json`)

:::{only} latex
```{figure} /_static/results/precision/manual/mode-followup/lco_hull.pdf
:width: 86%

$\mathrm{Li}_x\mathrm{CoO}_2$ 五个组成点的相对凸包能。空心点由归档 DFT 能量独立求得，蓝线表示凸包能的零点。
```
:::

:::{only} html
```{figure} /_static/results/manual/mode-followup/lco_hull.png
:width: 86%

$\mathrm{Li}_x\mathrm{CoO}_2$ 五个组成点的相对凸包能。空心点由归档 DFT 能量独立求得。
```
:::

<!-- tutorial-calls:start 0:examples/mode_validation/battery_LixCoO2/task.json -->

### battery_LixCoO2

对每个相邻稳定组成使用式 {eq}`eq-battery`，得到相应的电压平台。平台宽度由稳定端点的锂含量差决定，按式 {eq}`eq-capacity` 换算为容量。

**运行与参数**：操作：`battery`；输入：[task.json](../../examples/mode_validation/battery_LixCoO2/task.json)；完整四入口模板：`canvas --template battery`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/battery_LixCoO2
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

三个中间组成均高于下凸包，不能形成新的平衡电压平台。归档容量 **273.84 mAh/g**，体积变化 **2.66%**；台阶电压由同一组 DFT 能量和 Li 金属参照求得。

<!-- tutorial-calls:end -->

## 五种势参数表的单点计算

在 `sw_Si`、`tersoff_Si`、`meam_Cu`、`meam_SiC` 和
`meam_NiAl` 的各自目录执行下列命令：

```bash
canvas --run task.in --result-file result.json
```

读取 `result.json` 的总能及附带 NPZ 的全分量力和应力。
这些输入按原始势文件哈希和 LAMMPS 位移快照生成。该比较保持
晶胞、结构、元素顺序及势参数一致，力按 POSCAR 的元素分组顺序对齐。

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 结构与势 | CANVAS 总能（eV） | LAMMPS 总能（eV） |
| --- | ---: | ---: |
| Si SW | −34.62 | −34.62 |
| Si Tersoff | −36.99 | −36.99 |
| Cu MEAM | −14.14 | −14.14 |
| SiC MEAM | −51.31 | −51.31 |
| NiAl 2NN MEAM | −9.04 | −9.04 |

分量误差和回执 (本地归档 `benchmark/documentation/tutorials/mode-runs/followup/potential-comparisons.json`) · 独立程序的原始数组 (本地归档 `benchmark/phase7a_20261213/paired.json`)

<!-- tutorial-calls:start 13:examples/mode_validation/meam_Cu/task.json -->

### meam_Cu

MEAM 把凝聚能分成局域背景密度的嵌入项和经屏蔽的原子对项。

$$
E=\sum_i F_i(\bar\rho_i)+\frac12\sum_{i\ne j}S_{ij}\phi_{ij}(r_{ij})
$$ (eq-meam)

MEAM 使用分段平滑函数。设 $u=\operatorname{clip}(x,0,1)$。

$$
f_{\rm cut}(x)=[1-(1-u)^4]^2
$$ (eq-meam-cut-smooth)

对 $i,j$ 的邻居对，令 $x_{ijk}=(r_{ik}/r_{ij})^2$、$y_{ijk}=(r_{jk}/r_{ij})^2$，使用可屏蔽邻居 $k$ 的椭圆参数。

$$
C_{ijk}=1+\frac{2(x_{ijk}+y_{ijk}-1)}{1-(x_{ijk}-y_{ijk})^2}.
$$ (eq-meam-elliptic)

只有分母大于 $10^{-14}$ 时这一邻居参与屏蔽。成对径向项和平滑三体因子相乘。

$$
\begin{aligned}
S_{ij}={}& f_{\rm cut}\!\left(\frac{r_c-r_{ij}}{\Delta r}\right)
\prod_{k\ {\rm active}}
f_{\rm cut}\!\left(\frac{C_{ijk}-C_{\min}^{ijk}}
{C_{\max}^{ijk}-C_{\min}^{ijk}}\right) .
\end{aligned}
$$ (eq-meam-screening-product)

$r_c$ 与平滑宽度 $\Delta r$ 用 Å。$C_{\min}$ 和 $C_{\max}$ 由有序三元的元素索引从参数表取出。

经典 EAM 以邻居对中心的密度贡献相加，嵌入能与径向成对能共同决定势能。对于 Finnis–Sinclair 格式，密度贡献可同时依赖中心与邻居的元素。

$$
\rho_i=\sum_{j\ne i} f_{ij}(r_{ij})
$$ (eq-eam-neighbor-density)

求和遍历截断内的实际镜像邻居。零距离自身排除，同一个原胞原子的非零平移镜像可作为邻居。Finnis–Sinclair 密度函数的索引包含接收和来源元素，其他支持的表格可只有来源元素。

$$
E=\sum_i F_i(\rho_i)+\frac12\sum_{i\ne j}\phi_{ij}(r_{ij})
$$ (eq-eam-total-energy)

半计数适用于有序双向求和。源码用半邻居表，每个无序对计一次。若势文件表格存 $r\phi$，读出后先除 $r$ 再相加，嵌入项与成对项均用 eV。 MEAM 把背景密度扩展到含角信息的有效标量 $\bar\rho_i$，并对邻居间相互作用加屏蔽权重 $S_{ij}$。Tersoff 的吸引项改由有向键级调节。

$$
b_{ij}=[1+(\beta_{ij}\zeta_{ij})^{n_{ij}}]^{-1/(2n_{ij})}
$$ (eq-tersoff-bond-order)

Tersoff 的环境量对同一中心 $i$ 的其余邻居 $k$ 求和，排除当前有向键的端点 $j$。记 $f_c^{ijk}$ 为三元表指定的邻居截断函数。

$$
\zeta_{ij}=\sum_{k\ne i,j}f_c^{ijk}(r_{ik})\,
g_{ijk}(\cos\theta_{ijk})\,W_{ijk}(r_{ij}-r_{ik}) .
$$ (eq-tersoff-environment)

用三元表中的 $\gamma,c,d,h$ 构造角权重，$\theta_{ijk}$ 这里指中心 $i$ 上两条键的夹角。

$$
g_{ijk}(x)=\gamma
\left[1+\left(\frac{c}{d}\right)^2
\frac{(h-x)^2}{d^2+(h-x)^2}\right] .
$$ (eq-tersoff-angular)

径向权重在未截幅区间为

$$
W_{ijk}(\Delta r)=
\exp\!\left[(\lambda_3^{ijk}\Delta r)^{m_{ijk}}\right].
$$ (eq-tersoff-radial-asymmetry)

$\lambda_3$ 用 Å⁻¹，指数无量纲。代码把超出数值范围的权重限制到 0 与 $10^{30}$ 之间的保护范围。周期邻居按实际的镜像位点区分。

这是有向键的键级，$n_{ij}>0$。$\beta_{ij}$ 或 $\zeta_{ij}$ 为零时，代码取孤立键极限 $b_{ij}=1$。其余情况下，环境项按 {eq}`eq-tersoff-environment` 求和。

$\bar\rho_i$ 含角向贡献，$S_{ij}$ 描述其他原子对该原子对的屏蔽。比较能量时须保持参数文件和元素映射一致。

**运行与参数**：操作：`single_point`；输入：[task.json](../../examples/mode_validation/meam_Cu/task.json)；完整四入口模板：`canvas --template single_point`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/meam_Cu
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

同构型、同势参数时，CANVAS 和 LAMMPS 的 Cu 晶胞总能均为 **−14.14 eV**。全分量核对还要对齐原子顺序和应力符号。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 14:examples/mode_validation/meam_NiAl/task.json -->

### meam_NiAl

多组分 MEAM 采用式 {eq}`eq-meam`，嵌入函数与原子对参数随元素身份改变。Ni–Al 交叉作用需要匹配合金参数表。

**运行与参数**：操作：`single_point`；输入：[task.json](../../examples/mode_validation/meam_NiAl/task.json)；完整四入口模板：`canvas --template single_point`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/meam_NiAl
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

同一 2NN MEAM 参数下，CANVAS 与 LAMMPS 的 NiAl 总能均为 **−9.04 eV**。比较时必须保持 Ni、Al 与势文件中的元素映射一致。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 15:examples/mode_validation/meam_SiC/task.json -->

### meam_SiC

SiC 的局域配位通过式 {eq}`eq-meam` 的角向密度和屏蔽影响能量。检查异种元素顺序与参数文件，再比较各原子的受力。

**运行与参数**：操作：`single_point`；输入：[task.json](../../examples/mode_validation/meam_SiC/task.json)；完整四入口模板：`canvas --template single_point`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/meam_SiC
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

同构型的 SiC MEAM 总能在 CANVAS 和 LAMMPS 均为 **−51.31 eV**。分量误差需在同一原子排序和晶胞下读出。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 27:examples/mode_validation/sw_Si/task.json -->

### sw_Si

用式 {eq}`eq-sw` 分解总能量，式 {eq}`eq-sw-angle` 给出四面体取向的角度因子。可通过微小位移按式 {eq}`eq-fd-force` 检查力。

**运行与参数**：操作：`single_point`；输入：[task.json](../../examples/mode_validation/sw_Si/task.json)；完整四入口模板：`canvas --template single_point`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/sw_Si
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

Si SW 的晶胞总能在 CANVAS 与 LAMMPS 均为 **−34.62 eV**。此对照检查同一势的能量零点和实现，目标材料性质仍需用相应构型或实验验证。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 28:examples/mode_validation/tersoff_Si/task.json -->

### tersoff_Si

Tersoff 势用邻域决定的键级 $b_{ij}$ 调节吸引项。

$$
E=\frac12\sum_{i\ne j}f_c(r_{ij})[f_R(r_{ij})+b_{ij}f_A(r_{ij})]
$$ (eq-tersoff)

距离相同的键在不同配位环境下可以具有不同的吸引强度。

**运行与参数**：操作：`single_point`；输入：[task.json](../../examples/mode_validation/tersoff_Si/task.json)；完整四入口模板：`canvas --template single_point`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/tersoff_Si
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

CANVAS 与 LAMMPS 的 Si Tersoff 晶胞总能均为 **−36.99 eV**。和 SW 的绝对能量差来源于势参数及其基准，不能用来给两套势排准确度。

<!-- tutorial-calls:end -->

## 石墨烯反折叠的归档力常数回放

在 `unfolding_C` 执行 `python run.py`。脚本读取无缺陷石墨烯归档 IFC2，
复用原胞和超胞周期图像，在 Γ–M–K–Γ 路径的 361 个 q 点投影超胞振动。
打开 `output/` 目录下的归档结果 JSON。每点恢复六条高权重分支。与 phono3py
同几何对角化结果相比，最大频率差为 $4.44\times10^{-7}$ THz。
四面体和 Gaussian 的 DOS 积分均为每原胞 6.00，Gaussian 对照曲线的
最大差为 $3.70\times10^{-7}$ THz⁻¹。二维弯曲声学支的低频部分可放大
`output/graphene_phonon_kdos.pdf` 检查。 :::{only} latex
```{figure} /_static/results/precision/manual/mode-followup/graphene_kdos.pdf
:width: 78%

完美石墨烯 Γ–M–K–Γ 路径的反折叠谱。颜色为投影后的频率谱权重。
```
:::

:::{only} html
```{figure} /_static/results/manual/mode-followup/graphene_kdos.png
:width: 78%

完美石墨烯 Γ–M–K–Γ 路径的反折叠谱。
```
:::

## 金刚石 TOEC 的独立张量重拟合

在 `toec_diamond` 执行 `python check.py`。输入为原教程的
161 组 PK2 应力和已经写出的三阶张量。脚本直接投影各路径的应力
二次项，再在显式的六维立方不变量基中求最小二乘。打开
归档结果 JSON，重拟合的 $C_{111}$ 为 −5166.44 GPa，
$C_{456}$ 为 −863.59 GPa。六个独立常数与原报告的最大差为
$3.71\times10^{-6}$ GPa。此对照使用相同应力数据，验收范围为张量
重建。原生产作业的绘图超时记录仍保留。

## 有效 Al SSCHA 力常数的频谱复核

在 `sscha_Al` 执行 `python check.py`。输入取 300.00 K、2×2×2 超胞、
每轮 128 个构型、随机种子 2026 的归档结果。读取该目录的归档结果 JSON。
有效力常数在 8 个与超胞相容的 q 点独立作直接傅里叶和，最高频率为
9.76 THz，与 CANVAS 动力学矩阵结果的最大差是
$1.21\times10^{-6}$ THz。归档第 4 轮频率 RMS 更新为 0.02 THz
（未舍入为 $1.88\times10^{-2}$ THz），低于 0.02 THz 的迭代阈值。
这验证了归档有效 IFC2 的频谱回放。两种 128 样本种子的最大频率差仍为
0.10 THz，有限温统计收敛需另做检查。 多种子计算记录 (本地归档 `benchmark/sscha_al_validation/summary.json`)

:::{only} latex
```{figure} /_static/results/precision/manual/mode-followup/al_sscha_updates.pdf
:width: 86%

300.00 K Al 的 SSCHA 逐轮频率更新。两条 128 构型曲线跨过迭代阈值，32 构型曲线仍受采样波动限制。不同曲线的最终频谱需要另行比较。
```
:::

:::{only} html
```{figure} /_static/results/manual/mode-followup/al_sscha_updates.png
:width: 86%

300.00 K Al 的 SSCHA 逐轮频率更新。
```
:::

## VASP 标注

实时 VASP 标注沿用主动学习章节的独立入口和验收记录。这里的 $\mathrm{Li}_x\mathrm{CoO}_2$
仅重读既有 DFT 能量。 [主动学习的 VASP 标注](active_learning_practice.md)
