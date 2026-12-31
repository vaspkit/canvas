# 从鞍点到跳跃网络与自由能

[教程目录](README.md) · [CI-NEB 基础](07_neb.md) · [离子输运实算](ionic_transport.md)

## 1. 功能用途与方法选型

一个 Li 离子从编号 1 的位点跳到编号 1 的位点，为什么净位移却是 10.00 Å？在周期晶体里，位点编号只标示原胞内的等效位置；要得到真实的扩散距离，还必须同时记录它穿过了哪一个周期镜像。

这一章串起三类衔接紧密的轻量算例：无端点的 **dimer 鞍点搜索**（`dimer_Ar`）、带周期平移的 **KMC 跳跃网络**（`diffusion_Li`），以及带偏置采样的 **WHAM 自由能重建**（`wham_double_well`）。三者共用一套“找驻点、核曲率、算速率、查重叠”的判读思路，但物理参数各自独立——切勿把 Ar 的鞍点数值直接套用到 Li 的跳跃模型上。

```{tabularcolumns} \X{26}{100}\X{24}{100}\X{50}{100}
```

| 你手头的已知条件 | 推荐方法 | 跑完第一个要核对的量 |
| --- | --- | --- |
| 初末态构型均已确定 | `neb`（CI-NEB 或变胞 SSNEB） | 路径两端对齐情况与最大投影力 |
| 只有鞍点附近的单个猜想构型 | `dimer` | 允许活动自由度内的负曲率个数（一阶鞍点须恰好为 1） |
| 只有初态，想边搜索边采样跃迁 | [`akmc`](akmc.md) | 鞍点两侧的连接、不同出边数和累计物理时间 |
| 已有位点、正反势垒与尝试频率 | `diffusion` | 正反跃迁速率、周期平移向量与事件时钟 |
| 已有多组带谐偏置的采样直方图 | `free_energy`（WHAM） | 相邻窗口样本是否重叠，有无缺样空箱 |

## 2. 算法原理与单位约定

### 2.1 用曲率区分极小点与一阶鞍点

如果初末态均已知，先按 [NH₃ 反转教程](07_neb.md) 固定原子顺序。若能量曲线出现双峰且中间夹着局域谷底，应以中间极小值作为分界，拆成两段独立跳跃。`auto_neb` 会在分辨率不足处自动插入图像，`dyneb` 则冻结已达局部力阈值的图像；若一条路径上存在多个候选峰，同时开启 `climb_image` 与 `multi_ci`。

当你只掌握峰顶附近构型时，`dimer` 沿着单位试探方向 $\mathbf n$ 在中心构型两侧各偏置距离 $\delta$（单位 Å），用两次力求差估算沿该方向的势能面曲率：

$$
\kappa \simeq -\frac{\mathbf n\cdot[\mathbf F(\mathbf r+\delta\mathbf n)
-\mathbf F(\mathbf r-\delta\mathbf n)]}{2\delta}.
$$

搜索过程中，程序沿最低曲率方向反转受力分量，其余正交方向照常下降。因为极小点与鞍点处残余力都可以趋近于零，单看力收敛远远不够，必须同时检查曲率谱：理想的一阶鞍点在活动自由度内**有且仅有一个负曲率方向**。

### 2.2 从静态势垒到有限温度跃迁速率

设同一峰顶相对左右谷底的势垒分别为 $E^\ddagger - E_i$ 和 $E^\ddagger - E_j$。在经典谐波过渡态近似（Vineyard 公式）下，跃迁速率写为：

$$
k_{i\to j}=\nu_i\exp\!\left[-\frac{E^\ddagger-E_i}{k_{\rm B}T}\right],\qquad
\nu_i=\frac{\prod_m\nu_{i,m}}{\prod_m'\nu_{\ddagger,m}} .
$$

这里使用普通频率；分母的撇号表示剔除鞍点唯一的虚频不稳定模。两端必须一致扣除刚体零模：自由线性分子为 5 个，非线性分子为 6 个；受约束或周期晶体体系应按实际独立自由度处理。在动力学蒙特卡洛（KMC）网络里，若当前位点有若干出边速率 $k_j$，选中第 $i$ 条边的概率为 $k_i/\sum_j k_j$，随机等待时间为 $-\ln u / \sum_j k_j$（其中 $0 < u < 1$）。

### 2.3 WHAM 自由能重建

对于围绕不同偏置中心采样的多个窗口，WHAM 联合求解各窗口的偏置能与归一化常数，恢复无偏概率密度 $p(s)$，进而给出平均力势（PMF）：

$$
F(s)=-k_{\rm B}T\ln p(s)+C.
$$

常数 $C$ 仅平移零点，不影响自由能势垒。前提是相邻窗口必须有足够的样本重叠；若中间区域完全没有采到样本，绝对不能把空箱当作零自由能填进去。处理真实 MD 窗口时应保留原始时间顺序，便于后续分块估算统计误差。

## 3. 操作步骤

以下三个算例均使用轻量解析势或给定统计数据，无需下载机器学习势。若需分别尝试多种入口，请在算例父目录下各自复制一份干净的工作副本。

### 3.1 `dimer_Ar`：搜索 Ar 三聚体对称鞍点

进入算例目录并检查初始结构：

```bash
cd examples/dimer_Ar
```

```{literalinclude} ../../examples/dimer_Ar/POSCAR
:language: text
```

两个外侧 Ar 固定在 $x = 3.40$ Å 与 $x = 6.60$ Å，中间第三个 Ar 可沿三轴自由移动，初始位置为 $x = 5.14$ Å。在启动前即可心算预测：由镜像对称性可知，鞍点必然位于两固定原子的中点 $x = 5.00$ Å。

**INI 入口**：

```{literalinclude} ../../examples/dimer_Ar/task.in
:language: ini
```

```bash
canvas task.in
```

`direction` 按三个原子的笛卡尔分量依次展开（共 9 个数），第 7 个数对应第三个原子的 $x$ 方向。`lj_sigma` 与 `lj_cutoff` 单位为 Å，`lj_epsilon` 为 eV；力收敛阈值取 $1.00 \times 10^{-5}$ eV/Å，最大步数为 `300`。

**直接命令行入口**：

```bash
canvas --task dimer --system.input-structure POSCAR \
  --system.lattice-dim 3D --potential.potential-type lj \
  --potential.lj-sigma 1 --potential.lj-epsilon 0.2 \
  --potential.lj-cutoff 3 --dimer.direction '[0,0,0,0,0,0,1,0,0]' \
  --dimer.force-tol 1e-5 --dimer.max-iters 300
```

**JSON 入口**：

```{literalinclude} ../../examples/dimer_Ar/task.json
:language: json
```

```bash
canvas --run task.json
```

**Python API 入口**：

```{literalinclude} ../../examples/dimer_Ar/run.py
:language: python
```

```bash
python run.py
```

### 3.2 `diffusion_Li`：构建带周期平移的跳跃网络

从仓库根目录进入 `examples/diffusion_Li/`。配置中每条跳跃记录依次给出起点编号、终点编号、三个整数周期平移分量、正反向势垒（eV）以及尝试频率（Hz）：

```{literalinclude} ../../examples/diffusion_Li/task.in
:language: ini
```

```bash
canvas task.in
```

程序会自动补全反向跳跃——**不要**手动再写入镜像相反的三行，否则会导致速率双倍重复计数。保留随机种子 `42` 便于复现事件序列。你也可以用同目录的 [task.json](../../examples/diffusion_Li/task.json) 执行 `canvas --run task.json`，或用 [run.py](../../examples/diffusion_Li/run.py) 执行 `python run.py`。

### 3.3 `wham_double_well`：双势阱偏置重加权

从仓库根目录进入 `examples/wham_double_well/`，运行 JSON 请求：

```bash
canvas --run task.json
```

[完整输入](../../examples/wham_double_well/task.json)设定在 300.00 K 下包含两个谐偏置窗口，中心分别为 $-1.00$ 与 $+1.00$，力常数均为 `0.03`，三个分箱中心为 $-1.00, 0.00, +1.00$，两窗样本计数依次为 `(20, 10, 3)` 和 `(3, 10, 20)`。

## 4. 输出文件核查表

```{tabularcolumns} \X{22}{100}\X{28}{100}\X{50}{100}
```

| 工作目录 | 输出文件 | 首先核对的字段 |
| --- | --- | --- |
| `dimer_Ar` | `canvas_report.json` | `searches[0]` 下的坐标、残余力、`status` 与曲率谱 |
| `dimer_Ar` | `canvas_saddles.extxyz` | 符合曲率判据的鞍点构型 |
| `diffusion_Li` | `canvas_network.json` | `edges` 中的平移向量/速率，`events` 中的时钟与展开位移 |
| `wham_double_well` | `canvas_free_energy.json` | `bin_edges` 与 `pmf_ev`（确认无空箱缺值） |

## 5. 结果分析与人工体检

1. **Ar 的对称鞍点复核**：第 60 步收敛到 $x = 5.00$ Å，残余力降至 $1.23 \times 10^{-6}$ eV/Å，与手工对称预测精确吻合。三个曲率特征值分别为 $-1.22$、$0.20$、$0.20$ eV/Å²：沿两固定原子连线方向为负（一推即滑向两侧谷底），垂直平面内的两个方向均为正（具有恢复力），因此 `status` 判定为 `first_order`。记住该结论仅针对当前的 3 个活动自由度。
2. **Li 的跨胞展开位移**：默认 300.00 K 下单方向速率为 $6.31 \times 10^7$ s⁻¹。3 行输入自动展开为 6 条有向跳跃边；首个事件发生在 $6.77 \times 10^{-10}$ s，位点编号虽由 `1` 回到 `1`，展开位移却为 `(0, 10, 0)` Å——若只盯着位点编号，会把整次跨胞迁移漏掉。100 个事件只适合检查输入与随机数序列，不能据此估算材料电导率；含更多位点的示意网络见 [Li₃N 网络示例](../../examples/diffusion_Li3N/README.md)，真实离子轨迹分析请转向[离子输运实算](ionic_transport.md)。
3. **双势阱 WHAM 的对称检查**：输出 `pmf_ev` 的三箱取值折算后为 `0.00`、`4.11 meV`、`0.00`。左右严格等高源于偏置与样本分布的镜面对称；若实际计算出现左右歪斜，先排查各窗口采样样本是否与各自的偏置中心一一对应。该 4.11 meV 是离散示例的自由能高度差，不可直接替换 Li 跳跃势垒。

## 6. 进阶场景与排错

**变胞与周期路径展开**：[GeSe 单层算例](../../examples/neb_GeSe/task.in)在 `[system]` 节设置 `lattice_dim = '2D'`、在 `[neb]` 节开启 `variable_cell = true`，只允许面内晶格弛豫而锁定真空轴。查看 `gese_cell.dat` 可见两条面内晶格长度在峰顶接近 4.10 Å。[势垒图](../../examples/neb_GeSe/barrier.pdf)给出 MACE 势垒 57.23 meV/四原子胞，[文献 DFT](https://doi.org/10.1088/2053-1583/4/1/015042) 为 19.23 meV——横向比较前务必确认切换路径与每胞原子数是否一致。跨胞迁移同样须保留展开坐标，参见[固定晶胞 Fe–H 输入](../../examples/neb_FeH/task.in)。

**局域振动与过渡态速率**：在已收敛的固定晶胞爬山路径上，可按需向 `[neb]` 节追加下列键（勿在同一节重复定义）：

```ini
climb_image = true
downhill_check = true
vibration_atoms = "H"
rate_temperatures = [300, 600]
rate_model = "vineyard"
```

该选项仅适用于含 H 体系。建议先确认沿唯一负模两侧下坡分别回到预期端点，再读正反速率；若用 `vibration_radius`（单位 Å）扩充局域振动区，须保证各驻点包含同一原子集合。`rate_model = "htst"` 会纳入谐振动自由能修正；启用 `wigner` 修正时还需检验虚频大小与温度是否落在该近似的有效区间内。

**其他自由能与量子方法边界**：[元动力学](../../examples/metadynamics_flat/README.md)的偏置沉积历史和[路径积分 MD](../../examples/pimd_Ar/README.md)的环聚合物虚时间轨迹，**都不能**直接视作真实离子扩散时间轨迹；[一维瞬子](../../examples/instanton_double_well/README.md)除转折点与作用量外，还应检验积分边界敏感性。自动伞形窗口、有限温度弦方法与多副本参数见反应动力学复现说明 (外部参考 `manual/reaction-dynamics/USAGE.md`)。

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 异常 | 常见原因 | 直接改法 |
| --- | --- | --- |
| Dimer 收敛但负曲率个数为 0 或 $\ge 2$ | 初始构型落在谷底吸引域或高阶鞍点附近 | 微调 `direction` 试探矢量与初猜坐标，或改用 NEB 先定位峰顶 |
| KMC 速率变为预期两倍 | 输入文件中手动同时写了正反两条镜像边 | 只保留正向边，交由程序自动补全反向跳跃 |
| WHAM 曲线在中间出现断层或异常尖峰 | 相邻偏置窗口缺少重叠、中心箱计数为零 | 增设过渡偏置中心或适当提高谐力常数与采样帧数 |
| 展开位移与直观跨胞距离不符 | 输入或轨迹未保留周期镜像平移向量 | 检查 `edges` 的三整数平移分量及原始轨迹是否已做 unwrap |

## 7. 练习题

1. **校验 Dimer 负曲率与对称位置**\
   复制 `examples/dimer_Ar` 到新目录，把中间 Ar 的初始横坐标从 `5.14` 改为 `4.85` Å 并把 `direction` 的第 7 分量改为 `-1`，重跑后检查 `canvas_report.json` 中的收敛坐标与三个曲率特征值。

   *验收思路*：仍应收敛至对称中心 $x = 5.00$ Å，曲率谱保持 `-1.22`、`0.20`、`0.20` eV/Å²，`status` 为 `first_order`。

2. **验证 KMC 速率对温度的指数敏感性**\
   使用 `diffusion_Li` 的正势垒与尝试频率，手算将温度从 `300.00 K` 升至 `600.00 K` 时单方向跃迁速率的理论放大倍数，并在输入副本中验证。

   *验收思路*：根据 $k(T) \propto \exp[-E_a/(k_{\rm B}T)]$，$k(600)/k(300) = \exp[+E_a/(600 k_{\rm B})]$；若以 300.00 K 的 $k = 6.31 \times 10^7$ s⁻¹ 为基准，势垒越高放大倍数越大（可与新生成的 `edges` 速率核对）。

3. **查验重复反向边的陷阱**\
   在 `diffusion_Li` 工作副本里故意手动补上某条跳跃的反向镜像行，运行后对比 `canvas_network.json` 中 `edges` 条目数与原结果。

   *验收思路*：原有 3 行输入自动展开为 6 条有向边；手动补写反向边后会造成重复计边，总出边速率被错误放大。

4. **WHAM 缺样空箱诊断**\
   复制 `wham_double_well/task.json`，把两个窗口中间箱（`s = 0`）的样本计数同时改为 `0` 后尝试运行，观察输出提示或自由能分布。

   *验收思路*：中间区域完全缺样时程序不能给出有限的相对势垒，提示无重叠/空箱问题；这说明在真实 MD 伞形采样中必须先看直方图重叠再算 PMF。

5. **Vineyard 刚体零模排查**\
   为什么对孤立非线性分子做过渡态频率比计算时，反应物与鞍点都必须先扣除 6 个刚体零模，而周期晶体体系通常只需要扣除 3 个平动零模？

   *验收思路*：孤立非线性分子在三维空间有 3 个平动 + 3 个转动自由度（线性分子为 3+2=5 个），它们在谐近似下没有恢复力；周期晶胞边界破坏了整体转动不变性，因此只剩 3 个整体平动声学零模。

## 参考文献

1. G. Henkelman and H. Jónsson, "A dimer method for finding saddle points on high dimensional potential surfaces using only first derivatives," *J. Chem. Phys.* **111**, 7010–7022 (1999).
2. G. H. Vineyard, "Frequency factors and isotope effects in solid state rate processes," *J. Phys. Chem. Solids* **3**, 121–127 (1957).
3. S. Kumar, J. M. Rosenberg, D. Bouzida, R. H. Swendsen, and P. A. Kollman, "The weighted histogram analysis method for free-energy calculations on biomolecules. I. The method," *J. Comput. Chem.* **13**, 1011–1021 (1992).
