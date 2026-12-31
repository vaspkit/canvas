# 从离子轨迹计算扩散张量、电导率和 Haven 比

[教程目录](README.md) · [分子动力学](13_md.md) · [迁移路径与速率](reaction_paths.md)

## 1. 功能用途与物理直觉

把 $\alpha$-AgI 的拟合窗口从 `1.00–3.00 ps` 移到 `2.00–6.00 ps`，Ag 的示踪扩散系数只变化约 1.24%，集体离子电导率却骤降了约 32.50%。为什么会这样？想象两颗同时跃迁的 Ag 离子：如果它们各自朝相反方向移动同样距离，两者的单粒子平方位移都是正的，对示踪扩散均有贡献；但它们携带的净电荷位移恰好相互抵消，对直流电导率的贡献为零。

本章使用已归档的生产段坐标，无需势文件、GPU 或重跑 MD，带你离线复算 3 条 $\alpha$-AgI 轨迹与 3 个温度的锂空位 $\mathrm{Li}_{23}\mathrm{N}_8$ 轨迹，把单粒子运动、集体电荷输运与拟合窗口敏感性拆开看清。

```{tabularcolumns} \X{25}{100}\X{34}{100}\X{41}{100}
```

| 你想提取的输运量 | 对应接口 / 观测量 | 核心物理解读 |
| --- | --- | --- |
| 示踪扩散张量 $D_{\alpha\beta}$ | `calculate_diffusion_tensor` | 区分各向同性平均与层内/跨层各向异性 |
| Nernst–Einstein 电导率 $\sigma_{\rm NE}$ | `M_self` 斜率 | 假定各离子运动完全独立时的理想电导率上限 |
| 集体电导率 $\sigma$ 与 Haven 比 $H$ | `calculate_ionic_conductivity` | $H < 1$ 暗示协同同向迁移，$H > 1$ 暗示反向回跳或抵消 |
| 二维薄层电导率 | [面电导算例](../../examples/diffusion_Li_2D/README.md) | 单位为 S，避免真空厚度稀释三维体积 $V$ |

## 2. 算法原理与单位约定

设延迟时间为 $\tau$，原子 $i$ 在此间隔内的**展开**（unwrapped）位移为 $\Delta\mathbf r_i = \mathbf r_i(t+\tau) - \mathbf r_i(t)$。对所有有效时间原点取平均，并统计 $N_s$ 个同类原子，三维扩散张量为：

$$
D_{\alpha\beta}=\frac{1}{2N_s}\frac{\mathrm d}{\mathrm d\tau}
\sum_{i\in s}\langle\Delta r_{i\alpha}\Delta r_{i\beta}\rangle_t .
$$

仅在线性扩散区拟合斜率并保留截距（截距吸收早期的弹道与振动偏移）。单位换算：横轴为 ps、纵轴为 Å² 时，斜率乘以 $5.00 \times 10^{-5}$ 即得 cm²/s。层状晶胞法向沿 $z$ 轴时，面内平均取 $(D_{xx}+D_{yy})/2$、跨层取 $D_{zz}$、三维平均取张量迹的 $1/3$；沿任意单位方向 $\mathbf n$ 的投影为 $\mathbf n^\mathsf{T} D \mathbf n$（倾斜晶胞务必先确认晶轴取向）。

把位移投影到所选的 $d$ 个笛卡尔方向，以 $z_i$ 表示元电荷为单位的名义价态，分别定义自项均方位移与集体电荷均方位移：

$$
M_{\rm self}=\sum_i z_i^2\langle|\Delta\mathbf r_i|^2\rangle_t,\qquad
M_Q=\left\langle\left|\sum_i z_i\Delta\mathbf r_i\right|^2\right\rangle_t .
$$

记 $C = e^2 / (2 d V k_{\rm B} T)$（按 SI 单位换算），则理想自电导率、集体电导率及 Haven 比为：

$$
\sigma_{\rm NE}=C\,\frac{\mathrm d M_{\rm self}}{\mathrm d\tau},
\qquad \sigma=C\,\frac{\mathrm d M_Q}{\mathrm d\tau},
\qquad H=\frac{\sigma_{\rm NE}}{\sigma}.
$$

比较时 $\sigma_{\rm NE}$ 与 $\sigma$ **必须使用完全相同的拟合窗**。$M_Q$ 完整保留了不同离子间的交叉关联项。本例三维结果均采用完整晶胞体积 $V$ 与目标温度 $T$，单位为 S/m；计算真实二维薄层时应改用面电导口径，以免真空层厚度人为改变结果。

## 3. 操作步骤

### 3.1 准备归档生产轨迹

从仓库根目录进入算例目录；独立使用时，请把[分析脚本](../../examples/md_transport_AgI_Li3N/run.py)、[绘图脚本](../../examples/md_transport_AgI_Li3N/plot.py)与下列 NPZ 轨迹置于同一目录：

```{tabularcolumns} \X{22}{100}\X{42}{100}\X{36}{100}
```

| 体系与目标温度 | 输入轨迹文件 | 生产段长度与采样间隔 |
| --- | --- | --- |
| $\alpha$-AgI（650.00 K） | [副本 0](../../examples/md_transport_AgI_Li3N/AgI_0.npz)、[副本 1](../../examples/md_transport_AgI_Li3N/AgI_1.npz)、[副本 2](../../examples/md_transport_AgI_Li3N/AgI_2.npz) | 每条 24.00 ps、1201 帧（步长 5.00 fs × 4 = 20.00 fs，已弃前 2.00 ps） |
| $\mathrm{Li}_{23}\mathrm{N}_8$（550–750 K） | [550 K](../../examples/md_transport_AgI_Li3N/Li3N_0.npz)、[650 K](../../examples/md_transport_AgI_Li3N/Li3N_2.npz)、[750 K](../../examples/md_transport_AgI_Li3N/Li3N_1.npz) | 每条 12.00 ps、601 帧（步长 2.00 fs × 10 = 20.00 fs，已弃前 1.50 ps） |

**常见失误提醒**：两组轨迹的**保存帧间隔**均为 `20.00 fs`，绝对不要把原始 MD 积分步长（5.00 fs 或 2.00 fs）直接填进离线分析接口，否则算出的扩散系数会凭空放大 4 倍或 10 倍。

### 3.2 批量复算六条轨迹

```bash
cd examples/md_transport_AgI_Li3N
python run.py
python plot.py
```

这里直接调用 Python 离线分析接口读取 NPZ 坐标并写入当前目录；无需执行 `canvas task.in`。

### 3.3 迁移到你自己的 ExtXYZ 轨迹

只要你的 ExtXYZ 轨迹保存了**展开坐标**与正确时间戳（下面假定为固定晶胞、已切除平衡段、帧间隔 `20.00 fs`、至少 `601` 帧），就可以直接复用同一分析对象：

```python
from canvas.md.result import MDResult

a = MDResult.from_extxyz("sample_trajectory.extxyz").analyzer
assert abs(a.dt_fs - 20.0) < 1e-8
fit = (50, 150)  # 对应 1.00-3.00 ps；改为 (100, 300) 即 2.00-6.00 ps
tracer = a.calculate_diffusion_tensor(fit)["Ag"]
print(tracer["tensor_cm2_s"])
result = a.calculate_ionic_conductivity(
    {"Ag": 1, "I": -1}, 650.0, fit_lags=fit, max_lag=300
)
print(result["sigma_charge_s_m"])
print(result["diagnostics"]["status"])
print(result["diagnostics"]["reasons"])
```

`fit_lags` 两端均包含。若只统计层内二维电导率，额外传入 `dim=2, axes=(0, 1)`。对于带锂空位的 $\mathrm{Li}_{23}\mathrm{N}_8$ 模型，须采用下节的 N 骨架质心参考系，不要直接套用 AgI 的电中性电荷字典。

## 4. 输出文件核查表

`transport.csv` 对每条轨迹输出 2 个拟合窗、每窗 3 个方向（`xyz`、`xy`、`z`），总计应为 `6 × 2 × 3 = 36` 行数据：

```{tabularcolumns} \X{28}{100}\X{72}{100}
```

| 字段 / 产物 | 核查要点 |
| --- | --- |
| `case`、`target_K` | 确认仅将相同温度的独立副本合并求均值与误差 |
| `start_ps`、`end_ps` | 延迟时间 $\tau$ 的拟合区间，**不是**整条生产轨迹的起止时刻 |
| `D_cm2_s` | 所选方向上的平均示踪扩散系数（Ag 或 Li） |
| `NE_S_m`、`sigma_S_m` | 同窗自项与集体项电导率（S/m） |
| `H`、`status` | 表观 Haven 比与联合诊断标签；分母非正时返回未定义 |
| `AgI.pdf`、`Li3N.pdf` | 集体电荷 MSD 与方向分辨示踪 MSD 图（同时导出 PNG） |
| summary.csv (本地归档 `benchmark/reaction-dynamics/r3/review/summary.csv`) | 完整分块标准误、拟合 $R^2$ 与对数增长指数（空白误差表示样本不足以估计） |

## 5. 结果分析与人工体检

### 5.1 α-AgI：为什么电导率对拟合窗如此敏感

```{figure} /_static/results/transport/AgI.*
:width: 86%
:alt: 三个独立种子的集体电荷均方位移随时间延迟变化

同一晶胞中三条独立轨迹的电荷均方位移。图例为随机种子。比较 3 ps 以后各曲线的斜率，尤其注意曲线弯曲的位置。
```

该 16 原子晶胞含 8 个 Ag 与 8 个 I；示踪扩散仅计 Ag，电导率赋予 Ag `+1`、I `-1` 的名义价态。三条副本生产段平均温度为 `649.58`、`642.45`、`615.55 K`。其中种子 `39543` 的自项与集体项增长指数分别为 `0.79` 与 `0.79`，均略低于 `0.80` 扩散下限，汇总时仍如实保留。

```{tabularcolumns} \X{18}{100}\X{28}{100}\X{28}{100}\X{26}{100}
```

| 拟合窗 | Ag 扩散系数（$10^{-5}$ cm²/s） | 集体电导率（S/m） | Haven 比 |
| --- | ---: | ---: | ---: |
| 1.00–3.00 ps | 4.27 ± 0.45 | 199.45 ± 33.28 | 0.95 ± 0.06 |
| 2.00–6.00 ps | 4.22 ± 0.37 | 134.63 ± 54.11 | 1.38 ± 0.45 |

三条轨迹等长，因此先分别计算各条电导率再求平均，最后取平均 $\sigma_{\rm NE}$ 与平均 $\sigma$ 之比；误差条为删一法（leave-one-out）标准误（仅 3 个副本，自由度有限）。

参考 650.00 K 下的[示踪实验](https://doi.org/10.1515/zna-1970-0219)（$3.05 \times 10^{-5}$ cm²/s）、[电导实验](https://doi.org/10.1515/zna-1968-0430)（220.67 S/m）以及 [Carvalho 等的表 2](https://doi.org/10.1038/s41598-022-21561-1) 实验插值（$H \approx 0.60$）：短窗电导率虽看似仅偏离实验 9.62%，但窗口一拉长到 `2.00–6.00 ps`，电导率立刻下降 32.50%、Haven 比攀升 44.70%。这清楚提醒我们：**切勿因为短窗数字“碰巧接近实验”，就宣称已测准直流电导极限**。不等长轨迹的加权汇总技巧见[归档分析](md_archive_practice.md)。

### 5.2 Li23N8：面内快输运与骨架参考系

```{figure} /_static/results/transport/Li3N.*
:width: 86%
:alt: 650 K 锂空位模型的面内单方向平均与跨层均方位移

650 K 的 $\mathrm{Li}_{23}\mathrm{N}_8$。面内曲线已除以两个方向数，可以直接与单个 z 分量比较。
```

从 $2\times2\times2$ 超胞中挖去一个层内 Li 后，剩下 23 个 Li 和 8 个 N。注意：若直接赋形式电荷 `+1` 与 `-3`，全胞总电荷为 `-1`（不再电中性）。因此每帧先减去 N 原子几何中心坐标，再统计骨架参考系下纯 Li 的贡献——**不能**将其等同于化学计量比 Li₃N 的总电导率。

下表为 `1.00–3.00 ps` 窗口结果，每格中“/”前后依次为**面内**与**跨层**（沿 $c$ 轴）分量：

```{tabularcolumns} \X{18}{100}\X{27}{100}\X{29}{100}\X{26}{100}
```

| 温度（K） | 扩散系数（$10^{-5}$ cm²/s） | 电导率（S/m） | Haven 比 |
| --- | ---: | ---: | ---: |
| 550.00 | 0.82 / 0.12 | 427.19 / 45.69 | 0.42 / 0.59 |
| 650.00 | 1.44 / 0.34 | 825.88 / 27.82 | 0.32 / 2.23 |
| 750.00 | 1.49 / 0.33 | 311.51 / 50.74 | 0.77 / 1.04 |

三个温度下层内迁移均显著快于跨层。以 $\ln D$ 对 $1/T$ 做 Arrhenius 拟合（斜率乘 $-k_{\rm B}$）得到的面内表观活化能，在短窗为 `0.11 eV`，切换到长窗则降至 `0.05 eV`。对照 [534–774 K 脉冲场梯度 NMR 实验](https://pubmed.ncbi.nlm.nih.gov/22964968/)（层内 $0.15 \pm 0.01$ eV），需铭记本例每个温度仅有 1 条轨迹且空位浓度固定，文献值仅作量级参照。

## 6. 排错与诊断边界

用两端点估计对数增长指数 $\alpha = \ln[M(\tau_2)/M(\tau_1)] / \ln(\tau_2/\tau_1)$ 可以揪出“看似直线”的假扩散：在 550.00 K 的 $\mathrm{Li}_{23}\mathrm{N}_8$ 面内曲线上，虽然线性拟合 $R^2$ 高达 `0.9989`，但 $\alpha$ 只有 `0.69`——说明仍混杂着明显的局域振动与回跳平台。六组方向指数介于 `0.27–0.73` 之间，均未跨过本例常规扩散区间 `0.80–1.20` 的下限。

```{tabularcolumns} \X{28}{100}\X{32}{100}\X{40}{100}
```

| 现象 / 状态 | 常见原因 | 直接改法 |
| --- | --- | --- |
| 扩散系数比文献大几倍或小几倍 | 混淆了 MD 积分步长与轨迹存帧间隔 `dt_fs` | 用轨迹时间戳复核相邻帧间隔再传入分析 |
| 直线拟合 $R^2 > 0.99$，但 `status = not_identified` | 短窗仍受振动平台或亚扩散主导（$\alpha < 0.80$） | 延长生产轨迹、后移拟合窗；切勿将 `not_identified` 当零电导处理 |
| 带空位超胞出现整体漂移导致电导虚高 | 体系非电中性或存在质心漂移 | 先扣除刚性骨架（如 N 子晶格）质心再计算 $M_{\rm self}$ 与 $M_Q$ |
| 换窗后 Haven 比剧烈跳变甚至超过 1 | 集体项交叉关联收敛比自项慢一个量级以上 | 增加独立轨迹副本数，延长总时长并报告删一法标准误 |

同一批坐标也已用独立 FFT 均方位移库 `tidynamics` 及独立斜率脚本完成交叉复核（见复核方案 (本地归档 `benchmark/reaction-dynamics/r3/review/protocol.md`)）。如验收报告 (外部参考 `manual/reaction-dynamics/FINAL_REPORT.md`)所强调，必须把“算法公式复算”与“材料采样收敛”严格分开：目前这两组教学算例都尚未达到定量预测直流电导率的采样长度。

## 7. 练习题

1. **单位换算手算核对**\
   已知 $\alpha$-AgI 在 `1.00–3.00 ps` 的平均示踪扩散系数为 `4.27 × 10^-5 cm²/s`。反推其单方向平均 MSD 斜率与三维总 MSD 对时间的斜率（单位 Å²/ps）。

   *验收思路*：因单分量 $D_{\alpha\alpha} = 5.00 \times 10^{-5} \times \mathrm{slope}_{\alpha}$，单方向斜率为 $4.27 / 5.00 \approx 0.85$ Å²/ps；三维总 MSD 斜率等于三个正交分量之和，约为 $3 \times 0.85 \approx 2.56$ Å²/ps（验算 $D = \mathrm{slope}_{3\mathrm{D}}/6 \times 10^{-4} \approx 4.27 \times 10^{-5}$ cm²/s）。

2. **用 `fit_lags` 复查窗口敏感性**\
   在 `examples/md_transport_AgI_Li3N` 中将 AgI 的 `fit_lags` 由 `(50, 150)` 改为 `(100, 300)`（对应 `2.00–6.00 ps`），验证 `D` 与 $\sigma$ 各自的变化百分比。

   *验收思路*：Ag 示踪扩散系数由 `4.27` 降至 `4.22 × 10^-5 cm²/s`（约 `-1.17%`），集体电导率由 `199.45` 降至 `134.63 S/m`（约 `-32.50%`），直观体现集体项更难收敛。

3. **解读小于 1 与大于 1 的 Haven 比**\
   分别用“两颗同向协同运动的 $\mathrm{Ag}^+$”和“一颗刚跳过去又跳回原位的 $\mathrm{Ag}^+$”解释为什么 $H < 1$ 与 $H > 1$。

   *验收思路*：同向协同跃迁使交叉项 $\langle\Delta\mathbf r_i\cdot\Delta\mathbf r_j\rangle > 0$，抬高 $M_Q$ 与 $\sigma$，因此 $H = \sigma_{\rm NE}/\sigma < 1$；反向抵消或高频回跳使交叉项为负、压低 $\sigma$，因此 $H > 1$。

4. **识别“高 $R^2$ 假扩散”**\
   为什么 550.00 K 下 $\mathrm{Li}_{23}\mathrm{N}_8$ 面内 MSD 直线拟合 $R^2$ 接近 `1.00`，仍不能作为 Fick 扩散区提取最终电导率？

   *验收思路*：短延迟区间内即使曲线略带凹弧也能给出很高的线性相关系数，但对数增长指数 $\alpha = 0.69 < 0.80$ 暴露了亚扩散/振动平台特征，真正稳态扩散须满足 $\alpha \approx 1.00$。

5. **为何非电中性空位胞要扣骨架质心**\
   假设不做 N 骨架质心减除，且整个晶胞沿 $+z$ 方向以微小恒定速度漂移，这对 `M_self` 与 `M_Q` 各有什么破坏？

   *验收思路*：质心漂移会在所有离子位移上叠加同向矢量 $v_{\rm cm}\tau$，使 $M_{\rm self}$ 与 $M_Q$ 中同时混入随 $\tau^2$ 增长的虚假抛物项，且在净电荷非零时尤为严重，彻底污染线性斜率与 Haven 比。

## 参考文献

1. G. E. Murch, "The Haven ratio in fast ionic conductors," *Solid State Ionics* **7**, 177–198 (1982).
2. A. Kvist and R. Tärneberg, "Self-diffusion of silver ions in the cubic high temperature modification of silver iodide," *Z. Naturforsch. A* **25**, 257–259 (1970).
3. D. A. Carvalho et al., "Machine-learning potentials for superionic conductors: A benchmark on $\alpha$-AgI," *Sci. Rep.* **12**, 17325 (2022).
4. M. Wilkening et al., "Ultra-slow Li-ion transport in single-crystalline Li₃N," *Phys. Rev. B* (via [PubMed 22964968](https://pubmed.ncbi.nlm.nih.gov/22964968/)).
