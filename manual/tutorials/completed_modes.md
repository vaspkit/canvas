# 原生计算模式 · 完整调用与结果

本章补齐主章以外的计算分支。每节固定一个材料和一组输入。计算结果只列一次，参数一致性与实算范围分别标注。

::: {note}
**Tier 3 归档说明**：本章补齐主线教程以外的 63 个计算分支回放（轨迹与工作流续跑、归档标签训练、缺陷/界面/断裂、声子/TDEP/力常数交换、弹性/弛豫/滑移与热力学），保留全部 51 个公式标签与核心读数。重复四入口样板已折叠，需完整模板请用 `canvas --template <task>`。
:::

## 轨迹与工作流续跑

### AgI · 从归档 MSD 表拟合扩散

在所选时间区间按式 {eq}`eq-msd-slope` 回归。三维总 MSD 的斜率按式 {eq}`eq-diff-fit` 除以 6，单轴斜率只除以 2。

**运行与参数**：操作：`md.msd_fit`；输入：[同例输入](../../examples/md_analysis/standalone-msd-fit/fit-archived-msd.json)；完整四入口模板：`canvas --template md.msd_fit`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis/standalone-msd-fit
canvas --run fit-archived-msd.json --result-file receipt.json
```

**结果与判读**：

用 **1410.00–2000.00 fs** 的 MSD 线性窗口按三维 Einstein 关系得到 **$2.08\times10^{-4}$ cm²/s**。拟合窗口内线性程度高，长期扩散仍需要检查换窗后的斜率。

原始记录 (本地归档 `benchmark/documentation/tutorials/mode-runs/md-standalone-msd-fit/analysis.json`)

### AgI · 从位置差分重建速度谱

从连续位置序列按式 {eq}`eq-velocity-diff` 估计速度。首末帧采用单侧差分，内部使用中心差分。按式 {eq}`eq-velocity-spectrum` 求谱时，差分对高频信号的衰减也会进入谱形。

**运行与参数**：操作：`md.velocity_spectrum`；输入：[同例输入](../../examples/md_analysis/velocity-difference/velocities-from-positions.json)；完整四入口模板：`canvas --template md.velocity_spectrum`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis/velocity-difference
canvas --run velocities-from-positions.json --result-file receipt.json
```

**结果与判读**：

以 **10.00 fs** 间隔差分得到速度，相关时间序列包含 **101** 个点。比较速度谱时应使用相同的原子组、帧间隔和最大相关时间，避免将位置差分误差解释为高频结构。

原始记录 (本地归档 `benchmark/documentation/tutorials/mode-runs/md-velocity-difference/analysis.json`)

### Ar · 从第 6 步恢复到第 12 步

恢复位置、速度、热浴和随机数状态。比较续跑与连续运行时，在相同物理步号匹配原子。

$$
\delta_r(n)=\max_i\|\mathbf r_i^{\mathrm{resume}}(n)-\mathbf r_i^{\mathrm{full}}(n)\|
$$ (eq-restart-error)

两条轨迹必须采用一致的周期折回方式，否则跨边界时会出现一个晶格矢量的假偏差。

**运行与参数**：操作：`md`；输入：[同例输入](../../examples/md_resume_Ar/resume.json)；完整四入口模板：`canvas --template md`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_resume_Ar
canvas --run resume.json --result-file receipt.json
```

**结果与判读**：

已恢复至步数为 12；与一次运行的轨迹比较为 逐字节一致。

**补充说明**：检查输入检查点和连续轨迹的时间标签。

### Ar 候选工作流 · 恢复与失败项重试

恢复前按节点和候选编号读取上次状态。可复用的成功节点保留原输出，重试产生的记录替换相应失败项。汇总时每个候选仅占一项，重试次数不计入候选数。

**运行与参数**：操作：`workflow`；输入：[同例输入](../../examples/workflow_candidates_Ar/resume.json)；完整四入口模板：`canvas --template workflow`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/workflow_candidates_Ar
canvas --run resume.json --result-file receipt.json
```

**结果与判读**：

节点 seeds为 succeeded；节点 relax_candidates为 succeeded；节点 select为 succeeded；节点 properties为 succeeded。

**补充说明**：复用前核对运行目录及节点输入，保留失败节点的输出。

### Ar 空位 · 周期 IFC 与连续反折叠谱

先对实际空位晶胞计算周期像分辨的 IFC，再用完美 Ar 原胞定义反折叠参考。在同一个父工作流中保留缺陷与参照结构的独立输入。

周期力常数保留了镜像平移，可在式 {eq}`eq-dynamical` 中为各镜像分别赋相位。按式 {eq}`eq-fold` 折回路径，再按式 {eq}`eq-project` 投影。只知道各镜像之和时，无法恢复这些相位。

**运行与参数**：操作：`workflow`；输入：[同例输入](../../examples/unfolding_Ar_vacancy/workflow.json)；完整四入口模板：`canvas --template workflow`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/unfolding_Ar_vacancy
canvas --run workflow.json --result-file receipt.json
```

**结果与判读**：

路径波矢点数为 7；每个超胞波矢的振动模数为 21；最高频率为 1.84 THz。 最高频率描述频谱范围，积分用于核对全谱权重。比较峰位时要用同样的力常数、网格和归一化。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/argon-vacancy-workflow/receipt.json`)

**补充说明**：复用前核对运行目录及节点输入，保留失败节点的输出。

## 归档标签与势训练

### Si · 等待标签后继续同一个 Campaign

待标注状态保存本轮候选清单。按式 {eq}`eq-label-energy` 的能量口径核对返回标签与构型身份，再恢复训练。等待期间模型参数保持不变。

**运行与参数**：操作：`active_learning.campaign`；输入：[同例输入](../../examples/active_learning_Si/campaign/recover.json)；完整四入口模板：`canvas --template active_learning.campaign`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/campaign
canvas --run recover.json --result-file receipt.json
```

**结果与判读**：

两轮已用标签数为 2。

原始记录 (本地归档 `benchmark/documentation/tutorials/mode-runs/campaign-resume/campaign.json`)

**补充说明**：保留同次运行的委员会和数据划分；实际选择或验收差异按各策略单列。

### Si · NEP 训练检查点续跑

从检查点恢复搜索分布和随机数状态，沿用原训练与验证划分。增加总代数只延长剩余搜索，分布更新见式 {eq}`eq-snes`。

**运行与参数**：操作：`train`；输入：[同例输入](../../examples/train_nep_Si/nep-restart.json)；完整四入口模板：`canvas --template train`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/train_nep_Si
canvas --run nep-restart.json --result-file receipt.json
```

**结果与判读**：

续跑能量 RMSE为 0.10；续跑力 RMSE为 0.33。

原始记录 (本地归档 `benchmark/documentation/tutorials/mode-runs/local-checks.json`)

### Si 四标签 · 按分歧选帧（种子 42）

三种策略使用同一初始委员会、参考标签、两轮预算及独立测试集。每轮以固定验证阈值验收新委员会，再用已部署模型评价独立测试集。

在同一候选池内用式 {eq}`eq-frame-score` 排序，按固定标签预算选择。对不同轮次重复出现的构型按式 {eq}`eq-campaign` 去重。

**运行与参数**：操作：`active_learning.campaign`；输入：[同例输入](../../examples/active_learning_Si/campaign_comparison/archived_inputs/active_42.json)；完整四入口模板：`canvas --template active_learning.campaign`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/campaign_comparison/archived_inputs
canvas --run active_42.json --result-file receipt.json
```

**结果与判读**：

已使用标签数为 4；部署势独立测试力 RMSE为 0.13 eV/Å。 同测试集和同预算下的力误差可用来比较选帧策略。不同种子下的差异仍需独立复核。

**补充说明**：保留同次运行的委员会和数据划分；实际选择或验收差异按各策略单列。

### Si 四标签 · 按分歧并使用反馈（种子 42）

三种策略使用同一初始委员会、参考标签、两轮预算及独立测试集。每轮以固定验证阈值验收新委员会，再用已部署模型评价独立测试集。

保持与分歧基线相同的候选集和标签数，加入式 {eq}`eq-feedback` 得到的历史误差信息。最终在同一测试集比较力误差，不能用已参与选帧的样本估计泛化能力。

**运行与参数**：操作：`active_learning.campaign`；输入：[同例输入](../../examples/active_learning_Si/campaign_comparison/archived_inputs/feedback_42.json)；完整四入口模板：`canvas --template active_learning.campaign`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/campaign_comparison/archived_inputs
canvas --run feedback_42.json --result-file receipt.json
```

**结果与判读**：

已使用标签数为 4；部署势独立测试力 RMSE为 0.23 eV/Å。 同测试集和同预算下的力误差可用来比较选帧策略。不同种子下的差异仍需独立复核。

**补充说明**：保留同次运行的委员会和数据划分；实际选择或验收差异按各策略单列。

### Si 四标签 · 随机选帧（种子 42）

三种策略使用同一初始委员会、参考标签、两轮预算及独立测试集。每轮以固定验证阈值验收新委员会，再用已部署模型评价独立测试集。

从可选集合中等概率无放回抽取。若一次从 $N$ 个不同候选中抽取 $b$ 个，每个候选的边际入选概率为

$$
\Pr(i\in S)=b/N
$$ (eq-random-select)

该基线隔离分歧排序的贡献。固定种子只保证这一轮抽样可重现。

**运行与参数**：操作：`active_learning.campaign`；输入：[同例输入](../../examples/active_learning_Si/campaign_comparison/archived_inputs/random_42.json)；完整四入口模板：`canvas --template active_learning.campaign`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/campaign_comparison/archived_inputs
canvas --run random_42.json --result-file receipt.json
```

**结果与判读**：

已使用标签数为 4；部署势独立测试力 RMSE为 0.13 eV/Å。 同测试集和同预算下的力误差可用来比较选帧策略。不同种子下的差异仍需独立复核。

**补充说明**：保留同次运行的委员会和数据划分；实际选择或验收差异按各策略单列。

### Ar · 分层覆盖的 AIRSS 搜索

以对称群和化学式倍数划分采样层。令 $n_g$ 为某层的有效试验数，可由各层的命中比例判断搜索是否集中。

$$
p_g=\frac{n_g}{\sum_h n_h}
$$ (eq-coverage)

此比例反映提议分布和几何筛选，不能当成热力学相概率。

**运行与参数**：操作：`crystor`；输入：[同例输入](../../examples/calculation_modes/crystor_airss_pso/airss-stratified.json)；完整四入口模板：`canvas --template crystor`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/crystor_airss_pso
canvas --run airss-stratified.json --result-file receipt.json
```

**结果与判读**：

最低候选能量为 -3.79e-3 eV/原子；第一候选命中数为 6；去除重复数为 5。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/airss-stratified/receipt.json`)

### 同一训练数据 · adam 优化器

Adam 累积梯度的一阶与二阶矩，并修正初始化偏差。

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$ (eq-adam-m)

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$ (eq-adam-v)

$$
\Delta\theta_t=-\eta_t\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}
$$ (eq-adam-step)

乘方与除法逐分量进行。比较训练曲线时要固定初始权重与批次顺序。

**运行与参数**：操作：`train`；输入：[同例输入](../../examples/calculation_modes/train_finetune/optimizer-adam.json)；完整四入口模板：`canvas --template train`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/train_finetune
canvas --run optimizer-adam.json --result-file receipt.json
```

**结果与判读**：

完成轮次为 2；末轮训练损失为 2.69e-3；末轮验证损失为 1.18e-3。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/optimizer-adam/receipt.json`)

### 同一训练数据 · schedulefree 优化器

Schedule-Free 方法区分梯度更新序列与用于评价的平均参数。对更新序列 $z_t$，加权平均可递推为

$$
x_t=(1-c_t)x_{t-1}+c_t z_t
$$ (eq-schedule-free)

混合系数由优化器管理。评估应使用后端的评价状态，避免把训练过程中的临时参数直接与 Adam 的验证结果比较。

**运行与参数**：操作：`train`；输入：[同例输入](../../examples/calculation_modes/train_finetune/optimizer-schedulefree.json)；完整四入口模板：`canvas --template train`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/train_finetune
canvas --run optimizer-schedulefree.json --result-file receipt.json
```

**结果与判读**：

完成轮次为 2；末轮训练损失为 2.46e-3；末轮验证损失为 1.17e-3。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/optimizer-schedulefree/receipt.json`)

## 缺陷、界面和断裂

### Al · 空位迁移的 NEB 势垒

对同一组路径图像，分别以初末端能量为零点。正向势垒见式 {eq}`eq-barrier`，反向势垒为

$$
E_a^{\mathrm{rev}}=E_{\mathrm{saddle}}-E_{\mathrm{final}}
$$ (eq-reverse)

两势垒之差应等于末态减初态的能量差。独立比较时核对迁移原子和空位方向。

**运行与参数**：操作：`defect`；输入：[同例输入](../../examples/defect/migration.json)；完整四入口模板：`canvas --template defect`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/defect
canvas --run migration.json --result-file receipt.json
```

**结果与判读**：

正向迁移势垒为 0.33 eV；反向迁移势垒为 0.33 eV。 正反势垒相等对应两端态在现有精度内等能。研究迁移速率还需要检查鞍点收敛和温度条件。

原始记录 (本地归档 `benchmark/defect/Al/n2/migration/sample_defects.json`)

### 周期 Cu/Ni 界面形成

从周期异质界面的总能中扣除匹配成分的参考能，按重复界面的总面积归一。

$$
\gamma_{\mathrm{int}}=\frac{E_{\mathrm{cell}}-\sum_s N_s\mu_s}{n_{\mathrm{int}} A}
$$ (eq-interface)

匹配两侧面内晶格时，令 $A$ 为候选下层基底，$B$ 为按指定扭角旋转后的候选上层基底。形变 $F$ 把上层基底带到下层公共面内晶格。限幅以主工程应变衡量。

$$
BF=A,\qquad \epsilon_{\max}=\max_i|s_i(F)-1|.
$$ (eq-interface-misfit)

$B$ 含指定扭角与匹配后的上层整数超胞，$A$ 是对应的下层基底。代码要求 $F$ 为对称伸缩，拒绝剩余转动。允许的小正伸缩范围内，$s_i$ 与 $F$ 的本征值相同，$s_i-1$ 是工程应变。先比较允许的低面积胞，再比最大应变。界面过剩量按实际保留的界面数折算，见 {eq}`eq-interface`。

参考结构是否同样受面内应变约束会改变结果。周期胞包含几个界面必须按构型计数。

**运行与参数**：操作：`interface`；输入：[同例输入](../../examples/interface/periodic-formation.json)；完整四入口模板：`canvas --template interface`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/interface
canvas --run periodic-formation.json --result-file receipt.json
```

**结果与判读**：

周期接触数为 2；最低界面能为 0.38 J/m²。 按实际界面面积归一，并检查周期胞中的接触面数量；位移步长会影响采样到的牵引峰。

原始记录 (本地归档 `benchmark/interface/periodic/python/sample_interface.json`)

### Cu Σ5 扭转晶界

单质晶界的参考是同一势、相同元素的体相每原子能量。

$$
\gamma_{\mathrm{GB}}=\frac{E_{\mathrm{GB}}-N e_{\mathrm{bulk}}}{n_{\mathrm{GB}}A}
$$ (eq-gb)

若周期胞包含两个不等价界面，这一结果是面积加权平均值。

**运行与参数**：操作：`interface`；输入：[同例输入](../../examples/interface/sigma5-grain-boundary.json)；完整四入口模板：`canvas --template interface`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/interface
canvas --run sigma5-grain-boundary.json --result-file receipt.json
```

**结果与判读**：

周期接触数为 2；最低界面能为 2.14 J/m²。 按实际界面面积归一，并检查周期胞中的接触面数量；位移步长会影响采样到的牵引峰。

原始记录 (本地归档 `benchmark/interface/sigma5/python/sample_interface.json`)

### Cu/Ni · 界面张开

在固定面内面积下比较接触态和张开态，单位面积能量增量见式 {eq}`eq-opening`。大位移平台给出分离功，曲线最陡处给出峰值牵引，两者量纲不同。

**运行与参数**：操作：`fracture`；输入：[同例输入](../../examples/fracture/cohesive-interface.json)；完整四入口模板：`canvas --template fracture`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/fracture
canvas --run cohesive-interface.json --result-file receipt.json
```

**结果与判读**：

清洁界面张开功为 5.01 J/m²；采样牵引峰值为 25.21 GPa。 按实际界面面积归一，并检查周期胞中的接触面数量；位移步长会影响采样到的牵引峰。

原始记录 (本地归档 `benchmark/fracture/cli/CuNi_json_fracture.json`)

### Cu Σ5 · 晶界张开及 Ni 偏析对照

先用式 {eq}`eq-seg` 比较同成分 Ni 在晶界和体相参考位点的能量，再用式 {eq}`eq-opening` 比较张开代价。偏析有利与界面抗张开能力增强是两个独立判断。

**运行与参数**：操作：`fracture`；输入：[同例输入](../../examples/fracture/cohesive-grain-boundary.json)；完整四入口模板：`canvas --template fracture`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/fracture
canvas --run cohesive-grain-boundary.json --result-file receipt.json
```

**结果与判读**：

清洁界面张开功为 1.86 J/m²；采样牵引峰值为 17.48 GPa。 按实际界面面积归一，并检查周期胞中的接触面数量；位移步长会影响采样到的牵引峰。

原始记录 (本地归档 `benchmark/fracture/cli/Sigma5_json_fracture.json`)

## 声子、TDEP 及力常数交换

### AlN · 以归档 Born 电荷计算 Γ 邻近 LO–TO 分裂

对趋向 Γ 的给定方向 $\hat q$，长程库仑项依赖 Born 有效电荷 $Z^*$ 与高频介电张量。下式采用高斯单位约定，$\Omega$ 是原胞体积。

$$
D^{\mathrm{NA}}_{i\alpha,j\beta}=\frac{4\pi e^2}{\Omega\sqrt{M_iM_j}}\frac{(\hat q Z_i^*)_\alpha(\hat q Z_j^*)_\beta}{\hat q^{\mathsf T}\epsilon_\infty\hat q}
$$ (eq-nac)

非解析极限依赖方向。比较纵、横光学支前，先固定趋近方向和原胞取向。

**运行与参数**：操作：`phonon`；输入：[同例输入](../../examples/phonon_AlN/resolved-nac.json)；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/phonon_AlN
canvas --run resolved-nac.json --result-file receipt.json
```

**结果与判读**：

Γ 附近关闭 NAC 的频率上限为 21.50 THz；Wang NAC 频率上限为 26.89 THz。 在相同波矢和模式下比较频率，将温度或非解析校正导致的差异与采样波动分开。

原始记录 (本地归档 `benchmark/phonon_wang_nac/results/final/AlN/verification.json`)

**补充说明**：确保 IFC 的原胞与超胞顺序一致。比较 DOS 时保持频率样本和归一化一致。

### 金刚石 · 300.00 K 随机采样 TDEP

在指定温度抽取位移，用势函数求力并扣除基线 IFC2 所预测的力。对每个原胞基元收集所有平移等价中心，把位移按相对平移重排，展平为设计矩阵 $A$，把三分量残差力排成 $B$。两个矩阵按列中心化后做岭回归。

$$
X_*=\underset{X}{\operatorname{arg\,min}}\bigl(\|AX-B\|_F^2+\alpha\|X\|_F^2\bigr)
$$ (eq-tdep)

写出加回基线的步骤，可以区分训练得到的修正量和最终输出的力常数。

$$
\Phi_{\rm eff}=\mathcal P_{\rm IFC}\bigl(\Phi_{\rm base}+\Delta\Phi\bigr)
$$ (eq-tdep-add-back)

$\Delta\Phi$ 在加回前已完成相对平移索引重排。$\mathcal P_{\rm IFC}$ 只代表启用的后处理，块对称化和 ASR 可分别配置。轨迹与随机位移共享本回归形式，样本来源不同。

$\alpha$ 为岭系数。用增广矩阵求解最小二乘后，将 $-X_*^{\mathsf T}$ 重排为 $\Delta\Phi$，加回基线再施加力常数约束。未充分采样的方向依赖基线和正则化。

**运行与参数**：操作：`phonon`；输入：[同例输入](../../examples/tdep_diamond/material-tdep-300.json)；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tdep_diamond
canvas --run material-tdep-300.json --result-file receipt.json
```

**结果与判读**：

温度为 300 K；Γ 光学频率为 37.44 THz。 在相同波矢和模式下比较频率，将温度或非解析校正导致的差异与采样波动分开。

原始记录 (本地归档 `benchmark/phonon_tdep_diamond/summary.json`)

**补充说明**：确保 IFC 的原胞与超胞顺序一致。比较 DOS 时保持频率样本和归一化一致。

### 金刚石 · 900.00 K 随机采样 TDEP

仍采用式 {eq}`eq-tdep`。提高温度会改变被采样的位移范围。比较同一波矢的模式时应检查本征矢重叠，避免把支序交换误读成频率突变。

**运行与参数**：操作：`phonon`；输入：[同例输入](../../examples/tdep_diamond/material-tdep-900.json)；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tdep_diamond
canvas --run material-tdep-900.json --result-file receipt.json
```

**结果与判读**：

温度为 900 K；Γ 光学频率为 37.65 THz。 在相同波矢和模式下比较频率，将温度或非解析校正导致的差异与采样波动分开。

原始记录 (本地归档 `benchmark/phonon_tdep_diamond/summary.json`)

**补充说明**：确保 IFC 的原胞与超胞顺序一致。比较 DOS 时保持频率样本和归一化一致。

### Si · tetrahedron 声子 DOS

在每个四面体内用重心坐标线性插值频率，再对等频截面求贡献。

$$
\nu(\mathbf q)=\sum_{a=1}^4\lambda_a(\mathbf q)\nu_a,\qquad\sum_a\lambda_a=1
$$ (eq-tetra)

四面体内低于给定频率的体积分数对频率的导数给出 DOS。用式 {eq}`eq-dos-count` 检查总模数。

**运行与参数**：操作：`phonon`；输入：[同例输入](../../examples/mode_validation/ifc_Si/dos-tetrahedron.json)；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/ifc_Si
canvas --run dos-tetrahedron.json --result-file receipt.json
```

**结果与判读**：

DOS 积分为 **6.00 个模/原胞**，符合两原子原胞的 $3N$。路径最高频率 **17.83 THz** 保持一致；积分方法主要影响 DOS 峰形和平滑程度。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/dos-tetrahedron/receipt.json`)

**补充说明**：确保 IFC 的原胞与超胞顺序一致。比较 DOS 时保持频率样本和归一化一致。

### Si · blochl 声子 DOS

Blöchl 修正针对投影随波矢变化的积分权重。对常数投影，修正项的顶点和应抵消。

$$
\sum_{a=1}^4\Delta w_a=0
$$ (eq-blochl)

对一个四面体的累计占有权重，频率为 $e_i$ 的顶点修正量为

$$
\Delta w_i(\nu)=\frac{D_T(\nu)}{40}\sum_j(e_j-e_i).
$$ (eq-blochl-cumulative)

$D_T$ 为该四面体对频率的态密度核。以顶点投影 $X_i$ 加权后，先求累计修正，再对频率求数值导数加到投影 DOS。

$$
\Delta g_{X,T,b}(\nu)=\frac{d}{d\nu}\sum_i X_{i,T,b}\Delta w_{i,T,b}(\nu)
$$ (eq-blochl-pdos)

将 {eq}`eq-blochl-cumulative` 的局部修正写成 $\Delta w_{i,T,b}$，其中 $T$ 标记四面体、$b$ 标记声子支。此处 $N_T$ 为每支的全网格四面体数。先对分支和单元累计投影占有量修正。

$$
\Delta N_X(\nu)=\frac1{N_T}\sum_{b,T}\sum_{i=1}^4
X_{i,T,b}\,\Delta w_{i,T,b}(\nu) .
$$ (eq-blochl-global)

对该累计量求频率导数，才得到程序加到整条 PDOS 的修正。

$$
g_X^{\rm B}(\nu)=g_X^{\rm LTM}(\nu)+\frac{d\,\Delta N_X}{d\nu}.
$$ (eq-blochl-global-dos)

程序在输出频率网格用数值梯度计算导数。$X$ 为常数时，单个四面体的顶点修正相消，总 DOS 沿用线性四面体法。若只积分正频谱，截窗遵循同一计算设置。

单四面体的修正与整区修正的区别见 {eq}`eq-blochl-pdos` 和 {eq}`eq-blochl-global-dos`。

因此总 DOS 相同不足以检验每个原子的投影修正，仍需看分量。

**运行与参数**：操作：`phonon`；输入：[同例输入](../../examples/mode_validation/ifc_Si/dos-blochl.json)；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/ifc_Si
canvas --run dos-blochl.json --result-file receipt.json
```

**结果与判读**：

DOS 积分为 **6.00 个模/原胞**，符合两原子原胞的 $3N$。路径最高频率 **17.83 THz** 保持一致；积分方法主要影响 DOS 峰形和平滑程度。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/dos-blochl/receipt.json`)

**补充说明**：确保 IFC 的原胞与超胞顺序一致。比较 DOS 时保持频率样本和归一化一致。

### Si · ltm 声子 DOS

LTM 采用式 {eq}`eq-tetra` 的分片线性频率。对单位投影，积分等于四面体内满足频率条件的相对体积；与修正方法比较时应使用相同网格。

**运行与参数**：操作：`phonon`；输入：[同例输入](../../examples/mode_validation/ifc_Si/dos-ltm.json)；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/ifc_Si
canvas --run dos-ltm.json --result-file receipt.json
```

**结果与判读**：

DOS 积分为 **6.00 个模/原胞**，符合两原子原胞的 $3N$。路径最高频率 **17.83 THz** 保持一致；积分方法主要影响 DOS 峰形和平滑程度。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/dos-ltm/receipt.json`)

**补充说明**：确保 IFC 的原胞与超胞顺序一致。比较 DOS 时保持频率样本和归一化一致。

### Si · gaussian 声子 DOS

以高斯核替换式 {eq}`eq-dos` 中的 δ 函数。这里宽度 $\sigma$ 是标准差。

$$
K_\sigma(x)=\frac{\exp[-x^2/(2\sigma^2)]}{\sqrt{2\pi}\sigma}
$$ (eq-gauss)

实际计算还按频率网格上的积分归一。过宽会合并相邻峰。

**运行与参数**：操作：`phonon`；输入：[同例输入](../../examples/mode_validation/ifc_Si/dos-gaussian.json)；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/ifc_Si
canvas --run dos-gaussian.json --result-file receipt.json
```

**结果与判读**：

DOS 积分为 **6.00 个模/原胞**，符合两原子原胞的 $3N$。路径最高频率 **17.83 THz** 保持一致；积分方法主要影响 DOS 峰形和平滑程度。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/dos-gaussian/receipt.json`)

**补充说明**：确保 IFC 的原胞与超胞顺序一致。比较 DOS 时保持频率样本和归一化一致。

### Si · lorentzian 声子 DOS

洛伦兹核的半高半宽 $\gamma$ 等于输入宽度的一半。

$$
K_\gamma(x)=\frac{\gamma}{\pi(x^2+\gamma^2)}
$$ (eq-lorentz)

与高斯相比，远离峰心的尾部衰减较慢。程序按所取频率网格重新归一。

**运行与参数**：操作：`phonon`；输入：[同例输入](../../examples/mode_validation/ifc_Si/dos-lorentzian.json)；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/ifc_Si
canvas --run dos-lorentzian.json --result-file receipt.json
```

**结果与判读**：

DOS 积分为 **6.00 个模/原胞**，符合两原子原胞的 $3N$。路径最高频率 **17.83 THz** 保持一致；积分方法主要影响 DOS 峰形和平滑程度。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/dos-lorentzian/receipt.json`)

**补充说明**：确保 IFC 的原胞与超胞顺序一致。比较 DOS 时保持频率样本和归一化一致。

### Si · IFC2 导入与 txt 导出

读回二阶力常数后，先对齐原胞、超胞与笛卡尔分量顺序。用最大绝对偏差检查格式转换。

$$
\delta_p=\max_I|\Phi^{(p)}_{I,\mathrm{out}}-\Phi^{(p)}_{I,\mathrm{in}}|
$$ (eq-ifc-roundtrip)

这里 $I$ 遍历全部分量，$p=2$ 时单位为 eV/Å²。文本有效位数会限制往返精度。

**运行与参数**：操作：`phonon`；输入：[同例输入](../../examples/mode_validation/ifc_Si/ifc2-txt.json)；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/ifc_Si
canvas --run ifc2-txt.json --result-file receipt.json
```

**结果与判读**：

路径频率上限为 17.83 THz；零点能为 0.14 eV/晶胞；总 DOS 积分为 6.00 每原胞模数。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/ifc2-txt/receipt.json`)

**补充说明**：确保 IFC 的原胞与超胞顺序一致。比较 DOS 时保持频率样本和归一化一致。

### Si · IFC2 导入与 hdf5 导出

HDF5 数组的首维可能只枚举原胞原子。先按原胞到超胞的映射统一表示，再以式 {eq}`eq-ifc-roundtrip` 检查二阶张量。相同形状不能保证原子顺序相同。

**运行与参数**：操作：`phonon`；输入：[同例输入](../../examples/mode_validation/ifc_Si/ifc2-hdf5.json)；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/ifc_Si
canvas --run ifc2-hdf5.json --result-file receipt.json
```

**结果与判读**：

路径频率上限为 17.83 THz；零点能为 0.14 eV/晶胞；总 DOS 积分为 6.00 每原胞模数。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/ifc2-hdf5/receipt.json`)

**补充说明**：确保 IFC 的原胞与超胞顺序一致。比较 DOS 时保持频率样本和归一化一致。

### Si · IFC2 导入与 npz 导出

NPZ 中的二阶张量须配套原晶胞和质量。除比较式 {eq}`eq-ifc-roundtrip` 外，还可在同一波矢按式 {eq}`eq-dynamical` 重建动力学矩阵，核对相位约定。

**运行与参数**：操作：`phonon`；输入：[同例输入](../../examples/mode_validation/ifc_Si/ifc2-npz.json)；完整四入口模板：`canvas --template phonon`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/ifc_Si
canvas --run ifc2-npz.json --result-file receipt.json
```

**结果与判读**：

路径频率上限为 17.83 THz；零点能为 0.14 eV/晶胞；总 DOS 积分为 6.00 每原胞模数。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/ifc2-npz/receipt.json`)

**补充说明**：确保 IFC 的原胞与超胞顺序一致。比较 DOS 时保持频率样本和归一化一致。

### Si · IFC3 导入与 hdf5 导出

三阶张量每个原子三元组有 27 个笛卡尔分量。将 HDF5 紧凑表示与完整表示映射到相同原子次序后，式 {eq}`eq-ifc-roundtrip` 取 $p=3$，偏差单位为 eV/Å³。

**运行与参数**：操作：`anharmonic`；输入：[同例输入](../../examples/mode_validation/ifc_Si/ifc3-hdf5.json)；完整四入口模板：`canvas --template anharmonic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/ifc_Si
canvas --run ifc3-hdf5.json --result-file receipt.json
```

**结果与判读**：

IFC3 张量形状为 2 × 3 × 54 × 3 × 54 × 3；元素最大绝对值为 27.39 eV/Å³。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/ifc3-hdf5/receipt.json`)

**补充说明**：保存相同的超胞映射。紧凑与完整 IFC3 的形状不同。

### Si · IFC3 导入与 npz 导出

读取引擎保存的 NPZ 时同时核对超胞平移和原子三元组。按式 {eq}`eq-ifc-roundtrip` 比较对应分量，不能把沿不同轴排列的数组直接展平相减。

**运行与参数**：操作：`anharmonic`；输入：[同例输入](../../examples/mode_validation/ifc_Si/ifc3-npz.json)；完整四入口模板：`canvas --template anharmonic`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/mode_validation/ifc_Si
canvas --run ifc3-npz.json --result-file receipt.json
```

**结果与判读**：

IFC3 张量形状为 2 × 3 × 54 × 3 × 54 × 3；元素最大绝对值为 27.39 eV/Å³。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/ifc3-npz/receipt.json`)

**补充说明**：保存相同的超胞映射。紧凑与完整 IFC3 的形状不同。

### FCC Ar · gaussian 反折叠 DOS

对式 {eq}`eq-unfold-dos` 中的各峰使用式 {eq}`eq-gauss` 展宽，检查积分时保留投影权重。

**运行与参数**：操作：`unfolding`；输入：[同例输入](../../examples/calculation_modes/unfolding_dos/unfold-dos-gaussian.json)；完整四入口模板：`canvas --template unfolding`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/unfolding_dos
canvas --run unfold-dos-gaussian.json --result-file receipt.json
```

**结果与判读**：

波矢点数为 45；最高频率为 2.12 THz；反折叠 DOS 积分为 3.00。 最高频率描述频谱范围，积分用于核对全谱权重。比较峰位时要用同样的力常数、网格和归一化。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/unfold-dos-gaussian/receipt.json`)

### FCC Ar · blochl 反折叠 DOS

以式 {eq}`eq-project` 的权重作四面体顶点投影。Blöchl 修正满足式 {eq}`eq-blochl`，先比较各投影之和，再看单个分量。

**运行与参数**：操作：`unfolding`；输入：[同例输入](../../examples/calculation_modes/unfolding_dos/unfold-dos-blochl.json)；完整四入口模板：`canvas --template unfolding`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/unfolding_dos
canvas --run unfold-dos-blochl.json --result-file receipt.json
```

**结果与判读**：

波矢点数为 45；最高频率为 2.12 THz；反折叠 DOS 积分为 3.00。 最高频率描述频谱范围，积分用于核对全谱权重。比较峰位时要用同样的力常数、网格和归一化。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/unfold-dos-blochl/receipt.json`)

### FCC Ar · ltm 反折叠 DOS

在四面体内按式 {eq}`eq-tetra` 插值，累积带有反折叠权重的等频截面。离散路径点不提供四面体体积。

**运行与参数**：操作：`unfolding`；输入：[同例输入](../../examples/calculation_modes/unfolding_dos/unfold-dos-ltm.json)；完整四入口模板：`canvas --template unfolding`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/unfolding_dos
canvas --run unfold-dos-ltm.json --result-file receipt.json
```

**结果与判读**：

波矢点数为 45；最高频率为 2.12 THz；反折叠 DOS 积分为 3.00。 最高频率描述频谱范围，积分用于核对全谱权重。比较峰位时要用同样的力常数、网格和归一化。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/unfold-dos-ltm/receipt.json`)

### FCC Ar · 使用 stochastic TDEP 的反折叠

对随机位移样本拟合式 {eq}`eq-tdep`，再用式 {eq}`eq-project` 将有效模投影回宿主原胞。温度改变拟合对象，投影不会自行引入温度展宽。

**运行与参数**：操作：`unfolding`；输入：[同例输入](../../examples/calculation_modes/unfolding_dos/unfold-tdep-stochastic.json)；完整四入口模板：`canvas --template unfolding`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/unfolding_dos
canvas --run unfold-tdep-stochastic.json --result-file receipt.json
```

**结果与判读**：

波矢点数为 45；最高频率为 2.27 THz；反折叠 DOS 积分为 3.00。 最高频率描述频谱范围，积分用于核对全谱权重。比较峰位时要用同样的力常数、网格和归一化。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/unfold-tdep-stochastic/receipt.json`)

### FCC Ar · 使用 md TDEP 的反折叠

从平衡轨迹中配对读取位移与力，按式 {eq}`eq-tdep` 回归后执行式 {eq}`eq-fold` 的路径折回。相邻帧相关会降低独立样本数。

**运行与参数**：操作：`unfolding`；输入：[同例输入](../../examples/calculation_modes/unfolding_dos/unfold-tdep-md.json)；完整四入口模板：`canvas --template unfolding`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/unfolding_dos
canvas --run unfold-tdep-md.json --result-file receipt.json
```

**结果与判读**：

波矢点数为 45；最高频率为 2.39 THz；反折叠 DOS 积分为 3.00。 最高频率描述频谱范围，积分用于核对全谱权重。比较峰位时要用同样的力常数、网格和归一化。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/unfold-tdep-md/receipt.json`)

## 弹性、弛豫、滑移及热力学

### FCC Ar · auto EOS 拟合

自动选择时在成功拟合的候选中比较 BIC。设 $n$ 为体积点数，$k$ 为拟合参数数，能量以 eV 计。

$$
\mathrm{BIC}=n\ln[\max(\mathrm{MSE},10^{-16})]+k\ln n
$$ (eq-bic)

值越小排名越靠前。增加参数必须足以抵消复杂度惩罚；该分数不能保证采样区间外的外推可靠。

**运行与参数**：操作：`eos`；输入：[同例输入](../../examples/tutorial_calls/eos_Ar/eos-auto.json)；完整四入口模板：`canvas --template eos`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/eos_Ar
canvas --run eos-auto.json --result-file receipt.json
```

**结果与判读**：

平衡体积为 38.41 Å³/原胞；体积模量为 2.28 GPa；拟合 RMSE为 1.88e-5 eV。 对同一组能量–体积样本，平衡体积取决于最低点，体模量取决于该处曲率。拟合残差小不代表高压外推准确。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/eos-auto/receipt.json`)

**补充说明**：同时比较拟合误差与稳定分支范围。相同采样条件才能比较模型差异。

### FCC Ar · bm4 EOS 拟合

沿用式 {eq}`eq-strain-eos` 的欧拉应变。四阶项引入体模量对压力的二阶导数。

$$
c=B_0 B''_0+B'_0(B'_0-7)+143/9
$$ (eq-bm4-coef)

$$
E=E_0+\frac92 B_0V_0[f^2+(B'_0-4)f^3+\tfrac34 c f^4]
$$ (eq-bm4)

窄体积窗内四次项很小，拟合残差下降未必意味着 $B''_0$ 已确定。

**运行与参数**：操作：`eos`；输入：[同例输入](../../examples/tutorial_calls/eos_Ar/eos-bm4.json)；完整四入口模板：`canvas --template eos`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/eos_Ar
canvas --run eos-bm4.json --result-file receipt.json
```

**结果与判读**：

平衡体积为 38.43 Å³/原胞；体积模量为 2.18 GPa；拟合 RMSE为 2.87e-5 eV。 对同一组能量–体积样本，平衡体积取决于最低点，体模量取决于该处曲率。拟合残差小不代表高压外推准确。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/eos-bm4/receipt.json`)

**补充说明**：同时比较拟合误差与稳定分支范围。相同采样条件才能比较模型差异。

### FCC Ar · murnaghan EOS 拟合

Murnaghan 模型令体模量随压力线性变化。对非零 $B'_0$，积分后得到

$$
P(V)=\frac{B_0}{B'_0}\left[(V_0/V)^{B'_0}-1\right]
$$ (eq-murnaghan)

在平衡体积处压力为零，导数恢复输入的 $B_0$。

**运行与参数**：操作：`eos`；输入：[同例输入](../../examples/tutorial_calls/eos_Ar/eos-murnaghan.json)；完整四入口模板：`canvas --template eos`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/eos_Ar
canvas --run eos-murnaghan.json --result-file receipt.json
```

**结果与判读**：

平衡体积为 38.43 Å³/原胞；体积模量为 2.14 GPa；拟合 RMSE为 3.27e-5 eV。 对同一组能量–体积样本，平衡体积取决于最低点，体模量取决于该处曲率。拟合残差小不代表高压外推准确。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/eos-murnaghan/receipt.json`)

**补充说明**：同时比较拟合误差与稳定分支范围。相同采样条件才能比较模型差异。

### FCC Ar · vinet EOS 拟合

按式 {eq}`eq-vinet` 计算压力。对给定外压，仅在体模量为正且与平衡体积连通的支上反解体积。压缩超过采样范围时要单独检查外推。

**运行与参数**：操作：`eos`；输入：[同例输入](../../examples/tutorial_calls/eos_Ar/eos-vinet.json)；完整四入口模板：`canvas --template eos`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/eos_Ar
canvas --run eos-vinet.json --result-file receipt.json
```

**结果与判读**：

平衡体积为 38.42 Å³/原胞；体积模量为 2.19 GPa；拟合 RMSE为 2.73e-5 eV。 对同一组能量–体积样本，平衡体积取决于最低点，体模量取决于该处曲率。拟合残差小不代表高压外推准确。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/eos-vinet/receipt.json`)

**补充说明**：同时比较拟合误差与稳定分支范围。相同采样条件才能比较模型差异。

### FCC Ar · sj EOS 拟合

SJ 模型在逆长度变量上拟合三次多项式。

$$
E(V)=\sum_{k=0}^3c_k V^{-k/3}
$$ (eq-sj)

从驻点中选取正体积、正曲率的极小值。多项式系数本身不能直接读作体模量。

**运行与参数**：操作：`eos`；输入：[同例输入](../../examples/tutorial_calls/eos_Ar/eos-sj.json)；完整四入口模板：`canvas --template eos`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/eos_Ar
canvas --run eos-sj.json --result-file receipt.json
```

**结果与判读**：

平衡体积为 38.41 Å³/原胞；体积模量为 2.25 GPa；拟合 RMSE为 2.16e-5 eV。 对同一组能量–体积样本，平衡体积取决于最低点，体模量取决于该处曲率。拟合残差小不代表高压外推准确。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/eos-sj/receipt.json`)

**补充说明**：同时比较拟合误差与稳定分支范围。相同采样条件才能比较模型差异。

### FCC Ar · poirier_tarantola EOS 拟合

定义对数应变 $y=\ln(V/V_0)$，Poirier–Tarantola 模型的能量展开为

$$
E=E_0+B_0V_0\left[\frac{y^2}{2}-\frac{B'_0-2}{6}y^3\right]
$$ (eq-pt-eos)

二次项决定平衡曲率，三次项区分压缩与膨胀两侧。

**运行与参数**：操作：`eos`；输入：[同例输入](../../examples/tutorial_calls/eos_Ar/eos-poirier_tarantola.json)；完整四入口模板：`canvas --template eos`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/eos_Ar
canvas --run eos-poirier_tarantola.json --result-file receipt.json
```

**结果与判读**：

平衡体积为 38.41 Å³/原胞；体积模量为 2.28 GPa；拟合 RMSE为 1.88e-5 eV。 对同一组能量–体积样本，平衡体积取决于最低点，体模量取决于该处曲率。拟合残差小不代表高压外推准确。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/eos-poirier_tarantola/receipt.json`)

**补充说明**：同时比较拟合误差与稳定分支范围。相同采样条件才能比较模型差异。

### FCC Ar · anton_schmidt EOS 拟合

Anton–Schmidt 模型把体积幂律与对数应变相乘。

$$
P=-B_0(V/V_0)^{-B'_0/2}\ln(V/V_0)
$$ (eq-anton)

体积小于平衡体积时对数项为负，对应正的压缩压力。

**运行与参数**：操作：`eos`；输入：[同例输入](../../examples/tutorial_calls/eos_Ar/eos-anton_schmidt.json)；完整四入口模板：`canvas --template eos`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/eos_Ar
canvas --run eos-anton_schmidt.json --result-file receipt.json
```

**结果与判读**：

平衡体积为 38.42 Å³/原胞；体积模量为 2.18 GPa；拟合 RMSE为 2.81e-5 eV。 对同一组能量–体积样本，平衡体积取决于最低点，体模量取决于该处曲率。拟合残差小不代表高压外推准确。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/eos-anton_schmidt/receipt.json`)

**补充说明**：同时比较拟合误差与稳定分支范围。相同采样条件才能比较模型差异。

### FCC Ar · parabolic EOS 拟合

抛物线只保留平衡点附近的二阶项。

$$
E=E_0+\frac{B_0}{2V_0}(V-V_0)^2
$$ (eq-parabola)

它约束了高阶压力响应，只适合局部曲率估计。

**运行与参数**：操作：`eos`；输入：[同例输入](../../examples/tutorial_calls/eos_Ar/eos-parabolic.json)；完整四入口模板：`canvas --template eos`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/eos_Ar
canvas --run eos-parabolic.json --result-file receipt.json
```

**结果与判读**：

平衡体积为 38.95 Å³/原胞；体积模量为 2.38 GPa；拟合 RMSE为 2.12e-4 eV。 对同一组能量–体积样本，平衡体积取决于最低点，体模量取决于该处曲率。拟合残差小不代表高压外推准确。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/eos-parabolic/receipt.json`)

**补充说明**：同时比较拟合误差与稳定分支范围。相同采样条件才能比较模型差异。

### FCC Ar · taylor EOS 拟合

本版本将 Taylor 名称映射到式 {eq}`eq-parabola` 的二阶模型。相同输入下两者给出相同曲线，不能把它们视为独立模型的交叉验证。

**运行与参数**：操作：`eos`；输入：[同例输入](../../examples/tutorial_calls/eos_Ar/eos-taylor.json)；完整四入口模板：`canvas --template eos`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/eos_Ar
canvas --run eos-taylor.json --result-file receipt.json
```

**结果与判读**：

平衡体积为 38.95 Å³/原胞；体积模量为 2.38 GPa；拟合 RMSE为 2.12e-4 eV。 对同一组能量–体积样本，平衡体积取决于最低点，体模量取决于该处曲率。拟合残差小不代表高压外推准确。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/eos-taylor/receipt.json`)

**补充说明**：同时比较拟合误差与稳定分支范围。相同采样条件才能比较模型差异。

### FCC Ar · bm4 的 QHA 体积拟合

在每个温度用式 {eq}`eq-bm4` 拟合自由能而非静态能量。由式 {eq}`eq-qha-b` 在当温度极小点取曲率，检查高阶项对体积窗口的敏感性。

**运行与参数**：操作：`qha`；输入：[同例输入](../../examples/tutorial_calls/qha_Ar/qha-bm4.json)；完整四入口模板：`canvas --template qha`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/qha_Ar
canvas --run qha-bm4.json --result-file receipt.json
```

**结果与判读**：

最高温度为 40.00 K；最高温度平衡体积为 43.57 Å³/原胞；最高温度等温体模量为 0.45 GPa。 在同一温度比较体积和体模量，后者对自由能曲率更敏感。先检查最低点是否位于采样体积窗口内。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/qha-bm4/receipt.json`)

**补充说明**：压力取压缩为正；比较时固定温度和晶胞归一化。

### FCC Ar · murnaghan 的 QHA 体积拟合

对每条等温自由能曲线采用式 {eq}`eq-murnaghan` 对应的模型。指定外压时查找与该外压一致的稳定解。

**运行与参数**：操作：`qha`；输入：[同例输入](../../examples/tutorial_calls/qha_Ar/qha-murnaghan.json)；完整四入口模板：`canvas --template qha`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/qha_Ar
canvas --run qha-murnaghan.json --result-file receipt.json
```

**结果与判读**：

最高温度为 40.00 K；最高温度平衡体积为 43.48 Å³/原胞；最高温度等温体模量为 0.55 GPa。 在同一温度比较体积和体模量，后者对自由能曲率更敏感。先检查最低点是否位于采样体积窗口内。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/qha-murnaghan/receipt.json`)

**补充说明**：压力取压缩为正；比较时固定温度和晶胞归一化。

### FCC Ar · vinet 的 QHA 体积拟合

用式 {eq}`eq-vinet` 对应的能量形式拟合各温度自由能，分别求平衡体积。相邻温度的体积差会进入式 {eq}`eq-qha-alpha`。

**运行与参数**：操作：`qha`；输入：[同例输入](../../examples/tutorial_calls/qha_Ar/qha-vinet.json)；完整四入口模板：`canvas --template qha`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/qha_Ar
canvas --run qha-vinet.json --result-file receipt.json
```

**结果与判读**：

最高温度为 40.00 K；最高温度平衡体积为 43.49 Å³/原胞；最高温度等温体模量为 0.47 GPa。 在同一温度比较体积和体模量，后者对自由能曲率更敏感。先检查最低点是否位于采样体积窗口内。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/qha-vinet/receipt.json`)

**补充说明**：压力取压缩为正；比较时固定温度和晶胞归一化。

### FCC Ar · poirier_tarantola 的 QHA 体积拟合

按式 {eq}`eq-pt-eos` 在对数体积变量上拟合等温自由能。比较不同温度时要保证极小值没有越出采样窗口。

**运行与参数**：操作：`qha`；输入：[同例输入](../../examples/tutorial_calls/qha_Ar/qha-poirier_tarantola.json)；完整四入口模板：`canvas --template qha`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/qha_Ar
canvas --run qha-poirier_tarantola.json --result-file receipt.json
```

**结果与判读**：

最高温度为 40.00 K；最高温度平衡体积为 42.82 Å³/原胞；最高温度等温体模量为 0.51 GPa。 在同一温度比较体积和体模量，后者对自由能曲率更敏感。先检查最低点是否位于采样体积窗口内。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/qha-poirier_tarantola/receipt.json`)

**补充说明**：压力取压缩为正；比较时固定温度和晶胞归一化。

### FCC Ar · 有压准谐近似

外压下自由能最小化遵循式 {eq}`eq-pressure-min`。压力按压缩为正，若压力用 GPa、体积用 Å³，则需换算功的单位。

$$
PV\,[\mathrm{eV}]\simeq P\,[\mathrm{GPa}]\,V\,[\text{Å}^3]/160.22
$$ (eq-pv)

上式的换算因子按显示精度取近似值，数值计算应保留完整常数。

**运行与参数**：操作：`qha`；输入：[同例输入](../../examples/tutorial_calls/qha_Ar/pressure.json)；完整四入口模板：`canvas --template qha`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/tutorial_calls/qha_Ar
canvas --run pressure.json --result-file receipt.json
```

**结果与判读**：

最高温度为 40.00 K；已报告温压点数为 6；最高温度的零压平衡体积为 43.26 Å³/原胞。 在同一温度比较体积和体模量，后者对自由能曲率更敏感。先检查最低点是否位于采样体积窗口内。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/pressure/receipt.json`)

**补充说明**：压力取压缩为正；比较时固定温度和晶胞归一化。

### 双层 BN · clamped 滑移与有限差分剪切

固定层间结构，沿分数坐标方向作周期中心差分。

$$
\partial_{u_i}\gamma\simeq\frac{\gamma(\mathbf u+h\mathbf e_i)-\gamma(\mathbf u-h\mathbf e_i)}{2h}
$$ (eq-gsfe-diff)

按式 {eq}`eq-traction` 换成笛卡尔恢复切应力。端点差分要跨周期取值。

**运行与参数**：操作：`gsfe`；输入：[同例输入](../../examples/calculation_modes/gsfe_relax_z/clamped-manual.json)；完整四入口模板：`canvas --template gsfe`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/gsfe_relax_z
canvas --run clamped-manual.json --result-file receipt.json
```

**结果与判读**：

采样点数为 9；最大静态剪切应力为 0.14 GPa。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/clamped-manual/receipt.json`)

### 分子最小能量路径 · 线性插值、FIRE 与 PCHIP

先在端点之间放置等间隔图像。

$$
\mathbf R_j=(1-s_j)\mathbf R_0+s_j\mathbf R_M,\qquad s_j=j/M
$$ (eq-linear-path)

按式 {eq}`eq-neb-force` 用 FIRE 优化。PCHIP 只在已有图像间插值，插值峰需结合实际图像的投影力判断。

**运行与参数**：操作：`neb`；输入：[同例输入](../../examples/calculation_modes/neb_idpp-quickmin/linear-fire-pchip.json)；完整四入口模板：`canvas --template neb`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/neb_idpp-quickmin
canvas --run linear-fire-pchip.json --result-file receipt.json
```

**结果与判读**：

正向能垒为 2.15 eV；反向能垒为 2.15 eV。 正反势垒相等对应两端态在现有精度内等能。研究迁移速率还需要检查鞍点收敛和温度条件。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/linear-fire-pchip/receipt.json`)

### Cu–Au · 单参数正规溶液估计

在理想构型熵上加对称混合焓，每个位点的混合自由能为

$$
\Delta g=\Omega x(1-x)+k_BT[x\ln x+(1-x)\ln(1-x)]
$$ (eq-regular)

常数相互作用参数下，二阶导数为零确定失稳边界。

$$
\frac{k_BT}{x(1-x)}-2\Omega=0
$$ (eq-spinodal)

该边界不同于共切线确定的两相共存边界。

**运行与参数**：操作：`phase`；输入：[同例输入](../../examples/phase_CuAu/regular-solution.json)；完整四入口模板：`canvas --template phase`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/phase_CuAu
canvas --run regular-solution.json --result-file receipt.json
```

**结果与判读**：

正规溶液输入相互作用为 -0.23 eV/原子；有限温计算点数为 6；采样温度中的互溶间隙数为 0。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/regular-solution/receipt.json`)

### FCC Ar · cell 与直接晶胞参数化

晶胞更新时以分数坐标表示随晶格共同变形的部分。以行向量记坐标。

$$
\mathbf r'_i=\mathbf f_i(A+\Delta A)
$$ (eq-cell-step)

是否再允许原子内部弛豫取决于本例设置。变胞收敛还须检查活动应力分量。

**运行与参数**：操作：`relax`；输入：[同例输入](../../examples/calculation_modes/relax_variable-cell/cell-direct.json)；完整四入口模板：`canvas --template relax`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/relax_variable-cell
canvas --run cell-direct.json --result-file receipt.json
```

**结果与判读**：

final_energy为 -0.05；final_stress_residual为 5.43e-3。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/cell-direct/receipt.json`)

### FCC Ar · lattice 与直接晶胞参数化

直接晶格参数化以基矢矩阵为变量。体积由三条基矢的混合积给出。

$$
V=|\det A|
$$ (eq-volume-det)

逐步核对体积与夹角，可发现单看总能量难以识别的畸变。

**运行与参数**：操作：`relax`；输入：[同例输入](../../examples/calculation_modes/relax_variable-cell/lattice-direct.json)；完整四入口模板：`canvas --template relax`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/relax_variable-cell
canvas --run lattice-direct.json --result-file receipt.json
```

**结果与判读**：

final_energy为 -0.05；final_stress_residual为 5.43e-3。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/lattice-direct/receipt.json`)

### FCC Ar · 指数预条件联合弛豫

用正定预条件矩阵重新缩放梯度，得到试探方向。

$$
P d=-\nabla E
$$ (eq-precondition)

指数预条件以邻接距离调整耦合强度。预条件改变迭代路径，最终力与应力仍按物理单位判定。

**运行与参数**：操作：`relax`；输入：[同例输入](../../examples/calculation_modes/relax_variable-cell/precon-exp.json)；完整四入口模板：`canvas --template relax`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/calculation_modes/relax_variable-cell
canvas --run precon-exp.json --result-file receipt.json
```

**结果与判读**：

final_energy为 -0.05；final_stress_residual为 9.43e-3。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/precon-exp/receipt.json`)

### 石墨烯 · 二维面内刚度

石墨烯用面内面积 $A_0$ 归一化弹性能。若从带真空层的三维刚度换算，使用垂直有效高度。

$$
C_{IJ}^{2D}=\frac{V_0}{A_0}C_{IJ}^{3D}
$$ (eq-sheet)

三维刚度用 Pa、高度用 m 时，结果单位为 N/m。增大真空后该量应基本不变。

**运行与参数**：操作：`soec`；输入：[同例输入](../../examples/soec_graphene/manual-graphene.json)；完整四入口模板：`canvas --template soec`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/soec_graphene
canvas --run manual-graphene.json --result-file receipt.json
```

**结果与判读**：

C11为 239.49 N/m；C12为 49.46 N/m；C22为 239.50 N/m。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/manual-graphene/receipt.json`)

### FCC 与 HCP Ar · 用两组同势 QHA 网格比较 Gibbs 自由能

对每个相先按式 {eq}`eq-pressure-min` 求最低 Gibbs 自由能，再统一到每原子基准。

$$
\Delta g=\frac{G_{\mathrm{HCP}}}{N_{\mathrm{HCP}}}-\frac{G_{\mathrm{FCC}}}{N_{\mathrm{FCC}}}
$$ (eq-gibbs-diff)

差值为负时 HCP 在这两个候选中更低。交点只比较已纳入的相。

**运行与参数**：操作：`phase`；输入：[同例输入](../../examples/phase_fcc_hcp_Ar/phase.json)；完整四入口模板：`canvas --template phase`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/phase_fcc_hcp_Ar
canvas --run phase.json --result-file receipt.json
```

**结果与判读**：

温度与压力点对数为 9；零温零压 HCP−FCC Gibbs 差为 1.36e-5 eV/原子；预测交叉数为 3；零压模型交叉温度为 22.80 K。 在同一温度比较体积和体模量，后者对自由能曲率更敏感。先检查最低点是否位于采样体积窗口内。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/argon-gibbs/receipt.json`)

## 自由能估计器

### 固体 Ar · 归档采样的 ti 自由能

设耦合参数 $\lambda$ 连接参考态和目标态，每个窗口提供势能对参数的导数样本。

$$
\Delta F=\int_0^1\left\langle\frac{\partial U_\lambda}{\partial\lambda}\right\rangle_\lambda\,d\lambda
$$ (eq-ti)

对窗口均值 $y_i$ 使用梯形积分。

$$
\Delta F\simeq\sum_i\frac{y_i+y_{i+1}}2(\lambda_{i+1}-\lambda_i)
$$ (eq-ti-grid)

窗口太疏会产生积分偏差，单个窗口还受采样长度限制。

**运行与参数**：操作：`free_energy`；输入：[同例输入](../../examples/free_energy/Ar-ti.json)；完整四入口模板：`canvas --template free_energy`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/free_energy
canvas --run Ar-ti.json --result-file receipt.json
```

**结果与判读**：

自由能差为 -0.20 eV。 在相同温度、两端态定义和能量参考下比较估计量，邻近窗口重叠会影响不确定度。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/Ar-ti/receipt.json`)

### 固体 Ar · 归档采样的 frenkel_ladd 自由能

对固定锚点后保留的正频率，经典 Einstein 参考自由能写成

$$
F_{\mathrm{ref}}=k_BT\sum_\nu\ln\frac{h\nu}{k_BT}
$$ (eq-einstein)

对于固定一个等价锚点的单原子晶体，参考频率数为 $3(N-1)$。恢复锚点自由度时用锚点质量 $m$ 和同一绝对温度计算热波长。

$$
\lambda_{\rm th}=\frac{h}{\sqrt{2\pi m k_BT}}
$$ (eq-fl-wavelength)

把波长和体积换到一致长度单位，再加上锚点释放校正。

$$
\Delta F_{\rm anchor}=-k_BT\ln\frac{V}{N\lambda_{\rm th}^3}
$$ (eq-fl-anchor-release)

绝对自由能等于锚定参考自由能、按给定路径方向的 TI 增量与锚点校正之和。有多个尺寸时，代码对每原子自由能按 $1/N$ 作线性拟合。

$$
F(N)/N\simeq f_\infty+c/N
$$ (eq-fl-size-fit)

$f_\infty$ 为同温、同一绝对自由能归一口径下，每原子能量对不同 $1/N$ 的拟合截距。应输入已释放锚点的值。

普通频率要从 THz 换为 Hz。根据路径方向将式 {eq}`eq-ti` 的积分和锚点修正加到参考自由能上。

**运行与参数**：操作：`free_energy`；输入：[同例输入](../../examples/free_energy/Ar-frenkel_ladd.json)；完整四入口模板：`canvas --template free_energy`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/free_energy
canvas --run Ar-frenkel_ladd.json --result-file receipt.json
```

**结果与判读**：

自由能差为 -0.20 eV；绝对自由能为 -0.19 eV/晶胞。 在相同温度、两端态定义和能量参考下比较估计量，邻近窗口重叠会影响不确定度。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/Ar-frenkel_ladd/receipt.json`)

### Ar · 用归档交叉能量计算 FEP

在状态 A 采样同一构型的能差 $\Delta U=U_B-U_A$，令 $\beta=1/(k_BT)$。

$$
\Delta F=-\beta^{-1}\ln\langle e^{-\beta\Delta U}\rangle_A
$$ (eq-fep)

归一化权重为 $p_i$ 时，有效样本数可写为

$$
N_{\mathrm{eff}}=\frac1{\sum_i p_i^2}
$$ (eq-ess)

少数大权重会支配自由能差，应核对有效样本数。

**运行与参数**：操作：`free_energy`；输入：[同例输入](../../examples/free_energy/Ar-fep.json)；完整四入口模板：`canvas --template free_energy`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/free_energy
canvas --run Ar-fep.json --result-file receipt.json
```

**结果与判读**：

自由能差为 -2.41e-3 eV。 在相同温度、两端态定义和能量参考下比较估计量，邻近窗口重叠会影响不确定度。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/Ar-fep/receipt.json`)

### Ar · 用归档交叉能量计算 BAR

BAR 使用正、反向两组能差，分别为 $a_i$ 和 $b_j$。设 $c=\ln(N_A/N_B)$，求使两侧相等的自由能差。

$$
\sum_{i\in A}\frac1{1+e^{\beta(a_i-\Delta F)+c}}=\sum_{j\in B}\frac1{1+e^{\beta(b_j+\Delta F)-c}}
$$ (eq-bar)

程序把反向差变号后放入两态 MBAR 方程。两组的能差定义必须相反。

**运行与参数**：操作：`free_energy`；输入：[同例输入](../../examples/free_energy/Ar-bar.json)；完整四入口模板：`canvas --template free_energy`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/free_energy
canvas --run Ar-bar.json --result-file receipt.json
```

**结果与判读**：

自由能差为 -2.37e-3 eV。 在相同温度、两端态定义和能量参考下比较估计量，邻近窗口重叠会影响不确定度。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/Ar-bar/receipt.json`)

### Ar · 用归档交叉能量计算 MBAR

令 $u_k(x_n)$ 为构型 $n$ 在状态 $k$ 的约化势能，$N_j$ 为各状态样本数。求解无量纲自由能 $f_k$。

$$
f_k=-\ln\sum_n\frac{\exp[-u_k(x_n)]}{\sum_j N_j\exp[f_j-u_j(x_n)]}
$$ (eq-mbar)

只确定相对值，以首态为零点，乘 $k_BT$ 恢复能量单位。状态之间需要足够重叠。

**运行与参数**：操作：`free_energy`；输入：[同例输入](../../examples/free_energy/Ar-mbar.json)；完整四入口模板：`canvas --template free_energy`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/free_energy
canvas --run Ar-mbar.json --result-file receipt.json
```

**结果与判读**：

自由能差为 -2.39e-3 eV。 在相同温度、两端态定义和能量参考下比较估计量，邻近窗口重叠会影响不确定度。

原始记录 (本地归档 `benchmark/documentation/tutorials/primary-cases/modes/Ar-mbar/receipt.json`)
