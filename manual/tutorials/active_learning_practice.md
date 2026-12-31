# 主动学习实操 · Si 选帧、训练与等预算对照

[直接 CLI、JSON 与 Python API](entry_points.md)给出同一算例的三种调用。

一次主动学习迭代从候选结构开始。委员会的力分歧用来选帧，参考标签给出真实的误差对照，验收集决定是否替换现有模型。下面用已归档的 Si 构型和 CPU MACE 势完成这些操作。选帧演练、标签回放和多轮对照使用各自的输入，按下面给出的目录运行。每次复算前保留旧输出并选用干净目录。

[公开子功能](public_subfunctions.md) · 同一算例的运行记录 (本地归档 `benchmark/documentation/tutorials/workflow-active-learning/README.md`)

## 本章物理导读与闭环选型表

训练一个能扛住高温、高压或相变模拟的机器学习势，靠的不是一次性拍脑袋堆几万帧 DFT，而是“**探索 → 筛选 → 标注 → 训练 → 反馈校准 → 验收替换**”的闭环主动学习。本章用归档 Si 构型与双成员 MACE 委员会完整拆解 v2 主动学习协议（`active_learning_version: 2`）：

```{tabularcolumns} \X{26}{100}\X{26}{100}\X{48}{100}
```

| 闭环阶段 | 子操作名 | 核心职责与防错重点 |
| --- | --- | --- |
| 筛选候选 | `select` | 按委员会力分歧 $u_{\rm frame}$ 选帧，并保留低分歧审计份额（`audit_fraction`） |
| 限程探索 | `explore` | 触发 `upper_threshold` 立即中止，防止跑进非物理爆炸区 |
| 标签回放/标注 | `import-labels`、`label-vasp` | 严格统一 DFT 设置与能量参考基准；VASP 须显式授权路径 |
| 反馈与校准 | `measure-feedback`、`refresh-feedback`、`calibrate-disagreement` | 对照真实力误差与分歧，用 Wilson 置信上界控制漏报风险 |
| 训练与闭环调度 | `train`、`campaign` | 同预算公平对照（2 标签入门 vs 4 标签验收）、独立测试集决策 |

**关键提醒**：委员会力分歧**只能**捕捉模型之间的“意见不合”，无法发现所有成员**共同犯的错**（系统性盲区）。这就是为什么本章始终保留低分歧审计帧（`audit_fraction`）并引入 `calibrate-disagreement` 风险校准。

## select · 对 Si 剪切池排序

<!-- tutorial-calls:start 0:examples/active_learning_Si/select.json -->

对同一构型，先取 $M$ 个模型预测力的向量均值，再计算每个原子的总体标准差。

$$
\bar{\mathbf F}_i=M^{-1}\sum_m\mathbf F_{mi}
$$ (eq-committee)

$$
u_i=\sqrt{\frac1M\sum_m\|\mathbf F_{mi}-\bar{\mathbf F}_i\|^2}
$$ (eq-disagreement)

$$
u_{\mathrm{frame}}=\max_i u_i
$$ (eq-frame-score)

得分单位为 eV/Å。最大值使单个异常局域环境也能触发筛选。模型共同偏离参考时，分歧仍可能很小。

**运行与参数**：操作：`active_learning.select`；输入：[select.json](../../examples/active_learning_Si/select.json)；完整四入口模板：`canvas --template active_learning.select`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si
canvas --run select.json --result-file receipt.json
```

**结果与判读**：

导入两个已归档的委员会成员，筛选 `shear_pool.extxyz` 的 10 个两原子 Si 剪切构型。预算 2，低分歧审计占一半，下阈值为 0.06 eV/Å。打开 `selection/selection.json` 的 `selected`，零基索引为 **9、2**，分别对应高分歧候选和低分歧审计帧。两帧分歧约为 0.173881 和 0.035235 eV/Å。对照 `candidates.extxyz` 中的 ID、晶胞和坐标。本次回放选出的结构与归档相同，路径元数据在不同工作目录下会变化。

**补充说明**：复现记录 (本地归档 `benchmark/documentation/tutorials/workflow-active-learning/active-learning-checks.json`)

<!-- tutorial-calls:end -->

## explore · 从 Si 初态做限程探索

<!-- tutorial-calls:start 1:examples/active_learning_Si/explore.json -->

对探索轨迹的检查帧计算式 {eq}`eq-frame-score`。下限以下、候选区间和上限以上对应不同处理。

$$
u_{\mathrm{low}}\le u_{\mathrm{frame}}<u_{\mathrm{high}}
$$ (eq-uncertain)

先检查是否触及安全上限，再解释候选数量。被提前中止的轨迹不能视为完整平衡采样。

**运行与参数**：操作：`active_learning.explore`；输入：[explore.json](../../examples/active_learning_Si/explore.json)；完整四入口模板：`canvas --template active_learning.explore`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si
canvas --run explore.json --result-file receipt.json
```

**结果与判读**：

`initial.extxyz` 是剪切池的首帧。采用 300.00 K Langevin NVT，0.50 fs 步长，最多 20 步。由首个势推进轨迹，委员会按保存频率检查分歧。查看算例输出 `exploration/exploration.json`，`requested_steps=20`、`completed_steps=20`，`termination_reason=steps_completed`。初态和逐步保存的轨迹位于 `exploration.extxyz`，可用 `sampling_interval_steps` 核对帧的间隔。本例是短轨迹演练。

**补充说明**：复现记录 (本地归档 `benchmark/documentation/tutorials/workflow-active-learning/active-learning-checks.json`)

<!-- tutorial-calls:end -->

## import-labels · 还原已做过 DFT 的 Si 标签批次

<!-- tutorial-calls:start 2:examples/active_learning_Si/offline/import-labels.json -->

按候选身份匹配标注，核对元素顺序、晶胞、原子坐标和力数组。能量是整个构型的广延量。

$$
e_s=E_s/N_s
$$ (eq-label-energy)

比较不同原子数样本时才换算每原子量。不能把该换算重复应用到逐原子的力。

**运行与参数**：操作：`active_learning.import-labels`；输入：[import-labels.json](../../examples/active_learning_Si/offline/import-labels.json)；完整四入口模板：`canvas --template active_learning.import-labels`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/offline
canvas --run import-labels.json --result-file receipt.json
```

**结果与判读**：

后面五节使用 `examples/active_learning_Si/offline/`。这里的 `select.json` 从另一组五个已有 DFT 标签的 Si 构型中选两个。下阈值为 0，使用与原始标注相同的委员会和预算。以下两条命令必须用于同一算例目录。

在 `selection/selection.json` 核对零基索引 **0、4**。输入 `vasp/labels.extxyz` 和 `vasp/provenance.json` 含这两帧的参考能量、力和计算收据。导入按候选 ID、几何和标签哈希配对。打开 `results/dataset/dataset.json`，训练集由 6 帧增至 8 帧，验证集和测试集各 3 帧，后两者的 ExtXYZ 与导入前逐字节相同。参考能量单位为 eV，力为 eV/Å；按清单核对拆分后再训练。

<!-- tutorial-calls:end -->

## measure-feedback · 对比分歧与参考力误差

<!-- tutorial-calls:start 3:examples/active_learning_Si/offline/measure-feedback.json -->

用委员会平均力与同帧参考力作差，再对全部笛卡尔分量求均方根。

$$
e_F=\sqrt{\frac{\sum_i\|\bar{\mathbf F}_i-\mathbf F_i^{\mathrm{ref}}\|^2}{3N}}
$$ (eq-feedback)

式 {eq}`eq-frame-score` 取最不一致的原子，这里取全帧分量平均。二者量纲相同，数值没有相等的要求。

**运行与参数**：操作：`active_learning.measure-feedback`；输入：[measure-feedback.json](../../examples/active_learning_Si/offline/measure-feedback.json)；完整四入口模板：`canvas --template active_learning.measure-feedback`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/offline
canvas --run measure-feedback.json --result-file receipt.json
```

**结果与判读**：

继续在 `offline/` 目录执行：

输入为上一节的选帧报告和导入数据集，使用原始委员会。打开 `results/measured.json`，对照被标注候选的最大原子分歧和委员会平均力相对 DFT 的分量 RMSE。

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 零基帧号 | 分歧 (eV/Å) | 力 RMSE (eV/Å) |
| ---: | ---: | ---: |
| 0 | 0.31 | 0.49 |
| 4 | 0.11 | 0.35 |

两项均超过 0.30 eV/Å 的误差阈值。对照 `low_disagreement_high_error` 时还要判断分歧是否低于选帧报告中的下阈值。本例下阈值为 0，两条记录均为 `false`。

<!-- tutorial-calls:end -->

## refresh-feedback · 用指定委员会复核历史误差

<!-- tutorial-calls:start 4:examples/active_learning_Si/offline/refresh-feedback.json -->

固定参考标签与原子顺序，分别用旧、新委员会按式 {eq}`eq-feedback` 计算误差。

$$
\Delta e_F=e_F^{\mathrm{new}}-e_F^{\mathrm{old}}
$$ (eq-feedback-change)

负差值表示该构型的力误差下降。应同时复核分歧随委员会版本的变化。

**运行与参数**：操作：`active_learning.refresh-feedback`；输入：[refresh-feedback.json](../../examples/active_learning_Si/offline/refresh-feedback.json)；完整四入口模板：`canvas --template active_learning.refresh-feedback`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/offline
canvas --run refresh-feedback.json --result-file receipt.json
```

**结果与判读**：

读取同一批的 `results/measured.json`，在 `results/dataset` 的训练结构中重新找到对应构型。本算例刻意指定原始委员会重检，便于逐帧核对数值。分歧与误差阈值分别为 0.05 和 0.30 eV/Å。`results/refreshed/feedback.json` 写出两条记录，分歧与误差和上节一致，复核后低分歧高误差标记为 0 条。其候选键以几何标识记录，按结构匹配同一帧。实际替换委员会后，将配置中的 `committee` 指向新的验收清单再比较标记变化。四标签对照中，种子 43 的反馈组在第一轮接受新委员会后也自动复核。第二轮报告中两条历史记录原先均有标记，复核后保留一条。

<!-- tutorial-calls:end -->

## calibrate-disagreement · 给分歧分箱并估计风险

<!-- tutorial-calls:start 5:examples/active_learning_Si/offline/calibrate-disagreement.json -->

以分歧得分将已标注构型分箱。设误差阈值为 $\epsilon$，箱内超限比例为

$$
\hat p_b=\frac{\#\{s:u_s\in b,\ e_{F,s}\ge\epsilon\}}{\#\{s:u_s\in b\}}
$$ (eq-exceed)

分箱风险和真实的漏判条件使用同一个力误差阈值。对低分歧门槛 $u_{\rm low}$，以 $I$ 标记低分歧却高误差的样本。

$$
I=\mathbf1\{u<u_{\rm low},\ e_F\ge\epsilon\}
$$ (eq-al-missed-error)

对独立验证帧，分箱中有 $n$ 个样本和 $x$ 个超限。设 $\hat p=x/n$、$z$ 为标准正态的 97.50% 分位，Wilson 区间为

$$
\frac{\hat p+z^2/(2n)\ \pm\
z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}.
$$ (eq-al-wilson)

$n=0$ 时无区间。输出把区间裁到 $[0,1]$，并单独记下样本数是否达标。置信度的解释需要独立样本。 自动选门槛时，对 $m$ 个预设边界依次累计边界以下的 $(x,n)$，用 Bonferroni 修正后的单侧二项上界。

$$
p_{\rm up}=\operatorname{Beta}^{-1}
\bigl(1-0.05/m;\ x+1,n-x\bigr),\qquad x<n
$$ (eq-al-risk-upper)

$x=n>0$ 时上界为一，$n=0$ 时没有上界。对同一组预设边界，取样本数达标且上界不超过容许风险的最大边界。相邻轨迹帧可能相关，应先核对独立样本的口径。

空箱没有概率估计。仅含少数样本的箱即使比例达到 100%，也要同时给出样本数。

**运行与参数**：操作：`active_learning.calibrate-disagreement`；输入：[calibrate-disagreement.json](../../examples/active_learning_Si/offline/calibrate-disagreement.json)；完整四入口模板：`canvas --template active_learning.calibrate-disagreement`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/offline
canvas --run calibrate-disagreement.json --result-file receipt.json
```

**结果与判读**：

本节用原始委员会和 `reference/pool.extxyz` 的 5 个已有 DFT 标签。它们独立于该委员会的初始训练、验证和测试拆分。查看 `results/calibration.json`，力误差阈值为 0.30 eV/Å，分箱边界为 0.05、0.25 和 1.00 eV/Å。

```{tabularcolumns} \X{22}{100}\X{22}{100}\X{24}{100}\X{32}{100}
```

| 分歧区间 (eV/Å) | 样本数 | 超限数 | 超限率 |
| --- | ---: | ---: | ---: |
| $[0,0.05)$ | 0 | 0 | — |
| $[0.05,0.25)$ | 4 | 1 | 25.00% |
| $[0.25,1.00)$ | 1 | 1 | 100.00% |
| $[1.00,\infty)$ | 0 | 0 | — |

`wilson_95` 给出二项比例区间。第二箱的区间约为 4.56%–69.94%。第三箱只有一个样本，适合演示分箱和输出，定量校准需要更多独立构型。

<!-- tutorial-calls:end -->

## train · 训练并验收双成员委员会

<!-- tutorial-calls:start 6:examples/active_learning_Si/offline/train.json -->

各成员使用同一数据划分，分别计算验证误差。比较委员会时，成员平均误差与先平均预测再求误差有不同含义。

$$
\bar e=\frac1M\sum_{m=1}^M e_m
$$ (eq-member-mean)

前者衡量典型单模型表现，后者按式 {eq}`eq-feedback` 评价集成预测。验收以配置指定的指标为准。

**运行与参数**：操作：`active_learning.train`；输入：[train.json](../../examples/active_learning_Si/offline/train.json)；完整四入口模板：`canvas --template active_learning.train`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/offline
canvas --run train.json --result-file receipt.json
```

**结果与判读**：

仍使用 `offline/` 的 8、3、3 帧拆分。两个训练种子固定为 301、302，分别跑 2 个 epoch。查看 `results/trained/validation.json`，本次运行的验证力 RMSE 分别约为 0.257577 和 0.092723 eV/Å。重新读取部署模型，在同一批验证构型上独立归并力误差，得到相同结果。两项通过本算例预设的宽松验收线 10.00 eV/Å。`accepted_models.json` 记录两个已部署成员及校验值，可与验证文件和每个成员的目录配对。该阈值用于演示验收路径，生产算例应根据目标性质设置更严格的门槛。

<!-- tutorial-calls:end -->

## campaign · 两标签入门例与四标签独立对照

<!-- tutorial-calls:start 7:examples/active_learning_Si/campaign/task.json -->

每轮只把新接收且有效的标签加入训练池。用集合并集表示去重后的更新。

$$
\mathcal D_{r+1}=\mathcal D_r\cup\mathcal L_r
$$ (eq-campaign)

比较选择策略时，按实际新增标签计预算，保持独立测试集固定。重复导入同一构型不应增加独立样本数。

**运行与参数**：操作：`active_learning.campaign`；输入：[task.json](../../examples/active_learning_Si/campaign/task.json)；完整四入口模板：`canvas --template active_learning.campaign`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/campaign
canvas --run task.json --result-file receipt.json
```

**结果与判读**：

用构型 ID 核对候选、标签和模型登记的对应关系。实际模型误差以归档验证集的能量和力为准。

**补充说明**：复现记录 (本地归档 `benchmark/documentation/tutorials/workflow-active-learning/active-learning-checks.json`)

<!-- tutorial-calls:end -->

**1. 两标签入门。** 从项目根目录运行：

本例用已归档的 DFT 标签，每轮读入 1 帧。打开 `examples/active_learning_Si/campaign/campaign/campaign.json`，核对两轮各使用 1 条标签、两轮提案均接受、`labels_used=2`、`status=budget_exhausted`。每轮的 `feedback.json`、验收报告和实际部署的委员会文件可从主报告定位。

**2. 四标签策略对照。** 从项目根目录运行以下独立入口。需要 MACE 0.3.16，输出目录须为新目录。入口校验现有 Si DFT 原始输出，准备统一的拆分和初始委员会，再生成六份可用 `canvas --run` 单独调用的 JSON 请求。每组用 2 轮、每轮 2 条标签，训练成员种子固定为 301、302。这组数据使用每轮 6 个微调 epoch。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python examples/active_learning_Si/campaign_comparison/run.py \
  --output ./si_campaign_comparison --workers 2
```

打开 `si_campaign_comparison/` 目录下的归档对比 JSON。先核对每组 `labels=4`，然后在同一选择种子下比较 `test_mean.force_rmse`。该量取已部署的两个成员在同一组 3 个独立测试构型上的平均力 RMSE。下表与配图来自上述入口的本次四标签回放。

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 策略 | 种子 42 (eV/Å) | 种子 43 (eV/Å) |
| --- | ---: | ---: |
| 主动选择并刷新反馈 | 0.23 | 0.10 |
| 主动选择，关闭反馈 | 0.13 | 0.10 |
| 随机选择 | 0.13 | 0.15 |

逐组核对 `last_proposal.accepted` 与 `published_committee`。终轮提案被拒绝时继续使用上一组已验收权重，表中采用实际部署委员会的误差。本次与历史对照使用相同的归档标签、种子和测试拆分。种子 43 的随机组入选帧一致，本次终轮提案未通过，部署力 RMSE 为 0.15 eV/Å（历史为 0.07 eV/Å）。历史与本次逐组差值 (本地归档 `benchmark/documentation/tutorials/workflow-active-learning/campaign-four/historical-differences.json`)记录最终误差及选择结果的差异。当前体系和样本量仅支持本次教学比较。

<!-- practice-figure:si_campaign -->

## VASP 标注 · label-vasp

<!-- tutorial-calls:start 8:examples/active_learning_Si/offline/label-vasp.json -->

将候选结构交给 VASP 计算能量和力。参考力应与输入原子顺序逐一对应，力的符号约定见式 {eq}`eq-force`。核对电子收敛、计算设置和结果所属构型后再入库。本节的归档标签只能验证读取与配对，不能证明实时标注已执行。

**运行与参数**：操作：`active_learning.label-vasp`；输入：[label-vasp.json](../../examples/active_learning_Si/offline/label-vasp.json)；完整四入口模板：`canvas --template active_learning.label-vasp`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/offline
canvas --run label-vasp.json --result-file receipt.json
```

**输出**：完成实时运行后，从 `provenance.json` 查候选及执行记录，从 `labels.extxyz` 读标签。

**结果与判读**：

本节为需要本地 VASP 的独立操作。用 `offline/select.json` 生成的 0、4 号候选。`offline/label-vasp.json` 已填写同次归档的 INCAR 与 KPOINTS，`NSW=0`、`IBRION=-1`。将 `parameters.settings.executable` 和 `potcar` 指向有授权的 VASP 可执行文件及匹配的 Si POTCAR，确认可执行权限，再在 `offline/` 目录运行：

打开 `results/vasp_new/provenance.json` 和 `labels.extxyz`，按候选 ID 核对电子收敛、构型、能量和力。两个静态作业的参考电子自由能分别为 −10.46 和 −10.51 eV/晶胞。与归档标签 (本地归档 `benchmark/active_learning/si_live_input/README.md`)逐个比较力分量。本次缺少本地 VASP 可执行文件，使用归档完成回放。

**补充说明**：根据同一次选帧的候选 ID 核对构型和标签。归档标签可用于复核下游流程。
复现记录 (本地归档 `benchmark/documentation/tutorials/workflow-active-learning/active/offline/label-vasp-preflight.json`)

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 9:examples/active_learning_Si/offline/select.json -->

## 归档标签池的选帧入口

先按式 {eq}`eq-disagreement` 与式 {eq}`eq-frame-score` 计算候选得分，再应用式 {eq}`eq-uncertain` 的区间和选帧预算。用同一标签池比较时应保留候选编号，便于回查筛选前后的交集。

**运行与参数**：操作：`active_learning.select`；输入：[select.json](../../examples/active_learning_Si/offline/select.json)；完整四入口模板：`canvas --template active_learning.select`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/offline
canvas --run select.json --result-file receipt.json
```

**结果与判读**：

用构型 ID 核对候选、标签和模型登记的对应关系。实际模型误差以归档验证集的能量和力为准。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 10:examples/active_learning_Si/campaign/pause.json -->

## 等待外部标签的暂停入口

暂停时保存已接收集合、待标注集合和轮次。恢复后按式 {eq}`eq-campaign` 合并新标签，对已完成的构型去重，再决定是否进入下一轮训练。

**运行与参数**：操作：`active_learning.campaign`；输入：[pause.json](../../examples/active_learning_Si/campaign/pause.json)；完整四入口模板：`canvas --template active_learning.campaign`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/active_learning_Si/campaign
canvas --run pause.json --result-file receipt.json
```

**结果与判读**：

用构型 ID 核对候选、标签和模型登记的对应关系。实际模型误差以归档验证集的能量和力为准。

**补充说明**：复现记录 (本地归档 `benchmark/documentation/tutorials/direct-tutorial-calls/campaign-pause.json`)

<!-- tutorial-calls:end -->

## 常见问题排查

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 直接改法 |
| --- | --- | --- |
| 请求被 schema 直接拒绝 | 缺少 `active_learning_version: 2` 或误用了旧版 v1 参数外层包装 | 运行 `canvas --template active_learning.select` 对照 v2 结构并将参数放进 `parameters` |
| 所有选帧得分都很低，但独立测试力误差很大 | 委员会成员在未知相区“一致偏错”（共享盲区） | 提高 `audit_fraction` 强制抽检低分歧帧，并结合 `measure-feedback` 重标定阈值 |
| `explore` 轨迹提前中止未跑满步数 | 某些原子力分歧越过了安全上限 `upper_threshold` | 属预期保护行为；先剔除爆炸/重叠坏帧，再决定是否补标注高分歧帧 |
| `label-vasp` 在 MCP 或 CLI 下无法启动 | 未配置已授权的 `--vasp-executable` 工作区路径 | 按安全规范显式指定 VASP 可执行文件并保留工作区沙箱边界 |

## 模型可靠性评估、物性预检和风险复核

在 `examples/validation/assess/phonon/` 的独立副本中执行
`canvas --run task.json`。本例采用周期性 Ar 原子对，
距离 1.12 Å，截断半径 2.5 Å。检查 `out/validation_report.txt` 首行和
`out/validation_summary.json` 中的 `automation.verdict`。
解析对势给出的单胞能量为 −0.09835072 eV，两个原子的力大小均为
0.014398 eV/Å，方向相反。36 个 Hessian 元素与解析值的最大偏差为
1.74 × 10⁻¹¹ eV/Å²。该例只检查指定构型及数值判据，不能据此判断真实材料声子谱的精度。

用 `canvas --model assess --help` 查看可选的物性预设。若要直接在命令行
复现同一算例，请在新的示例副本中执行以下命令。最后一项从示例读取
参考文件名、位移设置和验收阈值。

```bash
opts=$(python -c 'import json
v = json.load(open("task.json"))["validation"]
print(json.dumps(v["automation"]))')
canvas --model assess --preset phonon \
  --system.input-structure host.extxyz --system.lattice-dim 3D \
  --potential.potential-type lj --potential.lj-epsilon 0.1 \
  --potential.lj-sigma 1.0 --potential.lj-cutoff 2.5 \
  --validation.output-dir out --validation.automation "$opts"
```

也可在同一示例目录中选用 `python run.py` 或 `canvas --run task.in`。
Python、INI、JSON 和 MCP 请求均使用 `validation.automation.action`
的值 `assess`。检查结果时，先读 `verdict`，再核对 `missing` 与
`exceeded`，区分缺少参考数据和超过数值阈值两种情况。

缺少独立参考标签或判据会得到 `INSUFFICIENT_EVIDENCE`。
若采用条件校准，需把同一轨迹的帧放在同一个来源中。没有同条件校准数据时，
`OUT_OF_DOMAIN` 提醒用户需要新的独立证据。

对两原子 Si 的生产弛豫测试只允许增加一条归档标签。
微调后两个模型通过了该训练任务的接收检查，但独立验证的力均方根误差为
0.3217 eV/Å，高于停止判据 0.31 eV/Å。新模型再次触发风险，流程以
`risk_budget_exhausted` 停止。遇到这种情况，应优先检查
`campaign.json` 中的 `rounds[].assessment.failed`、`segments` 和剩余预算，
不能将模型接收解释为主动学习已经收敛。

## 练习题

1. **计算 `audit_fraction` 的作用**\
   在 `select.json`（`budget = 2`、`audit_fraction = 0.5`）中，为什么最终选出的索引 `9` 与 `2` 一个高分歧（`0.17 eV/Å`）、一个低分歧（`0.04 eV/Å`）？

   *验收思路*：`budget × audit_fraction = 1` 帧强制留给低分歧审计区，用以监控委员会是否出现“共同偏错但分歧很低”的漏报盲区。

2. **分辨 `lower_threshold` 与 `upper_threshold`**\
   根据式 {eq}`eq-uncertain`，分别说明 $u_{\rm frame}$ 落在下限以下、上下限之间、上限以上时应采取什么处理动作？

   *验收思路*：下限以下视为模型有把握（仅按审计比例抽检）；区间内视为高价值候选送去 DFT 标注；上限以上往往已崩溃或严重外推，应先中止探索并人工检查构型合理性。

3. **等预算公平对照设计**\
   如果要证明“主动学习选帧比随机抽帧更省 DFT 预算”，对比两组 `campaign` 时必须锁定哪四个条件？

   *验收思路*：必须锁定相同的初始种子模型、相同的标注标签总数（如都是 4 帧）、相同的训练超参数以及完全相同的独立测试集。

4. **解读 Wilson 置信上界风险**\
   为什么在样本只有 10–20 帧的 `calibrate-disagreement` 分箱里，直接用“超阈值比例 = 0 / 10 = 0.00%”就宣称零风险是危险的？

   *验收思路*：小样本下零事件并不代表真实漏报概率为零；Wilson 区间（式 {eq}`eq-al-wilson`）给出保守的非零风险上界，提醒你样本不足以支持过强的安全宣称。

5. **排查共享盲区**\
   若两个委员会成员使用完全相同的初始权重与随机种子训练，会出现什么严重后果？

   *验收思路*：两个成员输出完全一致，力分歧 $u_i$ 恒等于 `0.00`，主动学习彻底失去不确定性感知能力；必须使用不同随机种子或不同数据子集构造多样性委员会。

## 参考文献

1. Y. Zhang, H. Wang, W. Chen, J. Zeng, L. Zhang, H. Wang, and E. Weinan, "DP-GEN: A concurrent learning platform for the generation of reliable deep learning based potential energy models," *Comput. Phys. Commun.* **253**, 107206 (2020).
2. E. B. Wilson, "Probable inference, the law of succession, and statistical inference," *J. Am. Stat. Assoc.* **22**, 209–212 (1927).
3. I. Batatia et al., "MACE: Higher order equivariant message passing neural networks for fast and accurate force fields," *Adv. Neural Inf. Process. Syst.* **35**, 11423–11436 (2022).
