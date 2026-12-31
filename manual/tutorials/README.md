# CANVAS 逐功能计算教程

返回主使用手册 (外部参考 `manual/USER_MANUAL.md`)

每一份独立教程都围绕仓库中真实存在的材料算例展开：从结构与势函数准备出发，讲清算法直觉、参数取舍、执行与预检、输出核读以及收敛检查。18 项计算设有编号专章（01–18），另有 13 项见[材料性质进阶实算](materials_practice.md)。`dimer` 和 `diffusion` 见[从鞍点到跳跃网络](reaction_paths.md)。仅有初态时，可用 [AKMC](akmc.md) 自动发现通道并模拟等待时间。如果手头已有离子运动轨迹，可直接跳至[扩散张量、电导率与 Haven 比](ionic_transport.md)。

## 1. 学习主线与五条专题路径

第一次使用不必从第 01 章一口气读到第 18 章。按你的研究目标挑一条路径顺着做，更容易建立清晰的物理依赖链：

1. **结构与力学主线**（`17_single_point` → `01_relax` → `02_eos` → `03_soec` → `04_toec` / `05_tensile` / `06_gsfe`）：先确认势能与力调用正常，再获得零应力参考晶格，随后依次求解体模量、二/三阶弹性张量、大应变理想强度与层间滑移能面。
2. **反应路径与离子输运主线**（`01_relax` → `07_neb` → `reaction_paths` / `akmc` / `ionic_transport`）：在优化好的端点间寻找过渡态与能垒，或衔接 `dimer`、`akmc`、`diffusion` 与轨迹输运分析，估算扩散张量、电导率及 Haven 比。
3. **晶格动力学与热力学主线**（`01_relax` → `08_phonon` → `09_anharmonic` / `10_qha` / `11_sscha` / `12_unfolding`）：从严格弛豫的参考胞出发求谐声子与 DOS，再按问题分别拓展到三声子热导率（RTA）、准谐热膨胀（QHA）、有限温重整化（SSCHA）或缺陷超胞反折叠。
4. **统计系综与相变主线**（`13_md` → `14_mc` → `18_coexistence`）：区分物理时间演化（MD）、平衡态构型采样（正则/SGCMC/GCMC/WL/PT）与固液界面熔化区间诊断。
5. **结构搜索、势函数开发与进阶性质主线**（`15_crystor`、`16_train`、`materials_practice`、`workflow_practice`、`active_learning_practice`）：面向晶体预测、从头训练 MACE 势、多分支工作流与主动学习闭环。

## 2. 按科研问题选任务决策表

不确定从哪一章下手时，先看手头有什么输入、想回答什么问题：

```{tabularcolumns} \X{26}{100}\X{24}{100}\X{50}{100}
```

| 手头输入与科研问题 | 推荐任务 / 章节 | 关键输出与第一眼核查 |
| --- | --- | --- |
| 已有结构，想快速核对能量、力和应力 | `single_point`（[17](17_single_point.md)） | 确认单位、应力符号与原子力是否合理，用作后端冒烟测试 |
| 结构带初始应变或残余力，需准备平衡参考态 | `relax`（[01](01_relax.md)） | 报告中 `Fmax` 与 `Stress Residual` 同时达标，并复核对称性 |
| 想绕开应力噪声求平衡体积、体模量与高压响应 | `eos`（[02](02_eos.md)） | 平衡体积落在采样窗口内部，检查不同 EOS 模型与窗口稳定性 |
| 想知道弹性模量、力学稳定性或各向异性刚度 | `soec`（[03](03_soec.md)）、`toec`（[04](04_toec.md)） | 张量对称性、特征值正定性（Born 判据）及应变窗口收敛 |
| 想求大应变拉伸/剪切极限或层错滑移能垒 | `tensile`（[05](05_tensile.md)）、`gsfe`（[06](06_gsfe.md)） | 核对横向应力约束与每步弛豫状态、区分参考能量零点 |
| 已知初/终态构型，想找过渡态与迁移势垒 | `neb`（[07](07_neb.md)）、`dimer`/`diffusion`（[reaction_paths](reaction_paths.md)） | 端点原子顺序一致、最高能像力残差达标、关注像数分辨 |
| 只有初态，想自动找出跃迁及其等待时间 | [自适应动力学蒙特卡洛](akmc.md) | 核对鞍点、正反向连接、总逃逸速率和物理时间 |
| 想判断动力学稳定性、拉曼参考频率或热力学谱 | `phonon`（[08](08_phonon.md)） | 检查 Γ 点声学支、DOS 总积分 `3n` 以及超胞/网格收敛 |
| 想计算晶格热导率或有限温热膨胀、热容 | `anharmonic`（[09](09_anharmonic.md)）、`qha`（[10](10_qha.md)） | 明确 RTA 与准谐近似边界，检查自由能极小值是否越界 |
| 强非谐虚频体系或缺陷超胞声子投影 | `sscha`（[11](11_sscha.md)）、`unfolding`（[12](12_unfolding.md)） | 区分辅助频率与自由能 Hessian；反折叠需镜像分辨 IFC |
| 已有或需生成有限温轨迹，分析结构与输运 | `md`（[13](13_md.md)）、[ionic_transport](ionic_transport.md) | 先平衡再采样，核对半盒长截断、去漂移与线性扩散区 |
| 研究合金有序化、吸附平衡或熔化区间 | `mc`（[14](14_mc.md)）、`coexistence`（[18](18_coexistence.md)） | MC 步数非 MD 时间；固液共存短窗仅能界定探索区间 |
| 从化学式出发搜索候选物相，或训练自有势模型 | `crystor`（[15](15_crystor.md)）、`train`（[16](16_train.md)） | 单候选命中不证明全局最优；避免相邻帧泄漏进验证集 |

## 3. 18 项独立专章目录

```{tabularcolumns} \X{7}{100}\X{37}{100}\X{16}{100}\X{40}{100}
```

| 章 | 计算问题 | 任务 | 使用的算例目录 |
| --- | --- | --- | --- |
| 01 | [β-Ga₂O₃ 原子与晶胞联合优化](01_relax.md) | `relax` | `examples/relax_Ga2O3/manual` |
| 02 | [金刚石状态方程与压力响应](02_eos.md) | `eos` | `examples/eos_diamond/manual` |
| 03 | [金刚石二阶弹性常数及二维扩展](03_soec.md) | `soec` | `examples/soec_diamond/manual` |
| 04 | [金刚石三阶弹性常数](04_toec.md) | `toec` | `examples/toec_diamond/manual` |
| 05 | [Al 沿 z 方向理想拉伸](05_tensile.md) | `tensile` | `examples/tensile_Al/manual` |
| 06 | [双层 BN 滑移能面与剪切响应](06_gsfe.md) | `gsfe` | `examples/gsfe_BN/manual` |
| 07 | [NH₃ 伞形反转的 CI-NEB 路径](07_neb.md) | `neb` | `examples/neb_NH3/manual` |
| 08 | [Si 声子色散、DOS 与 Γ 点拉曼参考](08_phonon.md) | `phonon` | `examples/phonon_Si/manual` |
| 09 | [金刚石 IFC3、三声子散射与 RTA 热导率](09_anharmonic.md) | `anharmonic` | `examples/anharmonic_diamond/manual` |
| 10 | [Al 的热膨胀、热容和温度依赖体模量](10_qha.md) | `qha` | `examples/qha_Al/manual` |
| 11 | [Al 随机自洽谐力常数演示](11_sscha.md) | `sscha` | `examples/sscha_Al/manual` |
| 12 | [完美 graphene 超胞反折叠与 KDOS](12_unfolding.md) | `unfolding` | `examples/unfolding_graphene/manual` |
| 13 | [LJ 固体 Ar 的 NVE、RDF、VDOS 与输运判读](13_md.md) | `md` | `examples/md_Ar/manual` |
| 14 | [CuAu 有序化、空位跳跃与气体吸附](14_mc.md) | `mc` | `examples/mc_CuAu/manual`、`examples/gcmc_Ar`、`examples/gcmc_PdH` |
| 15 | [Si 对称性约束随机结构搜索](15_crystor.md) | `crystor` | `examples/crystor_Si/manual` |
| 16 | [C/H/O 数据集的 MACE 从头训练](16_train.md) | `train` | `examples/train_CHO/manual` |
| 17 | [Ar 对的单点能量、力和应力](17_single_point.md) | `single_point` | `examples/single_point_Ar/manual` |
| 18 | [Ar 固液界面及熔化区间诊断](18_coexistence.md) | `coexistence` | `examples/coexistence_Ar/manual` |

## 4. 材料性质进阶实算（13 项注册任务）

以下进阶算例统一收录在[材料性质进阶实算](materials_practice.md)中；每节均包含输入准备、可执行命令以及与输出或参考数据的核对要点。

```{tabularcolumns} \X{33}{100}\X{67}{100}
```

| 算例 | 输入位置 |
| --- | --- |
| {ref}`atomistic <atomistic-tutorial>` | `examples/atomistic_Ar/task.in` |
| {ref}`free_energy <free_energy-tutorial>` | `examples/free_energy_Ar/task.json` |
| {ref}`phase <phase-tutorial>` | `examples/phase_CuAu/task.json` |
| {ref}`defect <defect-tutorial>` | `examples/defect_Al/task.in` |
| {ref}`local_structure <local_structure-tutorial>` | `examples/local_structure_Cu/task.in` |
| {ref}`surface <surface-tutorial>` | `examples/surface_Al/task.in` |
| {ref}`interface <interface-tutorial>` | `examples/interface_CuNi/task.in` |
| {ref}`fracture <fracture-tutorial>` | `examples/fracture_Cu/task.in` |
| {ref}`segregation <segregation-tutorial>` | `examples/segregation_CuNi/task.in` |
| {ref}`battery <battery-tutorial>` | `examples/battery_FePO4/task.json` |
| {ref}`convergence <convergence-tutorial>` | `examples/convergence_joint_Ar/task.in` |
| {ref}`validation <validation-tutorial>` | `examples/validation_Ar/task.in` |
| {ref}`database <database-tutorial>` | `examples/database_AlCu/task.json` |

## 5. 上手前的统一准备与参数扫描习惯

开跑任何教程前，养成下面四条习惯能省掉绝大多数低级返工：

1. **先确认环境与依赖**：按主手册 (外部参考 `manual/USER_MANUAL.md`)检查 `canvas --version`、`canvas.__file__` 以及本例所需的模型或势参数文件。
2. **从算例目录启动并先预检**：从仓库根目录 `cd` 到章节指定的算例目录，先核对 `task.in` / `task.json` 与 `plot.in`，跑一遍 `--validate-only`，再正式执行 `canvas task.in`。注意 INI 的相对路径按当前工作目录解析。
3. **锁定模型与 head 标识**：复现归档数值前核对对应的模型文件、head 与数值精度（机器学习势建议 `float64`）；当前环境的默认模型可能与归档快照不同。
4. **把“输入合法”“运行结束”“物理收敛”分开记录**：脚本不报错不代表结果就能写进论文，每章末尾都给出了针对该性质的体检项与常见陷阱。

做研究级收敛测试时，**不要直接覆盖基准输入**。建议保留原始 `task.in`，复制一份副本并同时修改控制参数与 `output_prefix`。例如在 `examples/phonon_Si/protocol/` 目录中：

```bash
cp task.in task_sc4.in
```

编辑 `task_sc4.in`，把 `supercell_matrix` 改为 `4, 4, 4`、把 `output_prefix` 改为 `canvas_sc4`，保存后在同一目录运行：

```bash
canvas --run task_sc4.in
```

副本留在同级目录可以继续复用原有的相对结构与势文件路径，同时把两次输出彻底隔开，方便直接叠图比较声子色散和 DOS 的变化。

每次收敛实验建议按下面的最小表头留档，容差应在计算前根据研究目标定死，而不是算完再迁就结果放宽：

```{tabularcolumns} \X{11}{100}\X{15}{100}\X{20}{100}\X{14}{100}\X{20}{100}\X{20}{100}
```

| Run ID | 模型/head | 本次改变的参数 | 收敛状态 | 目标量与单位 | 相对上一档差值 |
| --- | --- | --- | --- | --- | --- |
| run01 | 实际模型 | 基准输入 | 从日志读取 | 从数据读取 | — |
| run02 | 同上 | 仅改一个控制量 | 从日志读取 | 从数据读取 | 实际计算 |

横向对比前务必核齐物理条件：温度、压力、原胞 vs 常规胞、每原子 vs 每胞、clamped-ion vs relaxed-ion、等温 vs 绝热、以及实验频率 vs 辅助谐频率。条件不一致的差异可以客观说明，但不能当作同一物理量的算法误差。

## 6. 教程验证范围与归档状态总览

手册中展示的图件与数值全部源自保留下来的真实计算日志与离线分析记录：
- 原有算例的检查见原生输入历史校验 (本地归档 `benchmark/documentation/tutorials/native_input_verification.json`)与三格式历史校验 (本地归档 `benchmark/documentation/tutorials/input_verification.json`)；
- 进阶实算新执行的计算与离线分析见本次进阶实算记录 (本地归档 `benchmark/documentation/tutorials/extended-real-runs/manifest.json`)；
- 科学回归测试的覆盖边界见benchmark 指南 (本地归档 `benchmark/README.md`)。

阅读外部文献或对照其他软件时，切勿把外部工具的全部功能直接归到 CANVAS 头上——尤其要区分 **SSCHA 辅助谐矩阵 vs 自由能 Hessian**，以及 **RTA 热导率 vs 完整玻尔兹曼输运解**。

下表如实列出 18 项独立专章当前的归档完成度与已知局限，帮助你一眼分清哪些结果只用于演示流程、哪些还需要进一步做收敛研究：

```{tabularcolumns} \X{20}{100}\X{26}{100}\X{54}{100}
```

| 功能 | 归档状态 | 结果解读与当前限制 |
| --- | --- | --- |
| [Ga₂O₃ 结构优化](01_relax.md) | 已计算、已配图 | 力与应力达标；目标物相与动力学稳定性需另行核对 |
| [金刚石 EOS](02_eos.md) | 已计算、已配图 | 平衡体积位于采样窗口内；拟合窗口收敛未完成 |
| [金刚石二阶弹性](03_soec.md) | 已计算、已配图 | 弹性张量特征值为正；应变幅度收敛未完成 |
| [金刚石三阶弹性](04_toec.md) | 中间结果已加入 | 应变点与报告已生成；绘图阶段超时，流程尚未完整收尾 |
| [NH₃ 反转路径](07_neb.md) | 已计算、已配图 | 满足当前力阈值；像数量收敛与鞍点振动分析未完成 |
| [双层 BN 滑移](06_gsfe.md) | 检查点续算完成、已配图 | 能量零点已注明；面内网格与真空层收敛未完成 |
| [Al QHA](10_qha.md) | 已计算、已配图 | 各温平衡体积均在区间内；超胞与网格收敛未完成 |
| [Si 声子](08_phonon.md) | 已计算、已配图 | 内部恒等式满足；超胞与 q 网格收敛未完成 |
| [Al SSCHA](11_sscha.md) | 已运行、未收敛（诊断图） | 达 5 次迭代上限；不可据此给出有限温定量结论 |
| [石墨烯反折叠](12_unfolding.md) | 已运行、已配图 | 投影权重守恒；DOS 积分不足且含虚频 |
| [CuAu 蒙特卡洛](14_mc.md) | 已运行、已配图 | 仅 120 步；累计接受率包含同元素空操作 |
| [Si 结构搜索](15_crystor.md) | 已运行、已配图 | 命中单个候选即停止；不能证明搜索充分或全局最优 |
| [CHO 势训练](16_train.md) | 已运行、已配图 | 验证误差较大；仅用于示范完整训练与导出流程 |
| [金刚石非谐](09_anharmonic.md) | run01 超时、run02 续算完成 | 网格、超胞收敛及独立归一化对照未完成 |
| [Ar 分子动力学](13_md.md) | 已计算、已配图 | 轨迹仅 0.20 ps，不足以可靠拟合扩散系数 |
| [Al 拉伸](05_tensile.md) | 前两次失败，run03 调整后完成 | 保留原容差；应变步长与势函数依赖未完成 |
| [Ar 单点](17_single_point.md) | 已有 CANVAS–ASE 回归归档 | 回归参数与示范输入分别列出 |
| [Ar 固液共存](18_coexistence.md) | 已有 CLI 与独立轨迹对照 | 短窗仅界定探索区间，熔点尚未收敛 |

需要查阅原始输入、数据表、运行日志和原图时，请直接访问教程归档目录 (本地归档 `benchmark/tutorial_runs/README.md`)。
