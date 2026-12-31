# 输入、结果文件和工作流实操

[直接 CLI、JSON 与 Python API](entry_points.md)给出同一算例的三种调用。

[公开子功能](public_subfunctions.md)

## 本章导读与 12 项工作流/节点选型表

真实材料计算很少止步于单个任务：你可能要先弛豫再算声子，或者从同一初始结构并行分叉跑 NVE 与 NVT，再汇总筛选结果、中途断电还要能断点续跑。本章涵盖模板预检、数据包重绘、轨迹拼接、DAG 工作流调度与 9 类常见结构变换节点：

```{tabularcolumns} \X{28}{100}\X{26}{100}\X{46}{100}
```

| 需求 / 节点类型 | 本章对应小节 | 关键机制与核查点 |
| --- | --- | --- |
| 模板生成与预检 | 生成模板并核对有效参数 | `--template` / `--validate-only` |
| 回执、数据包与重绘 | 结果回执、数据包和再绘图 | `replot` / `--plot-only`、`data.plot.json` |
| 断点分段轨迹拼接 | 同一轨迹的重启分段和拼接 | `md.concat` 自动跳过重复边界帧 |
| 串行、并行与状态查询 | 工作流运行、`status` 与 `summary` | 共享母结构节点、DAG 依赖与 JSON 回执 |
| 恢复与失败项重试 | 恢复工作流 | `--resume` 复用已完成节点，仅重跑失败项 |
| 结构变换节点 | 晶胞变换、原子映射、集合、均匀应变 | `make_supercell`、`transform`、`collect`、`select` |

## 生成模板并核对有效参数

算例输入　`examples/phonon_Si/protocol/task.in`。

在新目录生成两个代表输入。INI 适合人工逐段编辑，JSON 便于脚本生成和检查。将 `examples/phonon_Si` 的结构与模型路径按新目录位置填回模板，核对 `input_structure`、`potential_file`、`dataset_type`，再执行预检。

```bash
canvas --template phonon --format ini --output task.in
canvas --template phonon --output task.json
canvas --run task.json --validate-only
```

终端应汇报任务和输入检查状态。模板有默认值，需要以算例实际使用的超胞、位移和 q 网格替换。在新目录中运行时，结构、势文件与输出路径应按输入文件的位置重新核对。

## 结果回执、数据包和再绘图

算例输入　`examples/md_Ar/protocol/task.in`、`examples/md_analysis/msd.json`。

以后执行计算时可加 `--result-format json --result-file result.json`，将数值、输出文件、图以及相应数据包记录到回执。以 Ar 的 MD 主教程作离线演练。下列归档数据包已经写出，保存绘图时只改变预设。先从 `calculation_plots.json` 查找所需记录，对应 PDF 及原始模拟轨迹仍保留在归档目录。

```bash
cd benchmark/tutorial_runs/md_Ar/run01/calculation
python -m canvas.md --traj calculation_trajectory.extxyz \
  --frame-spacing 5 --analysis msd --analysis-params '{"selection":"Ar"}' \
  --analysis-out ar_msd.json
python -m canvas.md --analysis msd --plot-only --plot-data ar_msd.json \
  --plot-output ar_msd_redrawn
```

另一类数据包是任务图的 `*.pdf.plot.json`。例如用 `canvas --plot-only --plot-data saved.pdf.plot.json --output redrawn.pdf`。先读包的 `plot_kind` 或属性记录，设置 `--plot-config-file PLOT.in` 可统一色表、边框、线型及字号。保留输入 JSON，检查重绘前后的轴单位和序列数量。MD 分析图各性质单独保存。

**Si 色散的正式重绘请求。** 在项目根目录执行 `canvas --run examples/replot_Si/task.json`。算例附带原始声子色散的绘图描述、NPZ 数据和绘图预设。读取同目录的 `replay.pdf`，将其与同图包的归档 PDF 按 90 DPI 渲染比较，两张图渲染图像一致。可在另一份配置中修改线型和轴范围来检查预设的作用。 重绘回执 (本地归档 `benchmark/documentation/tutorials/mode-runs/postprocess/replot.json`)

<!-- tutorial-calls:start 0:examples/replot_Si/task.json -->

### Si 色散数据包的重绘

从归档绘图数据读出横纵坐标、单位和序列标签，再套用绘图配置。重绘只改变原数据的显示方式。改变坐标范围可能隐藏峰值，核对时以保存的数组为准。

**运行与参数**：操作：`replot`；输入：[task.json](../../examples/replot_Si/task.json)；完整四入口模板：`canvas --template replot`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/replot_Si
canvas --run task.json --result-file receipt.json
```

**输出**：查看重绘文件 `replay.pdf`，核对曲线是否仍对应归档数据。

**结果与判读**：

对照重绘前后的 Γ 点频率和远端支序，确认波矢路径和峰位保留。更改图的边框、配色或范围可直接使用归档的数据文件。

<!-- tutorial-calls:end -->

## 同一轨迹的重启分段和拼接

算例输入　`examples/md_analysis/concat.json`。

例子从同一条 AgI 归档轨迹截取首段的第 1–4 帧和次段的第 4–7 帧。
在项目根目录运行下列命令，得到 `examples/md_analysis/joined.extxyz`。

```bash
canvas --run examples/md_analysis/concat.json
```

实测输出为 7 帧，时间 500–560.00 fs，间隔 10.00 fs。逐帧核对元素、晶胞和坐标，结果对应原轨迹前 7 帧。两个输入共享第 4 帧，拼接时
跳过次段第一帧。自己的轨迹应先检查两个分段的原子顺序、晶胞、速度列和
重叠帧。独立重复轨迹请使用 [transport_pool](md_practice_3.md) 分别读入。

<!-- tutorial-calls:start 1:examples/md_analysis/concat.json -->

### AgI 两段的拼接

先核对原子顺序、周期边界和采样间隔。对 $J$ 个非空轨迹段，设 $d=1$ 表示开启 `drop_first_frame_on_continuation`，否则 $d=0$。程序按文件顺序拼接，并按此设置处理各续段的首帧。

$$
N=\sum_{j=1}^J N_j-d(J-1)
$$ (eq-frame-count)

开启该选项前应确认每个续段的首帧与上一段末帧相同。重叠内容由用户核对。时间断点两侧的位移不宜直接用于扩散拟合。

**运行与参数**：操作：`md.concat`；输入：[concat.json](../../examples/md_analysis/concat.json)；完整四入口模板：`canvas --template md.concat`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run concat.json --result-file receipt.json
```

**输出**：打开 `joined.extxyz`，核对交界帧、总帧数及时间标签。

**结果与判读**：

对照归档数组的单位、时间窗和原子组。相关函数和扩散量要使用相同帧间隔与选择范围。

<!-- tutorial-calls:end -->

## 工作流运行 · 从同一份结构继承到串行和并行

**准备。** 从项目根目录进入 `examples/workflow_serial_md_Ar/`。输入为略有畸变的 32 原子周期 Ar 晶胞，采用 LJ 势，优化后执行 8 步 NVE。`task.in` 用 `task_type = relax, md` 依次调用两个任务，`workflow.json` 用 `@relax.structure` 指定 MD 的输入。两份输入使用同一结构、力阈值、积分步长和随机种子。

```bash
cd examples/workflow_serial_md_Ar
canvas task.in
canvas --run workflow.json
```

**对照。** 两路输出分别写入 `benchmark/workflow_examples/workflow_serial_md_Ar/task_in/` 和同级的 `json/`。打开 JSON 流程的 `summary.json`，`relax` 与 `dynamics` 均为 `succeeded`。优化末态为 32 原子，能量约 −1.197545 eV，最大力约 $8.13\times10^{-4}$ eV/Å，低于 $10^{-3}$ eV/Å 阈值。对照优化节点的 `outputs.json` 和 MD 节点的 `inputs.json`，晶胞、分数坐标和元素顺序逐项相同。两种入口生成的 9 帧 NVE ExtXYZ 逐字节一致。

### 并行、混合与多级子工作流

从项目根目录分别执行：

```bash
canvas --run examples/workflow_parallel_md_Ar/workflow.json
canvas --run examples/workflow_mixed_md_Ar/workflow.json
canvas --run examples/workflow_map_md_Ar/workflow.json
canvas --run examples/workflow_Ar/nested.json
```

```{tabularcolumns} \X{35}{100}\X{65}{100}
```

| 输入 | 依赖和实测结果 |
| --- | --- |
| `workflow_parallel_md_Ar` | `cold` 和 `hot` 都读取 `relax.structure`，彼此独立。汇总中三个节点均成功。 |
| `workflow_mixed_md_Ar` | 两个 MD 分支各自再弛豫，`collect` 在两路都有结构后汇集。六个节点均成功。 |
| `workflow_map_md_Ar` | `collect` 将原胞和扩大线尺寸 1.00% 的晶胞送给内嵌流程。`evaluate.statistics` 为 2 成功、0 失败。 |
| `workflow_Ar/nested.json` | `workflow_file` 引用 `edit_child.json`。子流程以平移后的结构为输出，父流程才进行扩胞。两个父节点均成功。 |

输入的依赖关系决定启动顺序。`max_workers` 和 `cpu_budget` 给出资源上限。检查每一分支的节点输出及 `map` 的候选记录，可以把末态追溯到原始结构。

<!-- tutorial-calls:start 2:examples/workflow_Ar/workflow.json -->

### 优化、NVE、建超胞与移除原子

按节点依赖传递结构。对整数超胞矩阵 $M$ 和行晶格矩阵 $H$，扩胞后原子数随体积倍数改变。

$$
H'=MH
$$ (eq-workflow-super)

$$
N'=|\det M|N
$$ (eq-super-count)

删除原子后再从扩胞总数扣除所删位点。热运动分支只继承其输入端口指定的结构。

**运行与参数**：操作：`workflow`；输入：[workflow.json](../../examples/workflow_Ar/workflow.json)；完整四入口模板：`canvas --template workflow`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/workflow_Ar
canvas --run workflow.json --result-file receipt.json
```

**输出**：先读运行目录的 `summary.json` 和节点记录，再检查声明输出端口指向的结构或候选集合。

**结果与判读**：

用结构或产物核对下游节点接收的数据。相同物理步骤应在参数一致的条件下比较结构、能量或轨迹。

**补充说明**：查询状态或恢复前，确认运行目录与本请求匹配。切换入口时使用独立的运行目录。

<!-- tutorial-calls:end -->

## workflow.status 与 workflow.summary · 查询同一次运行

留在 `examples/workflow_serial_md_Ar/`，完成 JSON 运行后执行：

```bash
canvas --workflow-status workflow.json --json
canvas --workflow-summary workflow.json --json
```

**状态。** `data.nodes` 两项为 `relax` 和 `dynamics`，均为 `succeeded`，与 `state_file` 指向的 `workflow_state.json` 一致。诊断失败时按节点定位 `jobs/` 下的日志。

**汇总。** 回执的 `data` 与同一运行的 `summary.json` 相同。本例 `success=true`，两个节点成功，候选数为零。CSV 两行与优化、MD 对应，可从 JSON 的节点路径打开产物。

<!-- tutorial-calls:start 3:examples/workflow_Ar/status.json -->

### 读取运行状态

状态查询读取工作流已记录的节点状态和依赖关系，不启动新的积分步。检查未完成节点时，沿输入引用回溯到首个尚未产生输出的上游节点。

**运行与参数**：操作：`workflow.status`；输入：[status.json](../../examples/workflow_Ar/status.json)；完整四入口模板：`canvas --template workflow.status`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/workflow_Ar
canvas --run status.json --result-file receipt.json
```

**输出**：先读运行目录的 `summary.json` 和节点记录，再检查声明输出端口指向的结构或候选集合。

**结果与判读**：

用结构或产物核对下游节点接收的数据。相同物理步骤应在参数一致的条件下比较结构、能量或轨迹。

**补充说明**：查询状态或恢复前，确认运行目录与本请求匹配。切换入口时使用独立的运行目录。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 4:examples/workflow_Ar/summary.json -->

### 读取运行汇总

汇总按节点标识关联已保存的输出与状态。成功、失败和跳过应分开统计。未生成的能量没有数值含义，不能以零填补后参与排序。

**运行与参数**：操作：`workflow.summary`；输入：[summary.json](../../examples/workflow_Ar/summary.json)；完整四入口模板：`canvas --template workflow.summary`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/workflow_Ar
canvas --run summary.json --result-file receipt.json
```

**输出**：先读运行目录的 `summary.json` 和节点记录，再检查声明输出端口指向的结构或候选集合。

**结果与判读**：

用结构或产物核对下游节点接收的数据。相同物理步骤应在参数一致的条件下比较结构、能量或轨迹。

**补充说明**：查询状态或恢复前，确认运行目录与本请求匹配。切换入口时使用独立的运行目录。

<!-- tutorial-calls:end -->

## 晶胞变换和原子映射

**准备。** 在项目根目录调用以下算例。它们使用已有周期 Ar 结构，示范扩胞、删除、替换、约束、应变和平移。替换节点只编辑结构，若继续计算，应使用覆盖 Ar 与 Ne 的势。

```bash
canvas --run examples/workflow_Ar/workflow.json
canvas --run examples/workflow_Ar/edits.json
```

```{tabularcolumns} \X{24}{100}\X{76}{100}
```

| 公开节点 | 从运行中读什么 |
| --- | --- |
| `make_supercell` | `workflow.json` 的 `supercell` 使用 $2\times2\times2$。输出为 256 原子，体积为输入的 8 倍。`atom_mapping.parent_indices` 中每个父原子对应 8 个周期像。 |
| `remove_atoms` | 同一流程的 `vacancy` 在扩胞后执行。输出 255 原子，晶胞与扩胞结果一致。`selected_atom_ids` 只有一项。 |
| `replace_species` | `edits.json` 的 `substitute` 只把第一个 Ar 改为 Ne。几何保持相同，输出为 31 Ar 和 1 Ne。 |
| `set_constraints` | `edits.json` 的 `constrain` 在母结构上令第一个原子仅沿 xy 自由。该原子的掩码为 `[true, true, false]`，其余原子三个方向均自由。 |
| `apply_strain` | `workflow_map_md_Ar` 的 `expand` 使用对角应变 $(0.01,0.01,0.01)$。输出分数坐标与原结构相同，体积比实测为 1.03。 |
| `translate` | `nested.json` 的子流程将所有原子沿笛卡尔 x 平移 0.10 Å。逐原子的位移向量为 $(0.10,0,0)$ Å，原子间距保持相同。核对父流程 `edit` 的输出再进入扩胞节点。 |

三个方向的长度各增加 1.00%，体积比为

$$
\frac{V_{\mathrm{new}}}{V_{\mathrm{old}}}=(1.01)^3\approx1.03
$$ (eq-scale-volume)

从 `summary.json` 定位节点的 `outputs.json`。检查 `structure`、`atom_mapping` 以及下游 `inputs.json` 的对应结构。

<!-- tutorial-calls:start 5:examples/workflow_Ar/nested.json -->

### 子工作流平移与建超胞

子工作流先把父级输入映射到内部命名端口，再把选定结果返回父级。扩胞时将式 {eq}`eq-workflow-super` 作用于子流程返回的结构，原子数以编辑后的结果为准。

**运行与参数**：操作：`workflow`；输入：[nested.json](../../examples/workflow_Ar/nested.json)；完整四入口模板：`canvas --template workflow`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/workflow_Ar
canvas --run nested.json --result-file receipt.json
```

**输出**：先读运行目录的 `summary.json` 和节点记录，再检查声明输出端口指向的结构或候选集合。

**结果与判读**：

用结构或产物核对下游节点接收的数据。相同物理步骤应在参数一致的条件下比较结构、能量或轨迹。

**补充说明**：查询状态或恢复前，确认运行目录与本请求匹配。切换入口时使用独立的运行目录。

<!-- tutorial-calls:end -->

## 结构集合 · 汇集、按顺序截取和筛选

上节的 `edits.json` 同时执行 `collect_structures` 与 `select_candidates`。在 `collect` 的 `structures` 中记录候选 ID，依次为 `reference`、`substituted`、`constrained`。`take` 使用 `count=2`，实测返回前两项，顺序、元素和几何与上游对应。截取沿用输入顺序，比较能量时先交给上游排序。

`filter_candidates` 使用含实际弛豫的 Ar 算例。从项目根目录运行：

```bash
canvas --run examples/workflow_candidates_Ar/workflow.json
```

流程将 `fcc`、`expanded`、`distorted` 分别提交至 `relax_candidates`。打开 `benchmark/workflow_examples/workflow_candidates_Ar/json/summary.json` 和 `select` 的 `candidate_report.csv`。三项中两项弛豫成功，`distorted` 因力未收敛失败。两个成功候选经去重只保留 `fcc`，`selected_count=1`，后续 MD 仅处理这一项。要定位剔除原因，请对照该候选的 ID、收敛状态和筛选记录。

<!-- tutorial-calls:start 6:examples/workflow_Ar/edits.json -->

### 元素替换、约束、集合与按序选取

替换元素只改变指定位置的种类，约束操作为后续优化指定可动分量。汇集原始、替换和受约束结构时，按各自来源核对元素计数与约束掩码。

**运行与参数**：操作：`workflow`；输入：[edits.json](../../examples/workflow_Ar/edits.json)；完整四入口模板：`canvas --template workflow`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/workflow_Ar
canvas --run edits.json --result-file receipt.json
```

**输出**：先读运行目录的 `summary.json` 和节点记录，再检查声明输出端口指向的结构或候选集合。

**结果与判读**：

用结构或产物核对下游节点接收的数据。相同物理步骤应在参数一致的条件下比较结构、能量或轨迹。

**补充说明**：查询状态或恢复前，确认运行目录与本请求匹配。切换入口时使用独立的运行目录。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 7:examples/workflow_candidates_Ar/workflow.json -->

### 筛选候选结构

对每个种子独立运行弛豫，保留候选标识和状态。过滤可用候选并按指定指标排序后，只有入选结构进入性质计算。失败记录保留用于重试。

**运行与参数**：操作：`workflow`；输入：[workflow.json](../../examples/workflow_candidates_Ar/workflow.json)；完整四入口模板：`canvas --template workflow`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/workflow_candidates_Ar
canvas --run workflow.json --result-file receipt.json
```

**输出**：先读运行目录的 `summary.json` 和节点记录，再检查声明输出端口指向的结构或候选集合。

**结果与判读**：

用结构或产物核对下游节点接收的数据。相同物理步骤应在参数一致的条件下比较结构、能量或轨迹。

**补充说明**：查询状态或恢复前，确认运行目录与本请求匹配。切换入口时使用独立的运行目录。

<!-- tutorial-calls:end -->

## 恢复工作流 · 检查成功项复用和失败项重试

在上一节的运行目录已存在时，从项目根目录执行：

```bash
canvas --run examples/workflow_candidates_Ar/workflow.json --resume
canvas --workflow-summary examples/workflow_candidates_Ar/workflow.json --json
```

比较 `relax_candidates` 的候选记录。`fcc` 与 `expanded` 复用原结果，`distorted` 重试后仍未收敛。筛选仍保留 `fcc`。检查失败实例的弛豫报告可定位力残差。

同一算例的结果和运行证据 (本地归档 `benchmark/documentation/tutorials/workflow-active-learning/README.md`)

<!-- tutorial-calls:start 8:examples/workflow_map_md_Ar/workflow.json -->

## 均匀应变与映射节点

把原始结构与施加应变后的结构汇成候选集，每项依次执行弛豫和动力学。按候选标识追踪初始应变与最终体积，避免将并行完成顺序误作输入顺序。

**运行与参数**：操作：`workflow`；输入：[workflow.json](../../examples/workflow_map_md_Ar/workflow.json)；完整四入口模板：`canvas --template workflow`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/workflow_map_md_Ar
canvas --run workflow.json --result-file receipt.json
```

**输出**：先读运行目录的 `summary.json` 和节点记录，再检查声明输出端口指向的结构或候选集合。

**结果与判读**：

归档读数为`collect` 将原胞和扩大线尺寸 1.00% 的晶胞送给内嵌流程。`evaluate.statistics` 为 2 成功、0 失败。

用结构或产物核对下游节点接收的数据。相同物理步骤应在参数一致的条件下比较结构、能量或轨迹。

**补充说明**：查询状态或恢复前，确认运行目录与本请求匹配。切换入口时使用独立的运行目录。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 9:examples/workflow_serial_md_Ar/workflow.json -->

## 优化与 NVE 串行

串行流程将弛豫末态作为动力学的起始结构。接入式 {eq}`eq-verlet-x` 前还需要初速度。检查衔接时对比末态与初态的原子排列、晶胞和坐标。

**运行与参数**：操作：`workflow`；输入：[workflow.json](../../examples/workflow_serial_md_Ar/workflow.json)；完整四入口模板：`canvas --template workflow`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/workflow_serial_md_Ar
canvas --run workflow.json --result-file receipt.json
```

**输出**：先读运行目录的 `summary.json` 和节点记录，再检查声明输出端口指向的结构或候选集合。

**结果与判读**：

用结构或产物核对下游节点接收的数据。相同物理步骤应在参数一致的条件下比较结构、能量或轨迹。

**补充说明**：查询状态或恢复前，确认运行目录与本请求匹配。切换入口时使用独立的运行目录。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 10:examples/workflow_parallel_md_Ar/workflow.json -->

## 从同一结构并行启动 NVE 与 Bussi NVT

冷热两条轨迹共享同一弛豫构型，分别初始化速度并演化。按式 {eq}`eq-kinetic-temp` 比较动能温度，同一初始坐标并不要求两支具有相同总能量。

**运行与参数**：操作：`workflow`；输入：[workflow.json](../../examples/workflow_parallel_md_Ar/workflow.json)；完整四入口模板：`canvas --template workflow`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/workflow_parallel_md_Ar
canvas --run workflow.json --result-file receipt.json
```

**输出**：先读运行目录的 `summary.json` 和节点记录，再检查声明输出端口指向的结构或候选集合。

**结果与判读**：

归档读数为`cold` 和 `hot` 都读取 `relax.structure`，彼此独立。汇总中三个节点均成功。

用结构或产物核对下游节点接收的数据。相同物理步骤应在参数一致的条件下比较结构、能量或轨迹。

**补充说明**：查询状态或恢复前，确认运行目录与本请求匹配。切换入口时使用独立的运行目录。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 11:examples/workflow_mixed_md_Ar/workflow.json -->

## NVE 与 Bussi NVT 分支的独立淬火与汇集

先完成公共弛豫，再分别演化冷热轨迹。每个末态独立淬火后汇集，比较时使用相同的力阈值和能量基准。淬火能量差反映两个局部极小值之差，不能直接解释为热容。

**运行与参数**：操作：`workflow`；输入：[workflow.json](../../examples/workflow_mixed_md_Ar/workflow.json)；完整四入口模板：`canvas --template workflow`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/workflow_mixed_md_Ar
canvas --run workflow.json --result-file receipt.json
```

**输出**：先读运行目录的 `summary.json` 和节点记录，再检查声明输出端口指向的结构或候选集合。

**结果与判读**：

归档读数为两个 MD 分支各自再弛豫，`collect` 在两路都有结构后汇集。六个节点均成功。

用结构或产物核对下游节点接收的数据。相同物理步骤应在参数一致的条件下比较结构、能量或轨迹。

**补充说明**：查询状态或恢复前，确认运行目录与本请求匹配。切换入口时使用独立的运行目录。

<!-- tutorial-calls:end -->

## 常见问题排查

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 直接改法 |
| --- | --- | --- |
| `--resume` 没有复用已完成的节点而是全部重算 | 修改了上游参数、输入结构或输出目录路径导致签名变化 | 核对工作流目录及上游节点配置保持原样，仅修改需要重试的失败节点 |
| `md.concat` 拼接后总帧数比预期多 1 帧或出现重复时间点 | 两个分段边界帧未能严格对齐或误关去重 | 检查两段首尾帧号、原子顺序与时间戳间隔 |
| 并行分支同时写同一个输出文件名导致覆盖 | 多个子分支共用了相同 `output_dir` / `output_prefix` | 为每个分支指定独立子目录或唯一节点名 |

## 练习题

1. **体验 `--validate-only` 预检速度**\
   按本章第 1 节生成 `phonon` JSON 模板后，故意写错一个结构文件路径并运行 `canvas --run task.json --validate-only`，观察它如何在不加载模型的前提下快速报错。

   *验收思路*：预检在秒级拦截缺失文件或非法字段，避免排队等待 GPU 或大内存后才失败。

2. **用 `replot` 实现零重算改图**\
   在 `examples/replot_Si` 副本中修改 `plot.json` 的配色或纵轴范围并重跑 `canvas --run task.json`，核对曲线峰位是否未发生变化。

   *验收思路*：`replot` 只读取既有 `data.plot.json` 数组，不触碰声子计算内核，因此数值峰位严格不变。

3. **计算 `md.concat` 去重后的帧数**\
   若第 1 段包含帧 `1–4`（4 帧），第 2 段包含帧 `4–7`（4 帧），按共享边界去重后应输出多少帧？若三段依次为 `1–10`、`10–20`、`20–30` 呢？

   *验收思路*：分别为 `4 + 4 - 1 = 7` 帧与 `10 + 11 + 11 - 2 = 30` 帧。

4. **识别并行分支与独立目录设计**\
   从同一初始结构并行分叉运行 NVE 与 Bussi NVT 时，为什么要为两个下游节点隔离工作目录？

   *验收思路*：隔离目录可防止日志、轨迹和检查点互相覆盖，也确保 `--resume` 能精确追踪每个分支的独立状态。

5. **区分 `workflow.status` 与 `workflow.summary`**\
   在实际监控一个多节点工作流时，两个查询命令各自回答什么问题？

   *验收思路*：`status` 聚焦执行进度（哪些节点已完成/运行中/失败）；`summary` 聚合已完成节点的科学输出路径与关键指标。

## 参考文献

1. CANVAS CLI/JSON/MCP 接口设计规范（cli-json-mcp-design.md (外部参考 `docs/development/cli-json-mcp-design.md`)）。
