# MD 实操 4 · 轨迹质量与输出

[MD 主教程](13_md.md) · [覆盖与证据](public_subfunctions.md)

热力学日志按时间记录能量和温度，结构轨迹按帧保存原子坐标。前者用于检查漂移和波动，后者用于选取结构及保留帧号。时间轴以保存帧间隔建立，导出的原始帧号可用于对照日志中的时间。

本组 AgI 算例使用同一归档轨迹。每节分别给出该分析所需的完整请求。

## 本章定位与 4 种导出格式选型表

在跑完几百皮秒的模拟后，正式做统计分析之前必须完成两件“卫生检查”：一是用热力学日志排查能量漂移与控温失稳，二是按指定帧号/元素把庞大轨迹抽稀或转成下游可视化/DFT 软件吃得下的格式。

```{tabularcolumns} \X{24}{100}\X{26}{100}\X{50}{100}
```

| 导出/检查目标 | 推荐格式或操作 | 关键特性与注意 |
| --- | --- | --- |
| 热力学漂移与温度趋势体检 | `trajectory_quality` | 直接读取 `OSZICAR` 等日志，无需全量加载坐标 |
| 保留完整晶胞、PBC 与高精度坐标 | `ExtXYZ`（默认推荐） | 最适合后续送回 CANVAS 分析或 ML 势训练 |
| 分子可视化软件快速回放 | `PDB`（多 `MODEL`） | 固定列宽会舍入末位坐标（最大差约 `4.93 × 10^-4 Å`） |
| 单帧/路径查看 | `POSCAR`（聚合或 `FRAMES` 分帧） | 分帧目录为每帧保存独立晶胞，避免丢失变胞信息 |

## `trajectory_quality` · 从已有 VASP 热力学日志检查能量及温度趋势

实算输入　`examples/md_quality_Si/task.json`。输入准备、运行和结果对照见{ref}`完整教程 <trajectory_quality-tutorial>`。

## `trajectory_export` · 提取 1、21、41 帧中的 Ag 原子

<!-- tutorial-calls:start 0:examples/md_analysis/trajectory_export.json -->

先按起止帧和步长选取时间序列，再按相同原子索引提取各帧。等间隔原轨迹每隔 $k$ 帧保留一帧时，输出采样间隔随之增大。

$$
\Delta t_{\rm out}=k\,\Delta t_{\rm in}
$$ (eq-stride)

**运行与参数**：操作：`md.trajectory_export`；输入：[trajectory_export.json](../../examples/md_analysis/trajectory_export.json)；完整四入口模板：`canvas --template md.trajectory_export`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run trajectory_export.json --result-file receipt.json
```

**输出**：先打开 `trajectory_export_result.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

用输出的 frame_ids、atom_ids 检查帧与原子顺序。ExtXYZ 保存晶胞和 PBC，POSCAR 导出适合查看单帧。

归档回放导出了 1、21 和 41 帧。每帧含 8 个 Ag。 归档回放 JSON (本地归档 `manual/_static/results/manual/md_subfunctions/trajectory_export.json`)

<!-- tutorial-calls:end -->

### 同一组快照的 PDB、聚合 POSCAR 与分帧导出

在项目根目录执行：

与 ExtXYZ 一样，三份请求都选 1、21、41 帧中的 8 个 Ag。PDB 写出 3 个 MODEL，坐标相对原轨迹在周期映射后最大差约 4.93e-4 Å。聚合 POSCAR 有 24 行位置，同一原子的三帧坐标相邻；它适合查看走过的路径。分帧目录含三个 VASP 文件，每份有各自帧的晶胞和 8 个 Ag，坐标在周期映射后与原轨迹相符。（归档目录：`benchmark/documentation/tutorials/mode-runs/trajectory-export/`）

<!-- tutorial-calls:start 1:examples/md_analysis/export_pdb.json -->

## PDB 格式导出

将所选帧的笛卡尔坐标以 Å 写入 PDB。固定列宽会舍入坐标，读回比较时要容许末位误差。轨迹采样间隔仍按式 {eq}`eq-stride` 确定。

**运行与参数**：操作：`md.trajectory_export`；输入：[export_pdb.json](../../examples/md_analysis/export_pdb.json)；完整四入口模板：`canvas --template md.trajectory_export`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run export_pdb.json --result-file receipt.json
```

**输出**：先打开 `result_export_pdb.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

对照归档数组的单位、时间窗和原子组。相关函数和扩散量要使用相同帧间隔与选择范围。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 2:examples/md_analysis/export_poscar.json -->

## POSCAR 格式导出

POSCAR 的分数坐标以当前帧晶胞为基准。用行向量表示坐标，晶格矢量依次排成矩阵的行。

$$
\mathbf f_{i,t}=\mathbf r_{i,t}\mathbf H_t^{-1}
$$ (eq-frac-export)

变胞轨迹逐帧更新逆矩阵。若按元素分组输出，还需保留对应的原子次序。

**运行与参数**：操作：`md.trajectory_export`；输入：[export_poscar.json](../../examples/md_analysis/export_poscar.json)；完整四入口模板：`canvas --template md.trajectory_export`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run export_poscar.json --result-file receipt.json
```

**输出**：先打开 `result_export_poscar.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

对照归档数组的单位、时间窗和原子组。相关函数和扩散量要使用相同帧间隔与选择范围。

<!-- tutorial-calls:end -->

<!-- tutorial-calls:start 3:examples/md_analysis/export_frames.json -->

## FRAMES 格式导出

将每个选中帧独立写为结构，帧号对应原轨迹位置。按式 {eq}`eq-stride` 恢复抽帧后的时间间隔，跨帧比较先核对元素和索引。

**运行与参数**：操作：`md.trajectory_export`；输入：[export_frames.json](../../examples/md_analysis/export_frames.json)；完整四入口模板：`canvas --template md.trajectory_export`（见 [entry_points.md](entry_points.md)）。

```bash
cd examples/md_analysis
canvas --run export_frames.json --result-file receipt.json
```

**输出**：先打开 `result_export_frames.json`，按本例的分析类型读取数组、单位和结果字段。

**结果与判读**：

对照归档数组的单位、时间窗和原子组。相关函数和扩散量要使用相同帧间隔与选择范围。

<!-- tutorial-calls:end -->

## 常见问题排查

```{tabularcolumns} \X{26}{100}\X{34}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 直接改法 |
| --- | --- | --- |
| 导出 PDB 读回后坐标与原轨迹差了约 `5e-4 Å` | PDB 固定列宽格式只保留 3 位小数 | 做定量力/导数核对或训练标签时改用 `ExtXYZ` |
| 抽帧后离线分析算出的扩散系数大了好几倍 | 忘记按式 {eq}`eq-stride` 将帧间隔乘以抽稀步长 $k$ | 将新 `frame_spacing` 显式设为 $k \Delta t_{\rm in}$ |
| 聚合 POSCAR 丢失了变胞轨迹的晶胞变化 | 单文件 POSCAR 只有一套晶格矢量头 | 变胞轨迹（NPT/NPH）请改用 `FRAMES` 分帧目录或 `ExtXYZ` |

## 练习题

1. **抽稀步长与时间间隔换算**\
   如果原始轨迹存帧间隔为 `10.00 fs`，导出时取 `1, 21, 41` 帧（即 $k = 20$），按式 {eq}`eq-stride` 计算导出轨迹的新时间间隔。

   *验收思路*：$\Delta t_{\rm out} = 20 \times 10.00 = 200.00$ fs（`0.20 ps`）；切勿把原 `10.00 fs` 误传给下游动力学分析。

2. **为不同下游任务选格式**\
   分别给 (a) 机器学习势训练集整理、(b) VESTA 查看单帧 NPT 末态、(c) PyMOL 浏览 50 帧构型动画，挑选最合适的导出格式并说明理由。

   *验收思路*：(a) `ExtXYZ`（完整精度、晶胞与力/能量属性）；(b) `FRAMES` 单帧 `POSCAR`；(c) `PDB` 多 `MODEL`。

3. **识别 PDB 舍入误差边界**\
   为什么本章说 `4.93 × 10^-4 Å` 的最大偏差是格式固有特性，而不是周期映射代码出错？

   *验收思路*：PDB 坐标字段仅保留小数点后 3 位（`0.001 Å` 分辨率），四舍五入上界就是 `0.0005 Å`（即 `5.00 × 10^-4 Å`）。

4. **检查变胞聚合陷阱**\
   在变胞 NPT 轨迹里，为什么聚合 POSCAR 的 24 行原子坐标不能用来直接反推每一帧的瞬时应力或密度？

   *验收思路*：聚合文件只保留了一套参考晶胞头，丢失了每帧实时缩放的晶格矩阵；须改用 `ExtXYZ` 或分帧 `VASP` 目录。

## 参考文献

1. D. Frenkel and B. Smit, *Understanding Molecular Simulation: From Algorithms to Applications*, 2nd ed. (Academic Press, 2002).
