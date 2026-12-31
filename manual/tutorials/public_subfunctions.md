# 公开子功能实操索引

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`) · [直接 CLI、JSON 与 Python API](entry_points.md)

主教程 01–18 章聚焦核心任务主干；从本章起，手册进入按“手头数据类型与分析需求”拆分的子功能实操与归档复现区。无需按顺序通读——直接按你当前的文件类型跳到对应章节即可。

## 1. 按手头数据快速导航

```{tabularcolumns} \X{30}{100}\X{28}{100}\X{42}{100}
```

| 实操章节 | 你手头的输入 | 涵盖的分析 / 操作范围 |
| --- | --- | --- |
| [结构、近邻与局域有序](md_practice_1.md) | MD 轨迹（ExtXYZ / NPZ） | RDF、配位、键角、取向序参量、层剖面、三维体素与原子对距离 |
| [原子位移、驻留和散射](md_practice_2.md) | MD 轨迹 | MSD、位移相关、散射函数、自/互异 van Hove、驻留时间与位点分析 |
| [速度相关、扩散和离子输运](md_practice_3.md) | MD 轨迹 | VACF、VDOS、扩散张量、Einstein 与 Green–Kubo、温度 Arrhenius 拟合 |
| [轨迹质量与输出](md_practice_4.md) | MD 轨迹 / 热力学日志 | 热力学列与结构帧的筛选、质量体检与导出 |
| [归档日志、相关函数与输运](md_archive_practice.md) | PCDAT / OSZICAR / 多条轨迹 | PCDAT、氢键、OSZICAR、独立轨迹池化与 Arrhenius 拟合 |
| [输入、结果文件和工作流实操](workflow_practice.md) | 多任务输入 / 检查点 | Ar 串并行、同次运行状态与汇总、九种结构节点与恢复对照 |
| [声子与材料计算进阶实操](calculation_practice.md) | 力常数 / 结构文件 | NAC、IFC 文件移交、TDEP、压力、系综、MC 与低维结构 |
| [已归档的计算模式实操](mode_replays.md) | 归档算例配置 | MD、MC、晶体搜索、力学与声子分支归档对照 |
| [材料专题](mode_materials.md) | 增强采样 / 表面缺陷配置 | 增强采样、材料表面和缺陷、模型训练与响应谱 |
| [Si 主动学习实操](active_learning_practice.md) | Si 主动学习配置 | 八项 Si 实算、两种标签预算与单列 VASP 标注 |

## 2. 一分钟上手离线分析

先用随仓库附带的轻量化 AgI 径向分布函数算例验证离线分析入口。在项目根目录运行：

```bash
canvas --run examples/md_analysis/rdf.json
```

运行完成后打开 `examples/md_analysis/rdf_result.json`，重点查看 `result` 字段：
- 第一个数组是距离网格 $r$（Å）；
- 第二个数组是对应的 $g(r)$ 取值。

把第二个数组中最大峰值所在的下标代回第一个数组，即可读出第一近邻 Ag–I 键长峰位。其余离线轨迹分析均遵循相同的 JSON 请求/响应模式，可直接对照 `md_practice_1`–`4` 中的配置路径运行。

## 3. 归档覆盖范围与两档重绘命令

AgI 回放记录 (本地归档 `manual/_static/results/manual/md_subfunctions/verification.json`)完整记录了输入哈希、42 项轨迹分析结果和 59 张矢量/位图索引（并包含同一条轨迹与理想 $\alpha$-AgI 位点上的跳跃、占据及迁移网络实算）。其余五项离线扩展功能见[归档日志实操](md_archive_practice.md)，完整输入与输出清单见 manifest.json (本地归档 `benchmark/documentation/tutorials/extended-real-runs/manifest.json`)。

重绘或复现手册子功能图件时，按需选择以下两档命令（均在仓库根目录执行，依赖 **NumPy**、**Matplotlib** 与 Poppler 的 **`pdftoppm`**）：

```{tabularcolumns} \X{22}{100}\X{42}{100}\X{36}{100}
```

| 档位 | 命令 | 适用场景与行为 |
| --- | --- | --- |
| **仅快速重绘**（推荐） | `MPLBACKEND=Agg python manual/tools/publish_md_subfunctions.py --figures-only` | 只读取 42 项已归档结果 JSON，核对 MSD 分解与 VACF 归一化后刷新 59 张图与预览；不改动原始轨迹与数值 JSON |
| **完整重算 + 重绘** | `MPLBACKEND=Agg python manual/tools/publish_md_subfunctions.py` 及 `MPLBACKEND=Agg python manual/tools/publish_subfunction_figures.py` | 重新读取 AgI ExtXYZ 轨迹、重算全部统计量并导出 JSON、PDF、PNG 与四章引用 |
| **扩展材料图件重绘** | `python manual/tools/publish_extended_tutorials.py` | 读取已保存结果，刷新补齐的材料专题与离线 MD 图件 |

## 4. 常见问题排查

```{tabularcolumns} \X{28}{100}\X{32}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 直接改法 |
| --- | --- | --- |
| 找不到 `examples/md_analysis/rdf.json` | 未从 CANVAS 仓库根目录执行命令 | 先 `cd` 回仓库根目录，或改传绝对路径 |
| 无图形界面服务器上 Matplotlib 报错 | 未指定非交互后端 | 命令前加 `MPLBACKEND=Agg` |
| 生成 PNG 预览失败或提示缺少 `pdftoppm` | 未安装 Poppler 工具链 | macOS 安装 `poppler`，Linux 安装 `poppler-utils` 后重试 |

## 5. 练习题

1. **定位 Ag–I 第一近邻壳层**\
   运行 `canvas --run examples/md_analysis/rdf.json` 后，用几行 Python 从 `rdf_result.json` 读取 `result` 两个数组，打印最大峰值位置 $r_{\max}$ 与第一谷底截断半径。

   *验收思路*：用 `np.argmax` 取峰值下标对应距离 $r_{\max}$，再用峰后局域极小值确定供配位数与键角分析使用的截断半径（参见 [md_practice_1.md](md_practice_1.md)）。

2. **为新数据挑选正确的下游章**\
   如果你手头只有 VASP 的 `OSZICAR` 和 `PCDAT` 文件，以及三条独立温度点的已保存轨迹，应该先翻开哪两章？

   *验收思路*：先读 [md_archive_practice.md](md_archive_practice.md)（覆盖 PCDAT、OSZICAR、多轨迹池化与 Arrhenius 拟合），如需扩展输运诊断再结合 [ionic_transport.md](ionic_transport.md)。

3. **安全验证只重绘模式**\
   在仓库根目录执行 `--figures-only` 之前和之后检查 `verification.json` 记录的原始结果哈希，说明为什么改配色或字号时应优先使用 `--figures-only`。

   *验收思路*：`--figures-only` 直接读取既有结果 JSON，不重算轨迹统计量、也不会覆写原始数据，既快又杜绝意外引入数值变动。

4. **定位图件渲染依赖**\
   若要在无桌面的 CI 或计算节点上复现 `publish_md_subfunctions.py`，至少需要确认哪三项软件依赖和哪个环境变量？

   *验收思路*：需要 `NumPy`、`Matplotlib`、Poppler 的 `pdftoppm`，以及环境变量 `MPLBACKEND=Agg`。
