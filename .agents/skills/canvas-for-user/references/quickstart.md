# CANVAS 快速入门与命令更新

请以本机安装的 CANVAS 版本和操作注册表为准。附件不含计算程序或训练模型。先按软件发行包的说明安装 CANVAS，再进入已安装环境。只阅读 PDF 或在终端使用程序时无需安装技能。

## 第一次运行 · 两个 Ar 原子的能量

将本技能目录下的 `examples/argon/` 复制到可写的新目录，进入副本。确认其中有 `initial.POSCAR`、`task.in`、`task.json`。示例用内置 Lennard–Jones 势，无需 GPU 或外部模型。

```sh
canvas --version
canvas --help
canvas --run task.in --validate-only
canvas --run task.in --result-data full --result-file result-ini.json
```

检查回执的 status、data 和 artifacts。此例只有一对 Ar 原子，相距 3.75 Å，晶胞边长 15 Å。势参数 ε = 0.01032 eV，σ = 3.405 Å，截断距离 5.5 Å。按截断处平移能量的公式 U(3.75) − U(5.5)，其中 U(r) = 4ε[(σ/r)¹² − (σ/r)⁶]，**预期总能量约为 -0.007975989 eV**。两个原子的力等大反向。这是解析参考值。单点计算不会优化结构，力无需为零。

若提示找不到结构，先检查文件名大小写和配置文件所在目录。若没有 --run 选项，先用 `python -c "import canvas; print(canvas.__file__)"` 确认所用环境及发行版。旧版命令可能不同。

## 按使用习惯选择入口

- **INI** 适合手动编辑。建议显式使用 `canvas --run task.in`。
- **JSON** 在另一份示例副本中运行 `canvas --run task.json --result-data full --result-file result-json.json`。文件内相对路径以配置文件所在目录为准。详见 [JSON 指南](json.md)。
- **CLI 直接参数** 用 `canvas --task single_point --help` 检查本机支持的参数。直传路径以当前目录为准。参见 [CLI 示例](cli.md)。旧版不支持直接传参时请使用输入文件。
- **Python import** 在示例副本中调用公开 API。

```python
from canvas import read_poscar
from canvas.potentials.lennard_jones import LennardJonesPotential

atoms = read_poscar("initial.POSCAR")
model = LennardJonesPotential(epsilon=0.01032, sigma=3.405, cutoff=5.5)
result = atoms.calculate.setup(potential=model).run("single_point")
print(result["energy"], "eV")
```

- **MCP** 将客户端 stdio 服务命令设为 `canvas`，参数为 `--mcp --root /absolute/path/to/argon`，将路径替换为示例副本。先用 list_operations 和 describe_operation 查询 single_point。将 task.json 的对象作为 validate_request 的 request 字段。执行默认关闭，仅在已授权时给服务端追加 `--allow-execute --allow-operation single_point` 并调用 execute_request。macOS 使用 sandbox-exec，Linux 和 WSL2 使用 Bubblewrap。按 [MCP 指南](mcp.md) 核对沙箱和执行权限。

## AKMC

仅有一个局部极小值附近的结构且需要搜索跃迁时，先用
`canvas --describe akmc --json` 确认安装版本提供该任务。
仓库中的 `examples/akmc_Ar/` 含三个原子、两个固定端点和一个可动原子。
请使用该例的全新副本，勿将本技能的双原子单点输入直接用于搜鞍点。
在副本中任选一种入口运行。

- INI 使用 `canvas task.in`，JSON 使用 `canvas --run task.json`，Python 使用
  `python run.py`。直接命令行先查 `canvas --task akmc --help`，逐项传入同一配置。
- MCP 在已授权根目录下用 `validate_request` 校验示例 JSON。
  明确获准执行后才为服务启用 `--allow-execute --allow-operation akmc`，
  通过 `execute_request` 在示例副本中执行。
- 查阅 `results/akmc_report.json`。该例应提交三次跃迁，势垒约为 0.120178 eV。
  `search_incomplete` 和 `no_verified_event` 表示暂停。若只需扩展搜索预算，
  保留 `checkpoint.json` 及同级 `checkpoint.json.akmc/`，提高 `max_searches`
  后执行 `canvas --run task.json --resume`。改变模型或温度须另开目录。
- 重复命中无法证明出口已找全。`insufficient_sampling` 时不报告扩散系数。
  单空位位移仅在单个空位守恒的前提下取原子总位移的负值。

## 从示例切换到实际材料

```sh
canvas --list-tasks
canvas --describe phonon
canvas --template phonon --format ini --output phonon.in
canvas --template phonon --output phonon.json
```

模板是起点。先填入实际结构、适用的势文件和收敛设置，再校验。不要把示例 Ar 参数套用到其他材料。对声子检查超胞和位移，对 MD 检查时间步与采样长度，对二维体系明确周期方向和归一化。

项目中的 CANVAS 手册 用于查阅理论和案例。若看到旧命令 `canvas template -t TASK -o FILE`，请改成上面的 --template 与 --output，生成 INI 时明确加 --format ini。以本机帮助和操作描述为准。
