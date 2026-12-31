# 16 · C/H/O 数据集的 MACE 从头训练

[教程目录](README.md) · 主使用手册 (外部参考 `manual/USER_MANUAL.md`)

**任务：`train` · 等级：Tier 1 核心主干 · 算例：`examples/train_CHO`**

## 1. 功能用途与路线选型

机器学习势（MLP）把局域原子环境映射为势能面，再通过自动微分求得原子力与应力。当现成基础模型覆盖不到你的化学体系、官能团或极端温压构型时，就需要用带第一性原理标签的 ExtXYZ 数据集做训练。

`train` 任务同时支持**从头训练**（`potential_path = null`）与**基础模型微调**（指定已有 `.model` 或 NEP 检查点），并覆盖 MACE 与 NEP 两条后端路线。启动前先对照下表确定你的训练起点：

```{tabularcolumns} \X{24}{100}\X{22}{100}\X{24}{100}\X{30}{100}
```

| 你的数据现状与目标 | 推荐模式 | 关键开关 | 核心注意事项 |
| --- | --- | --- | --- |
| 已有全套 DFT 标签、希望定制轻量网络 | **MACE 从头训练**（本主例） | `potential_type = "mace"`、`potential_path = null` | 必须显式给出相容的 `reference_energies`（E0s） |
| 样本较少（数十至数百帧），已有基础模型 | **MACE 微调**（见章末附例） | `potential_path` 指向 `.model`、`foundation_head` | 默认能量/力权重自动切换，建议小学习率防止遗忘 |
| 关注超大体系 MD 速度或原生 CPU/CUDA 进化训练 | **NEP 从头/微调** | `potential_type = "nep"`、`optimizer_type = "snes"` / `"adamw"` | 配合 `cutoff`、`n_max`、`basis_size`、`l_max` 与 `loss_type` |
| 需要严格无泄漏的泛化评估 | 独立测试集分离 | `test_file` 或 `test_fraction` + `split_method = "trajectory"` | **切忌**随机切分相邻 MD 帧后把验证误差当泛化误差 |

## 2. 算法原理与损失函数

### 2.1 多任务加权损失（MACE 与 NEP）

训练的概念目标是把能量、力与可选应力误差按权重线性组合：

$$
L=w_E L_E+w_F L_F+w_\sigma L_\sigma
$$ (eq-loss)

在 CANVAS 原生 **MACE** 训练路径中，设第 $s$ 帧含 $N_s$ 个原子，该帧的损失由每原子能量残差平方、力分量均方和可选的应力分量均方构成（上划线表示该帧对应分量的平均值）：

$$
L_s=w_E(\Delta E_s/N_s)^2+
w_F\,\overline{(\Delta F_s)^2}+w_\sigma\,\overline{(\Delta\sigma_s)^2}
$$ (eq-mace-frame-loss)

单位约定：能量用 eV/原子，力用 eV/Å，应力用 eV/Å³；当 `compute_stress = false` 时应力项为零。需要注意，验证集 parity 报告按自身统计口径聚合，因此配置权重 `energy_weight` / `forces_weight` 不能直接等同于所有样本贡献的固定百分比。

在 **NEP** 分支中，若设 $M_{F,s}$ 为第 $s$ 帧力的分量均方、$w_s$ 为可选构型权重，RMSE 模式的力损失为：

$$
L_{F,\mathrm{RMSE}}=
\sqrt{\frac{\sum_s N_s w_s M_{F,s}}{\sum_s N_s}}
$$ (eq-nep-rmse-force)

NEP 的应力损失随 `loss_type` 切换。记总帧数为 $S$、第 $s$ 帧体积与原子数为 $V_s, N_s$。`rmse` 分支对 $xx,yy,zz,xy,yz,zx$ 六个 Voigt 分量换算成每原子位力残差（eV/atom）：

$$
L_{\sigma,\mathrm{RMSE}}=
\left[\frac{1}{6S}\sum_s w_s\sum_{I=1}^6
\left(\frac{V_s}{N_s}\Delta\sigma_{s,I}\right)^2\right]^{1/2}.
$$ (eq-nep-virial-rmse)

这里 Cauchy 应力仍以 eV/Å³ 计。`mse` 分支则直接对完整 $3\times3$ Cauchy 应力张量残差取平方均值：

$$
L_{\sigma,\mathrm{MSE}}=\frac{1}{9S}
\sum_s w_s\sum_{\alpha,\beta}(\Delta\sigma_{s,\alpha\beta})^2 .
$$ (eq-nep-stress-mse)

关闭应力训练时两项均不进入目标函数；而最终验证报表中的应力 RMSE 统一换算为 **GPa** 输出。此外，NEP 还支持按参数总数 $n_\theta$ 归一化的 $L_1$ 与 $L_2$ 正则惩罚：

$$
L_{\rm reg}=\lambda_1\frac{\|\theta\|_1}{n_\theta}
+\lambda_2\frac{\|\theta\|_2}{\sqrt{n_\theta}}
$$ (eq-nep-regularization)

### 2.2 验证集力 RMSE 与参考能 E0s

若验证集含原子力标签，按全部原子笛卡尔分量等权统计的力均方根误差为：

$$
\mathrm{RMSE}_F=\sqrt{\frac{\sum_{s,i,\alpha}(F_{si\alpha}^{\mathrm{pred}}-F_{si\alpha}^{\mathrm{ref}})^2}{3\sum_s N_s}}
$$ (eq-force-rmse)

这里大构型贡献的力分量数远多于小构型，因此“逐分量等权”和“逐构型等权平均”在尺寸跨度大的数据集上会给出不同数值。

**关于孤立原子参考能（`reference_energies` / `E0s`）与数据泄漏**：
- 从头训练 MACE 时，schema 强制要求给出 `reference_energies`。它决定了模型要拟合的能量基线，必须与产生标签的电子结构代码、泛函、赝势完全相容，**绝不能**从别的数据集直接照搬。
- 默认 `split_method = "legacy"` 配合 `shuffle = true` 会随机打乱构型帧。如果输入来自同一条 MD 轨迹的密集采样，相邻两帧高度相关，随机分割会把“近乎复制品”分进验证集，制造虚假低误差。做正式评估时请改用 `split_method = "trajectory"` 或指定独立的 `test_file`。
- 执行链为：读取标签与元素 → 划分训练/验证集 → 构造后端模型并迭代 → 导出部署模型 → 按统一标签口径统计误差。更多参考能与标签排查技巧见 [MACE 数据与 E0 排查说明](https://mace-docs.readthedocs.io/en/latest/guide/troubleshooting.html)。

## 3. 操作步骤

### 3.1 输入文件与参数核对

从项目根目录进入算例目录；完整配置见[同例 JSON](../../examples/train_CHO/manual/task.json)和[同例 INI](../../examples/train_CHO/manual/task.in)。重复运行时，请在同级新建工作副本以保留相对路径。

```bash
cd examples/train_CHO/manual
```

对照 `src/train/schema.py`，下表汇总本例关键参数及其与默认值的区别：

```{tabularcolumns} \X{22}{100}\X{16}{100}\X{31}{100}\X{31}{100}
```

| 参数 | schema 默认值 | 本例值 | 含义与实操提醒 |
| --- | --- | --- | --- |
| `train_file` | `"dataset.extxyz"` | `../solvent_mace_small1_train.xyz` | 必须含能量/力标签，不能是纯几何 XYZ |
| `valid_fraction` | `0.15` | `0.15` | 自动划分的验证比例；不代替独立测试集 |
| `reference_energies` | `None`（必填） | `{1: -10.71, 6: -48.85, 8: -102.57}` | 表格四舍五入展示；输入文件须保留原始完整精度 |
| `total_epochs` | `120` | `25` | 流程演示预算；正式训练配合 `early_stopping_patience`（默认 `25`） |
| `batch_size` | `8` | `8` | 影响梯度噪声与内存；调整时常需联动 `learning_rate` |
| `learning_rate` | `0.005`（从头） | `0.005` | 微调模式默认值会降为 `1e-4`；损失发散先查标签单位 |
| `optimizer_type` | `"adamw"` | `"adamw"` | 可选 `adam`、`adamw`、`schedulefree`、`snes`（仅 NEP） |
| `energy_weight` | `10.0`（从头） | `10.0` | 微调默认 `5.0`；需与 `forces_weight` 结合量纲统筹 |
| `forces_weight` | `200.0`（从头） | `200.0` | 微调默认 `1000.0`；高力权重有助于局域力场平滑 |
| `compute_stress` | `false` | `false` | 本例未拟合应力，不能据此预测弹性常数或压力 |
| `cutoff_radius` | `5.0` | `5.0` | 截断半径（Å），与 `interaction_layers = 2` 共同决定有效感受野 |
| `correlation_order` | `2` | `3` | 体序展开阶数：2 为三体，3 为四体（本例开启四体关联） |

<!-- primary-four:start -->

### 3.2 INI 调用

将以下输入保存为 `task.in`，或使用算例目录中的同名文件。

```ini
[SYSTEM]
task_type = 'train'

[POTENTIAL]
potential_type = 'mace'
compute_device = 'cpu'
tensor_dtype = 'float32'
potential_path = None

[TRAIN]
train_file = '../solvent_mace_small1_train.xyz'
auto_split = true
valid_fraction = 0.15
random_seed = 42
total_epochs = 25
batch_size = 8
learning_rate = 0.005
optimizer_type = 'adamw'
energy_weight = 10.0
forces_weight = 200.0
compute_stress = false
stress_weight = 0.0
cutoff_radius = 5.0
interaction_layers = 2
channel_width = 64
max_harmonic_l = 1
correlation_order = 3
reference_energies = '{1: -10.707211383396714, 6: -48.847445262804705, 8: -102.57117256025786}'
output_dir = 'results'
output_prefix = 'MACE_Model'

[EXECUTION]
cpu_threads = None
num_workers = 1
inference_batch = 1

[PLOT]
plot_config_file = 'plot.in'
```

```bash
canvas task.in --result-file receipt.json
```

### 3.3 直接命令行

```bash
parameter() {
  python - "$@" <<'PY'
import json
import sys

with open('task.json', encoding="utf-8") as stream:
    value = json.load(stream)
for key in sys.argv[1:]:
    value = value[key]
print(json.dumps(value))
PY
}

canvas --task train \
  '--potential.potential-type="mace"' \
  '--potential.compute-device="cpu"' \
  '--potential.tensor-dtype="float32"' \
  --potential.potential-path=null \
  '--train.train-file="../solvent_mace_small1_train.xyz"' \
  --train.auto-split=true \
  --train.valid-fraction=0.15 \
  --train.random-seed=42 \
  --train.total-epochs=25 \
  --train.batch-size=8 \
  --train.learning-rate=0.005 \
  '--train.optimizer-type="adamw"' \
  --train.energy-weight=10.0 \
  --train.forces-weight=200.0 \
  --train.compute-stress=false \
  --train.stress-weight=0.0 \
  --train.cutoff-radius=5.0 \
  --train.interaction-layers=2 \
  --train.channel-width=64 \
  --train.max-harmonic-l=1 \
  --train.correlation-order=3 \
  --train.reference-energies="$(parameter train reference_energies)" \
  '--train.output-dir="results"' \
  '--train.output-prefix="MACE_Model"' \
  --execution.cpu-threads=null \
  --execution.num-workers=1 \
  --execution.inference-batch=1 \
  --plot.plot-config-file="$(parameter plot plot_config_file)" \
  --result-file receipt.json
```

### 3.4 JSON 调用

```json
{
  "schema_version": "1.0",
  "system": {"task_type": "train"},
  "potential": {
    "potential_type": "mace",
    "compute_device": "cpu",
    "tensor_dtype": "float32",
    "potential_path": null
  },
  "train": {
    "train_file": "../solvent_mace_small1_train.xyz",
    "auto_split": true,
    "valid_fraction": 0.15,
    "random_seed": 42,
    "total_epochs": 25,
    "batch_size": 8,
    "learning_rate": 0.005,
    "optimizer_type": "adamw",
    "energy_weight": 10.0,
    "forces_weight": 200.0,
    "compute_stress": false,
    "stress_weight": 0.0,
    "cutoff_radius": 5.0,
    "interaction_layers": 2,
    "channel_width": 64,
    "max_harmonic_l": 1,
    "correlation_order": 3,
    "reference_energies": "{1: -10.707211383396714, 6: -48.847445262804705, 8: -102.57117256025786}",
    "output_dir": "results",
    "output_prefix": "MACE_Model"
  },
  "execution": {"cpu_threads": null, "num_workers": 1, "inference_batch": 1},
  "plot": {
    "plot_config_file": "plot.in"
  }
}
```

```bash
canvas --run task.json --result-file receipt.json
```

### 3.5 Python API

保存为 `tutorial.py` 后运行 `python tutorial.py`。

```python
import json
from pathlib import Path

from canvas.cli import run_task

with open('task.json', encoding="utf-8") as stream:
    document = json.load(stream)

result = run_task(
    'train',
    base_dir=Path.cwd(),
    result_file="receipt.json",
    potential={'potential_type': 'mace',
     'compute_device': 'cpu',
     'tensor_dtype': 'float32',
     'potential_path': None},
    train=document['train'],
    execution={'cpu_threads': None, 'num_workers': 1, 'inference_batch': 1},
    plot={'plot_config_file': 'plot.in'},
)
print(result["status"])
```

<!-- primary-four:end -->

## 4. 输出文件核查表与实录片段

训练完成后，依次检查 `results/` 中的以下产物：

```{tabularcolumns} \X{38}{100}\X{62}{100}
```

| 输出文件 | 核查要点 |
| --- | --- |
| `*_dataset_partition.json` | 确认 `train`、`valid`（及可选 `test`）帧数与预期比例相符，无意外零帧 |
| `*_train_loss.dat` | 同时检查 `TrainLoss` 与 `ValidLoss` 是否为有限实数；若出现 `NaN` 立即查日志 |
| `*_train_summary.txt` | 核对任务模式、耗时、epoch 数及验证集 MAE/RMSE 单位 |
| `*_mace.model`（或对应部署文件） | 确认文件真实导出且可被后续推理任务加载 |

以下是归档 `run01` 的 `MACE_Model_train_summary.txt` 关键原文摘录：

```text
Task Mode          : Train from Scratch
Total Elapsed Time : 398.38 seconds (6.64 min)
Total Epochs Run   : 25

  Physical Quantity                        MAE               RMSE        Units
  ---------------------------------------------------------------------------
  Total Energy                      525.985430         565.573185     meV/atom
  Cartesian Forces                    0.275406           0.361431         eV/Å
  Cauchy Stress                            nan                nan          GPa

  train_frames                   : 45
  valid_frames                   : 8
```

## 5. 结果分析与人工体检

拿到训练报告，切忌只看“导出 `.model` 成功”就投入分子动力学。先用 4 步体检诊断模型健康度：

1. **核对划分比例**：`45 + 8 = 53` 帧，验证占比 `8 / 53 = 0.15`（15.09%），符合 `valid_fraction = 0.15`。但 8 个验证帧的统计涨落很大——669 个力分量来自这 8 个构型，不能当作 669 个独立样本。
2. **用 RMSE/MAE 比值嗅探误差形态**：对于纯正态随机误差，理论比值 $\mathrm{RMSE}/\mathrm{MAE} \approx \sqrt{\pi/2} \approx 1.25$。本例力的比值为 `0.36 / 0.28 = 1.31`（略偏厚尾，可能有少数高力局部原子拖高误差）；能量的比值却低至 `565.57 / 525.99 = 1.08`，接近 `1.00`，提示这 8 帧可能存在明显的**系统性整体偏移**（例如 `reference_energies` 基线未充分拟合或 epoch 远远不够），而非纯粹的随机噪声。
3. **正视误差量级**：验证能量 RMSE 高达 `565.57 meV/atom`、力 RMSE 为 `0.36 eV/Å`，远未达到定量材料计算（常见经验阈值：能量数 meV/atom、力 0.05–0.10 eV/Å 量级）的要求。本算例**仅用于演示小样本训练与导出流程**，绝不能直接拿去跑研究级 MD 或相变预测。
4. **查清 `TrainLoss = NaN` 的缺口**：归档日志的 `TrainLoss` 列全为 `NaN`（`ValidLoss` 正常记录 25 个值），因此本例**无法**通过“训练损失 vs 验证损失”对比来判定欠拟合还是过拟合。

本例的检查建议保存在 [reference.json](../../examples/train_CHO/reference.json)；该文件不包含实验数值。

<!-- tutorial-results:start -->
### 归档训练结果（run01）

归档算例在 CPU、`float32` 精度下从头训练 C/H/O MACE 25 个 epoch（总耗时 398.38 s），自动划分得到训练 45 帧、验证 8 帧。

```{tabularcolumns} \X{38}{100}\X{62}{100}
```

| 验证集指标 | 本次结果 |
| --- | --- |
| 能量 RMSE | 565.57 meV/atom（8 个构型） |
| 力 RMSE | 0.36 eV/Å（669 个分量） |
| 应力标签观测数 | 0；应力误差为 `NaN`（未启用拟合） |

运行记录中 `TrainLoss` 列全部为 `NaN`，而 `ValidLoss` 有 25 个有效数值。教程损失图仅绘制可用的验证损失；原程序训练损失图与重绘脚本 (外部参考 `manual/tools/redraw_training_for_manual.py`)均予保留。当前数据既不能比较训练与验证损失，也不足以作为通用研究势部署；后续应先核查参考能与标签单位，扩充独立构型库，并用目标物性与短轨迹稳定性检验泛化能力。

训练摘要 (本地归档 `benchmark/tutorial_runs/train_CHO/run01/calculation/MACE_Model_train_summary.txt`) ·
训练损失数据 (本地归档 `benchmark/tutorial_runs/train_CHO/run01/calculation/MACE_Model_train_loss.dat`) ·
划分记录 (本地归档 `benchmark/tutorial_runs/train_CHO/run01/calculation/MACE_Model_dataset_partition.json`) ·
训练日志 (本地归档 `benchmark/tutorial_runs/logs/train_CHO_run01.log`) ·
运行和模型哈希 (本地归档 `manual/_static/results/train_CHO/provenance.json`)

<!-- tutorial-results:end -->

**归档输入** JSON 输入 (本地归档 `benchmark/tutorial_runs/environment_snapshot/example_inputs/train_CHO/task.json`) · [绘图设置](../../examples/train_CHO/manual/plot.in)。

<!-- manual-figures -->

## 6. 排错与收敛检查

### 6.1 常见报错速查

```{tabularcolumns} \X{28}{100}\X{32}{100}\X{40}{100}
```

| 现象 / 报错 | 常见原因 | 直接改法 |
| --- | --- | --- |
| 提示 `reference_energies (legacy E0s) is required for scratch training` | MACE 从头训练未提供孤立原子参考能 | 在 `train` 节补全与 DFT 一致的各元素 E0 字典（键为原子序数） |
| 应力误差一直是 `nan` 或某类标签计数为 0 | 数据集不含应力标签，或 `energy_key` / `forces_key` 与 ExtXYZ 属性名不匹配 | 先设 `check_dataset = true` 扫描标签，再核对键名或关闭 `compute_stress` |
| 训练损失骤升甚至 `NaN` | 学习率过大、标签中混入异常短距崩溃构型或单位混淆（eV vs Ha） | 设 `min_distance` / `max_force` 过滤坏帧，核对单位后再降低 `learning_rate` |
| 在非 NEP 后端设 `ensemble_size > 1` 或 `snes` 报错 | schema 将种子集合与 SNES 进化优化限定在 NEP 从头训练分支 | MACE 不确定性估计改走多模型工作流，优化器改用 `adam` / `adamw` |

### 6.2 收敛与泛化检查维度

```{tabularcolumns} \X{18}{100}\X{42}{100}\X{40}{100}
```

| 检查维度 | 可执行的比较思路 | 应关注的变化量 |
| --- | --- | --- |
| 训练预算 | `total_epochs`: 25 -> 100，配合早停与验证曲线 | 能量整体偏移是否消退，训练/验证差距是否拉大 |
| 数据划分 | 多种子对照 `split_method = "random"` vs `"trajectory"` | 随机划分制造了多少乐观偏差 |
| 模型容量 | 受控调整 `channel_width`、`interaction_layers` 与 `cutoff_radius` | 误差下降幅度、CPU/GPU 耗时及短 MD 轨迹是否发散 |

### 源码与验证案例

- [参数 schema](../../src/train/schema.py)
- [计算 engine](../../src/train/engine.py)
- 对应科学验证案例 (本地归档 `benchmark/validation/cases/train.py`)

<!-- tutorial-calls:start 0:examples/calculation_modes/train_finetune/task.json -->

## 附例 · 小数据集的 MACE 微调

当手头只有少量新构型，但已有相近化学环境的预训练 `.model` 时，微调比从头训练稳妥得多。以已有模型参数 $\theta_t$ 为起点，第 $t$ 步按优化器给出的更新方向 $d_t$ 与学习率 $\eta_t$ 迭代：

$$
\theta_{t+1}=\theta_t-\eta_t d_t
$$ (eq-train-step)

### 与从头训练的关键差异

```{tabularcolumns} \X{26}{100}\X{24}{100}\X{24}{100}\X{26}{100}
```

| 参数 | 主例 `train_CHO` | 本附例 `train_finetune` | 差异说明 |
| --- | --- | --- | --- |
| `potential_path` | `null`（从头） | `"../models/9460266fb151d2.model"` | 非空即触发微调分支 |
| `auto_split` / `valid_file` | `true` / 未设 | `false` / `"dimer_valid.extxyz"` | 显式分离训练与验证文件 |
| `learning_rate` / `total_epochs` | `0.005` / `25` | `0.001` / `2` | 降低步长以保护已有表征 |
| `energy_key` / `forces_key` | 自动检测 | `"REF_energy"` / `"forces"` | 显式绑定 ExtXYZ 标签字段 |
| `tensor_dtype` | `"float32"` | `"float64"` | 本附例使用双精度加载微调 |

进入 [task.json](../../examples/calculation_modes/train_finetune/task.json) 所在目录后直接运行（如需完整 INI/CLI 模板可执行 `canvas --template train`）：

```bash
cd examples/calculation_modes/train_finetune
canvas --run task.json --result-file receipt.json
```

**判读提醒**：回执里的微调标记只说明权重成功加载并执行了更新。真正判断微调是否划算，必须在**同一验证集和同一能量基准**上对比微调前后的能量 RMSE 与力 RMSE；用于材料预测前仍需独立测试集核验。

<!-- tutorial-calls:end -->

## 7. 练习题

1. **数据集体检与坏帧拦截**\
   在工作副本 `task.json` 里开启 `check_dataset = true` 与 `check_duplicates = true`，再查看 `solvent_mace_small1_train.xyz` 中的物种覆盖、最小原子间距与力范数分布。

   *验收思路*：确认 C、H、O 三种原子序数均已出现，无重叠坏帧（`min_distance` 远高于 0.50 Å），并明确验证文件是否含有应力标签。

2. **RMSE/MAE 比值手工诊断**\
   用 `MACE_Model_train_summary.txt` 中的 MAE 与 RMSE 自己计算能量与力的 `RMSE / MAE` 比值，并与纯高斯误差基准 `1.25` 对比。

   *验收思路*：能量比值约 `1.08`（偏低，暗示系统偏移或样本极少），力比值约 `1.31`（略偏厚尾，暗示存在少量大误差原子分量）；据此列出最值得排查的两个方向（E0s/训练不足 vs 高力局域构型）。

3. **防数据泄漏划分改造**\
   将 `task.json` 中的 `valid_fraction` 设为 `0.15`，新增 `test_fraction = 0.15` 与 `split_method = "trajectory"`（或按原文件结构家族手动拆分 `test_file`），比较训练/验证/测试三份文件帧数是否互斥。

   *验收思路*：根据 `src/train/schema.py`，启用 `test_fraction` 时不能同时指定 `test_file`，且 `valid_fraction + test_fraction < 1`；最终 `dataset_partition.json` 中三集总帧数之和应等于原数据集，且无重复构型。

4. **力权重与能量权重敏感性**\
   在保持 `random_seed = 42` 与同一数据划分的前提下，把 `forces_weight` 从 `200.0` 分别改为 `10.0` 和 `1000.0` 各跑一次短预算训练，对比验证集 `Energy RMSE` 与 `Forces RMSE` 的消长。

   *验收思路*：提高 `forces_weight` 通常会先拉低力误差、但可能暂时牺牲能量整体偏移；反之亦然。这也说明为何 {eq}`eq-mace-frame-loss` 必须结合两个指标一起看，而不能只盯总损失。

5. **截断半径与有效感受野**\
   本例 `cutoff_radius = 5.0` Å、`interaction_layers = 2`。估算单个原子通过两层消息传递理论上能感知到的最远邻居距离，并讨论在长程静电主导的离子晶体中这会带来什么限制。

   *验收思路*：两层消息传递的有效感受野上限约为 $2 \times 5.00 = 10.00$ Å；超过该范围的长程库仑或色散作用无法被局域消息传递显式区分，需要考虑长程修正或增大截断。

6. **从头训练 vs 微调的参数边界测试**\
   在 `train_CHO` 副本上删掉 `reference_energies` 并保持 `potential_path = null`，观察校验报错；再解释为什么 `train_finetune` 示例里可以不填或填 `"{1: 0.0}"` 而不报错。

   *验收思路*：从头训练会触发缺少 `reference_energies` 的 schema 错误；微调分支可继承基础模型自带的 E0s（当训练数据未提供孤立原子参考时）。

## 参考文献

1. I. Batatia, D. P. Kovacs, G. N. C. Simm, C. Ortner, and G. Csanyi, "MACE: Higher order equivariant message passing neural networks for fast and accurate force fields," *Adv. Neural Inf. Process. Syst.* **35**, 11423–11436 (2022).
2. Z. Fan et al., "GPUMD: A package for constructing accurate machine-learned potentials and performing highly efficient atomistic simulations," *J. Chem. Phys.* **157**, 114801 (2022).
3. I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," *ICLR* (2019).
