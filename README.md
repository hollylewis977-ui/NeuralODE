# NeuralODE

二维 CRN 心肌合成数据上的图神经 ODE：观测 0–500 ms 的 V/Ca，用 RK4 积分预测 502–1000 ms 的 250 帧。
节点 43,573 个，每 2 ms 一帧；750 例分成 25 个 `batch_*.npz`，按文件切 20 / 2 / 3，即 600 训练、60 验证、90 测试。
变形坐标没有进入生成动力学，结果不外推到真实患者。

研究者2026-11-06确认的两个目标统一定义在[工作台正式题目](../cardiac-workspace/projects/cardiac-ep/problem.md)：先分别训练带H/不带H的Pure ODE（0–500ms输入，train的500–1000ms作监督，test预测500–1000ms），再各自从对应权重长窗微调，仅凭test的0–500ms初始化持续自主向后推，2000ms以后也可继续。500–2000ms/重点1000–2000ms是当前监督和首次量化范围；自由窗口不增加test已知历史。蒸馏采用对应微调后教师，学生保留可延续的内部状态/动力学。现快速检索器及TrajectoryStudent固定750帧，不代表开放终点目标完成。H d172/无H56bb均已有完整90例长窗量化，事件保真、2000ms后准确性与可延续毫秒学生仍待完成，精确范围见工作台CURRENT_STATE。

## Install

    pip install -r requirements.txt

主要依赖是 torch、numpy、scipy，`scripts/evaluate_shape.py` 画图时用 matplotlib。服务器 254 上的版本是 torch 2.11.0、numpy 2.4.2、scipy 1.17.1。

## Data

数据放在 `data/`，细节见 `data/README.md`。

- `data/750sample/batch_v10/data/`：25 个 `batch_*.npz`，读取器 `configs/data_loader.py` 只认这一种。
- `data/500SAMPLE/`：原版 TC+GCN / FNO 用的 `dimon_train_dataset.npy`，当前读取器读不了它。

服务器上数据是平铺的 `dataset/batch_*.npz`，命令里用 `--data-dir` 指过去。

## Models

三个设定对应三个 `--model`；模型现按框架存放，完整目录见 [models/README.md](models/README.md)。

| `--model` | 代码 | 模型标识 | 初始权重 | 默认训练量 |
|---|---|---|---|---|
| `graph_memory_v1` | `models/AR/ar_ode.py` 的 `GraphMemoryODE` | `graph_memory_ode_v1` | AR 权重或从零 | 8 epoch × 5 次更新 |
| `graph_memory` | 同上，加 `SpatialMemoryODE` 区域记忆 H | `spatial_memory_ode_v1` | AR / ODE 权重或从零 | 8 × 5 |
| `pure` | `models/Pure_ODE/pure_ode.py` 的 `PureGraphODE` | `pure_graph_ode_v1` | 从零 | 500 × 200 |

`graph_memory_v1` 与 `graph_memory` 的唯一数值差别是：前者建完模型后不再 `set_seed`，后者会重置种子，让不同结构看到同一串数据和噪声。选 v1 可以原样复现第四轮的训练过程。
`graph_memory` 的区域记忆用 `--global-memory none|spatial|single|multi` 选，反馈约束用 `--memory-constraint none|soft|hard`。
`pure` 只有 `none|multi` 两种区域记忆，反馈约束只有 `none|hard`。2026-11-10 起 `PureGraphODE` 删除了主线和九组训练都没用到的开关：`--model boundary`（`memory_write`）、`field_bounds`、`local_relaxation_ms`、`local_state_bound`、PECE 积分器和 `soft` 约束；这些变体的旧 checkpoint 要用当时冻结的源码读取。
共用的图层、RK4 和区域划分在 `models/common/graph_ode.py`，训练与检查点在 `models/common/trainer.py`。
潜态 ODE（`models/Latent_ODE_with_PCA/`）已于 2026-11-10 从本目录删除，其 10 月 22 日的最终结果为负。旧实现见 git 提交 1d21896 的 `NeuralODE/models/{latent_ode,codec}.py` 与 `NeuralODE/scripts/{train,evaluate}_latent.py`，原始目录 `../code/NeuralODE_Latent/` 未动。

## Run

长窗微调统一由`slurm/finetune_horizon.sbatch`调用现有`models/Pure_ODE/finetune_horizon.py`，例如提交时传`--checkpoint`、`--output-dir`、`--strategies plain --schedule full --updates 40 --val-cases 12 --val-every 20`。`--training-plan-file`只重放既有训练病例/终点计划的前`--updates`条，`--validation-cases-file`复用病例清单；跨H/无H分支不得用`--reference-run`复用另一模型的baseline。`--final-validation --test-after-selection`在val选定权重后评全部60val及90test，不以10%绝对门过滤测试；旧`--test-on-pass`行为保留。入口记录父权重、memory_mode、计划和源码SHA，不复制整套源码。2026-11-06无H补齐的固定40+20更新方案见工作台ideas.md的A5-NOH-LONG-20261106。

2026-11-07监督目标改为完整502–2000ms两场病例平均NRMSE各≤5%，新实验显式传`--target-window-ms 500-2000 --target-nrmse .05`；窗口参数影响选模与验收，不改变训练损失。旧默认`1000-2000`保留给历史实验。`--event-loss signed`只改变事件变化方向的损失，默认`split`保持原算法；选择会写入checkpoint，旧checkpoint缺此项时按`split`恢复。该候选尚未证明提升，正式父权重保留。

所有命令都要在 Slurm 分配内运行，没有 `SLURM_JOB_ID` 会直接退出。命令在本目录执行。

    python scripts/run.py --model pure --mode train --global-memory multi --memory-constraint hard --output-dir results/pure_graph_ode/run1
    python scripts/run.py --model pure --mode verify --checkpoint results/pure_graph_ode/run1/best.pt --horizon-ms 16 --backward-ms 16
    python scripts/run.py --model pure --mode evaluate --checkpoint results/pure_graph_ode/run1/best.pt --split test
    python scripts/run.py --model pure --mode rollout --checkpoint results/pure_graph_ode/run1/best.pt --split test --batch-index 0 --sample 0

`--mode` 有 `inspect`、`init`、`train`、`verify`、`evaluate`、`rollout` 六种。
`graph_memory_v1` 与 `graph_memory` 另有 `--ar-checkpoint`（`init` 时是权重来源，`evaluate` 和 `rollout` 时是对照基线）和 `--init-checkpoint`（带新优化器从给定 ODE 权重开始）。
`pure` 不接受这两个参数，`--resume` 也只接受自己这类检查点。
所有默认值在 `configs/default_config.py`，命令行只写要改的。

正式训练 500 × 200 次更新用 `sbatch slurm/train.sbatch [baseline|multi|multi_hard] pure`，它先把 `configs/`、`models/`、`scripts/` 冻结到输出目录并记 sha256，再把完整命令写进 `command.sh`。
该脚本从服务器的 `$PROJECT/NeuralODE` 取源码；其他部署位置用环境变量 `NODE_CODE_ROOT` 指定。模型名后的参数会传给训练入口。

Pure 的新训练可选加速积分与分组激活检查点，例如：

    sbatch slurm/train.sbatch multi_hard pure --ode-solver heun --ode-step-ms 1 --ode-checkpoint-interval 4 --no-ode-rhs-checkpoint

`--ode-solver` 现只有 `rk4|heun`；PECE 积分器（AB3 预测、AM4 单次校正）已于 2026-11-10 从代码删除。`--ode-checkpoint-interval 4` 每四个输出帧保存一次激活，`--no-ode-rhs-checkpoint` 关闭组内逐次 RHS 重算，以增加显存换取训练速度。旧默认仍为 RK4、逐帧/逐 RHS 检查点。`--resume` 沿用检查点内的积分器与检查点策略，命令行参数不会切换旧权重的求解器。11/2 用 PECE 做的连续 20 次更新只验证短程训练速度，尚未确认长期收敛，量化仍见 `results/training_speed/pece_20261102/`。

保留 RK4 的新训练可以先只关闭内层 RHS 检查点：

    sbatch slurm/train.sbatch multi_hard pure --ode-solver rk4 --ode-step-ms 1 --ode-checkpoint-interval 1 --no-ode-rhs-checkpoint

11/3 同权重完整 250 帧更新对照中，原双层检查点 31.26 秒、4.31 GB；只保留逐输出帧检查点 24.29 秒、6.33 GB。四帧分组为 24.09 秒、11.04 GB，额外收益很小，不能假定分组越大越好。COO 换 CSR 的独立对照仅约 4% 的额外加速；该布局试验留在 `../archive/性能实验/训练/RK4/`，没有改默认图或正式队列。计时每次恢复相同权重和优化器，不是累计续训；数值与梯度一致性及同权重 3val 核查见 `results/training_speed/rk4_optimization_20261103/`。恢复旧训练仍沿用其原检查点策略。
区域形态指标和图用 `python scripts/evaluate_shape.py --data-dir ... --checkpoint ... --output-dir ...`。

可变未来窗口微调入口为 `models/Pure_ODE/finetune_horizon.py`，在 Slurm 分配内执行：

    python models/Pure_ODE/finetune_horizon.py --checkpoint /path/to/best.pt --data-dir /path/to/data --output-dir /path/to/new/archive/run --strategies plain balanced --updates 12 --lr 1e-5

它固定真实观测0–500ms，保留V/Ca/h/H自主积分到2000ms；混合预测终点，比较普通损失和前后时间段各占一半的损失。`--updates`指每组真实累计优化器更新数，不是epoch；各组从相同权重和新AdamW开始，使用相同数据计划。训练/验证可使用2000ms标签，不能据此声称该时间范围从未参与训练。验证病例从val中按1500ms后是否有新激活分层选取，测试集不参与。窗口损失在1000ms边界分别使用预测锚点和真实标签锚点，后者只用于算损失；没有真值回灌或未来梯度截断。独立微调检查点记录父权重、更新数、时间协议和配置，可作为后续微调的初始化；旧`scripts/run.py --resume`语义不变。

正式三行场图与三点曲线在[`visualizetions/`](visualizetions/README.md)，沿用`results/plots/pure_baseline/b022_s00/calcium.png`与`traces.png`的版式。入口`visualizetions/plot_snapshot_sci.py`支持从当前权重导出或复用已有预测、跨病例共享色标、单帧NRMSE核对及90例模型对比；通过`slurm/visualizetions.sbatch`提交。`scripts/evaluate_shape.py`保留基础两行预览。

## Output

输出默认写在 `results/<模型名>/`：

- `training_log.json`：每个 epoch 的损失分量、展开长度混合和验证指标。
- `initial.pt`、`best.pt`、`last.pt`：初始、验证最优和最近一次检查点。
- `verification.json`、`metrics.json`、`predictions/<批次>_sampleNN/`：`verify`、`evaluate`、`rollout` 的产物。
- `results/plots/`、`results/test90/`：2026-11-02 整理后保留的最终两组正式图与 90 例量化，说明在 `results/README.md`。此前的 `ode_graph/`、`ode_global/`、`ode_pure/`、`ode_boundary/` 整体在 `../archive/评估结果/历史结果/NeuralODE/results/`。

## Tests

长窗口训练复用 `models/Pure_ODE/finetune_horizon.py`。在254服务器Slurm分配内，使用 `--schedule full --strategies plain --updates 360 --val-cases 12 --val-every 20 --final-validation --test-on-pass --target-nrmse .10`：训练病例无放回抽取，75%更新监督至2000 ms、25%至1000 ms；固定输入0–500 ms，完整未来反向，不使用未来真值反馈。新版按1002–2000 ms的V/Ca病例平均NRMSE中较大者保存target_best；同时保留前段NRMSE相对不恶化超过5%、激活F1不下降超过0.02的best作辅助对照。每次更新原子保存last；最终用target_best验证全部60例，两场均通过10%后核验90例test，前段护栏单列报告。已启动的历史冻结作业仍使用其原选模规则。分母固定150 mV/1200 nM，整段平均目标为两场分别低于10%，不等于所有病例或每个时刻均低于10%。运行数据路径以服务器实际目录为准，11/3为项目下 `dataset/`。

    python -m unittest discover -s tests

测试在 Slurm 内跑，`slurm/tests.sbatch` 是现成的提交脚本。

## 旧目录对照

整理前每个设定一个 `code/NeuralODE_*` 目录，现在合并成本目录。

| 旧目录 | 现在 |
|---|---|
| `NeuralODE` | `--model graph_memory_v1` |
| `NeuralODE_GlobalMemory` | `--model graph_memory` |
| `NeuralODE_Pure` | `--model pure` |
| `NeuralODE_BoundaryMemory` | 2026-11-10 已从本目录删除，旧实现见 git 提交 3a72789 的 `code/NeuralODE_BoundaryMemory/` |
| `NeuralODE_Latent` | 2026-11-10 已从本目录删除，旧实现见 git 提交 1d21896 与 `../code/NeuralODE_Latent/` |
| 各目录的 `utils.py`、`main.py` 中的指标 | `configs/data_loader.py`、`configs/metrics.py` |

九组训练、快照评估、推理加速、`run_suite.py`、`preflight.py`、`real_check.py` 以及各旧 sbatch 是已经完成的一次性实验脚本，没有迁移，原样保存在 `../../archive/历史资料/源码整理/neural_ode_before_unify/`，历史会话用的冻结源码不受影响。
实验记录见 `../../docs/neural_ode/log.md`，其中写的旧路径指向整理前的目录。

长窗微调入口 `models/Pure_ODE/finetune_horizon.py` 的 `late_nrmse` 策略，在完整2000 ms更新上使用1002–2000 ms的病例/通道分别归一化RMSE均值，加0.1倍原综合损失；短1000 ms更新沿用原损失。`--history-noise` 可显式控制历史噪声，`--validation-cases-file` 可复用固定验证病例而重新采样训练计划。对照应共用初始化、病例、终点、优化器及噪声。阶段更新数和累计更新数分别存入checkpoint；只有60例完整验证的两场均值均低于目标，才评选定权重的90例测试。11/4同父权重16更新小配对中，两种损失均未优于40更新父权重；完整60val为V10.959009%/Ca10.348602%；随后独立固定90例测试为V9.610623%/Ca8.950470%，达到用户的整段病例平均10%目标。证据见`../254:/data1/mhl/PDE 心脏代码2/archive/free_window_methods_20261103/session_017/`与`session_018/`。

RK4/Heun 的 `forecast` 小数时刻查询沿固定内部时间网格推进；余步输出从网格左端临时求值，避免查询列表改变后续积分分区。常规2 ms输出路径保留。单独`advance`在非网格时刻续推尚无全局相位缓存。启动一致性核查与保存重载统一使用归一化maxabs≤1e-3且RMS≤1e-5；这是同模型数值一致性标准，与真值NRMSE验收分开。49项既有检查及两例真实网格对照通过，冻结证据`../254:/data1/mhl/PDE 心脏代码2/archive/free_window_methods_20261103/session_022/`。

初始条件记忆目前为归档内独立实验，源码和自定义恢复入口在`../254:/data1/mhl/PDE 心脏代码2/archive/free_window_methods_20261103/session_024/source/`。它在节点中保留19维静态初始条件，并以零初始化投影加入局部ODE条件；比较训练字典推断初始离子态与GRU摘要，两者同参数量。前者用额外初态训练标签，部署仅使用原0–500 ms观测；不能作为一般21维状态可识别性或患者适用证明。真实网格预检通过，正式配对和后续验证结果见工作台CURRENT_STATE与台账，不能把初态标签审计当作预测精度。

已按验证集选定的40次长窗微调权重另有固定90例基准审计：冻结入口在../254:/data1/mhl/PDE 心脏代码2/archive/free_window_methods_20261103/session_025/，不以验证是否10%阻止这次基准测量，90例均须纳入。它不更改上述候选训练流水线的gated规则；原预训练best482已有96600更新，40指新增长窗微调步，非从零训练。三片完整90例已汇总：V9.610623%/Ca8.950470%，另由031独立统计公式复核通过，全部病例保留。

## 1000–2000ms窗口推理

固定40次长窗适配权重在90例测试集的1002–2000ms整段病例平均NRMSE为V **9.610623%**、Ca **8.950470%**；分母150mV/1200nM。每例先在500帧全部43573节点上算RMSE，再平均90例。RTX4090本次90例平均纯模型推理14.731837秒，包含0–500ms编码与未来推进，排除IO、评分和CPU转移。量化与图在`results/long_horizon/free_window_methods_20261103/fixed40_test90_*`，实际计算证据在`../254:/data1/mhl/PDE 心脏代码2/archive/free_window_methods_20261103/session_025/`及`session_027/`，统计审计在`session_031/`。

这是现有合成90例的均值结果；V有51/90例、Ca有50/90例超过10%，晚期激活F1仅0.1715。不能当作每例、每时刻、波前事件或其他数据分布均达标。原60例验证误差仍高于10%，单训练种子和历史测试暴露保留在审查记录。

入口`models/Pure_ODE/forecast_window.py`使用绝对时刻，可指定窗口或`--times-ms`，2000ms只是默认终点，没有硬上限。固定读取0–500ms观测，从500ms共同起点推进完整状态；小数时刻、无序与重复请求都会返回对应结果。默认只导出预测。若加`--include-truth`，在预测结束后读取已有2ms真值供作图；现数据仅至2000ms，更远查询不要加此选项。NPZ和运行记录只留服务器archive，当前源码由wrapper直接调用并记录SHA，不复制source/project。

254服务器当前带H累计60权重的预测示例（上文固定40历史评分仍对应其原权重）：

```bash
PROJECT='/data1/mhl/PDE 心脏代码2'
sbatch "$PROJECT/NeuralODE/slurm/forecast_window.sbatch" \
  "$PROJECT/archive/预测模型/长窗口/model.pt" \
  --split val --batch-index 0 --sample 0 --times-ms 500 1000 2000 2500 3000
```

也可用`--start-ms 2000 --end-ms 3000 --output-step-ms 2`请求一整窗。输出默认在服务器`archive/预测模型/长窗口/预测输出/<作业号>/`。默认无state参数仍从原始观测重算；`--state-out`保存完整V/Ca/h/H与绝对时间，下一次`--state-in`直接恢复，不重新读取或编码历史，权重保持不变。续推时明确指定更远的`--end-ms`或`--times-ms`。状态文件只保存在254 archive，不下载本机。

11/7 Slurm9309/9310及独立9311在val020/s00核查H d172/无H56bb的5次500ms续推至3000：5个场端点与一次连续预测、旧密集预测的相应端点在预设容差内一致，3000ms完整V/Ca/h/H分块比较通过；带H有小数值差，无H本次比较值差0。582来源/边界检查、67行差异量化见[接续CSV](results/long_horizon/memory_physics/stateful_window_consistency.csv)，完整源和运行证据见工作台COMPANION-013。该状态接口目前验证范围是两个正式父的RK4、1ms步、500ms窗口；PECE导数历史与非整步查询不在接续等价承诺内。没有>2000可信真值，当前每500ms约3.6–5.5秒纯模型时间，准确性和毫秒速度未通过；不能用接口核查替代这两项。

研究对照还包括训练轨迹检索：从600个训练病例按0–500ms历史选择3个近邻，读取其已存储训练未来。固定12val选模后全部60val为V5.267186%/Ca5.235417%、激活F1=0.7083；固定90test为V4.907857%/Ca4.736534%、激活F1=0.6281，033统计及跨切分精确初态重复检查通过。它需要额外的训练轨迹库，而且使用了全部600例的长窗标签；原40次微调只覆盖少量长窗病例。此对照不是原NeuralODE单独的性能，也不能仅凭差异判断网络结构优劣。

## 原Pure网络的快速GPU推理

`models/Pure_ODE/acceleration/fast_inference.py`、`models/Pure_ODE/acceleration/forecast_fast.py`与`slurm/forecast_fast.sbatch`提供当前Pure多区域模型的推理加速后端。它使用原ODE网络与权重，未来积分由RK4改为Heun1ms，配合四个Triton融合核及整段CUDA图。没有采用蒸馏学生或训练轨迹检索。原训练、默认PyTorch和自由时间查询入口保留；融合核只用于推理，不提供autograd。

2026-11-04实际核查的权重是累计60次长窗适配的`d17208abbbe89444788c2466926525c0c84a9a1f3b1daa9df1929ef2ae64ad81`。RTX5090上完整90例，0–500ms全部251帧编码、43573节点、502–2000ms全部750帧输出，平均热推理 **0.818855秒**、P95 **0.824825秒**、最大 **0.842708秒**，90例全部小于1秒；1002–2000ms整段病例平均NRMSE为V **9.343180%**、Ca **8.543984%**，分母150mV/1200nM。计时包含独立输出clone，排除IO/H2D/D2H、评分、加载/JIT及CUDA图捕获，不能当作冷启动或磁盘全流程的一秒保证。

原RK4同权重90例为9.296750%/8.470612%，新版本分别增加约0.0464/0.0734个百分点；全60val为10.724907%/10.059073%，原为10.604459%/9.934873%。因此这是在既有绝对10%目标内的速度/精度取舍，不称无损。旧90test已用于开发，单种子/合成数据与事件精度限制仍保留；当前没有重算这一Heun版本完整90例的事件指标。

支持范围是本次固定配置：batch1、43573节点/132区域、宽64/记忆24、两层GCN、`memory_write=None`且无额外场/隐态约束或松弛。单实例串行调用，返回值独立拥有。快速入口始终计算到2000ms，可导出其中标准2ms网格窗口；小数时刻及其他跨度继续用`forecast_window.py`。更改网络、区域写入或新增耦合特征后需同步修改融合核并重新核查，不能直接推广本次速度和误差。

服务器上已冻结并实际核查的代码可直接通过Slurm提交：

```bash
export NODE_CODE_ROOT='/data1/mhl/PDE 心脏代码2/archive/性能实验/推理/融合积分/session_012/source/project'
sbatch "$NODE_CODE_ROOT/slurm/forecast_fast.sbatch" \
  '/data1/mhl/PDE 心脏代码2/archive/预测模型/长窗口/model.pt' \
  --split test --batch-index 0 --sample 0 --start-ms 1000 --end-ms 2000
```

输出默认在服务器`archive/性能实验/推理/融合积分/预测输出/<作业号>/`，含预测NPZ、运行元数据和冻结源码。展示量化为`results/inference_speed/subsecond_20261104/`；完整90例直接证据、逐帧误差、恢复记录和实际CLI/导出核查在`../archive/性能实验/推理/融合积分/session_010..012/`。统计从750帧中的后500帧逐例重建，再90例等权；8811审核最大差1.42e-14个百分点。21项既有Pure检查通过，2真实病例的交付入口与冻结参考最大差≤5.04e-6/RMS≤7.63e-8，实际CLI导出501帧及物理单位/NRMSE核查通过。CUDA图机制参考[PyTorch2.11](https://docs.pytorch.org/docs/2.11/notes/cuda.html#why-cuda-graphs)。

## 毫秒级蒸馏研究候选

监督加速主线为各自微调后的带H/无H Pure ODE教师 → 现有 `models/surrogates/distillation/stateful_student.py` 神经学生，不含PCA/POD或病例检索。`models/surrogates/distillation/train_stateful_student.py`自2026-11-10起只保留全量流程，不再需要`--full-experiment`开关：`main`依次调用`train_teacher`、`train_student`、`evaluate_frozen`。`train_teacher`按`--route`训练教师，`supervised`从父权重微调并使用train的502–2000ms真值，`unsupervised`按研究者2026-11-10选定的定义执行：父权重、训练和选模只读到1000ms的真值，即0–500ms输入、502–1000ms监督，1002–2000ms不用标签，只加初态字典锚点和离线CRN残差（`--physics-warmup-epochs`轮之后才加残差），父权重应取只见过≤1000ms标签的目标一权重；此前“只复用结构、用0–100ms预测102–500ms”的做法因100ms历史不足一个动作电位已废弃；`train_student`冻结最优教师，学生携自身状态自主输出750帧，损失为真值项、教师场KD和500ms边界h/H状态KD，`--functional-weight`可加功能KD；`evaluate_frozen`对教师和学生在train/val/test全部病例按三个500ms窗口评分，并做2500ms接续检查和test计时。`--student-only`跳过教师训练，直接读取已完成的教师。早期32次更新的小规模流程（`--target-mode teacher/legacy`、`--training-plan-file`、`--updates`）已从本文件删除，原A42负面结果、权重和当时冻结的源码仍在服务器`archive/方法研究/自由窗口蒸馏/全窗状态学生/`的`training_code/`与`direct_teacher_distillation/code/`，不算全窗直接蒸馏成功。学生每个10ms宏步更新完整V/Ca、h及可选H，可按50宏步继续500ms；2000ms后精度与完整约300ms速度须另验收。

`models/surrogates/distillation/forecast_student.py`自动识别学生自有checkpoint：StatefulStudent仅编码一次0–500ms，默认`--window-ms 500`携完整状态连续预测，`--end-ms`可超过2000；最后不足10ms时只裁输出字段，完整终态时刻另记。物理单位仅解码一次，CPU往返计时单列。旧`trajectory_student.py`固定750帧路径仍兼容，其`HostTrajectoryForecast`和历史结果保留；不能将旧时间基底学生或低秩代理的速度/精度记到本次可续学生上。所有项目执行仍须254 Slurm，源码与运行证据直接引用现有位置。

V1目前**未通过保精度验收**：固定90后段平均NRMSE V8.8688%/Ca8.5756%，GPU热均1.893ms，但原近窗退化为5.931%/7.058%，后段激活microF1仅.001295（原.174559）。两例CPU到CPU约12–17ms，不代表90例或冷启动保证。不能仅凭低NRMSE把V1当作原ODE替代。学生权重、CUDA CVODE对照、失败与后续训练冻结在`../archive/历史资料/快速预测/`；量化在`results/inference_speed/distillation_pilot_20261104/`。后续历史直达/600train活动监督仍在研究，正式默认ODE入口不变。

## 原编码器与训练轨迹参数的毫秒预测

2026-11-05固定60val选择mix=.5/K2后，完整90test的502–1000ms病例平均NRMSE为V **2.207493%**、Ca **2.305726%**，1002–2000ms为V **4.158226%**、Ca **3.974876%**；对应原d172 ODE为3.192680/2.865291%、9.296750/8.470612%。每例先对全部节点和窗口计算RMSE，再病例等权，分母150mV/1200nM。RTX5090上每例实际编码全部251帧、查询和解码全部750未来帧，90例GPU5次热测平均 **59.180ms**、最大单次 **60.428ms**；正常化CPU输入到独立CPU全输出3次平均 **69.141ms**、最大 **70.568ms**。均不含磁盘IO、归一化、模型加载/JIT/图捕获或导出；模型加载另约2.51s。主评估8997、分进程全90物理单位复算8998、CLI及导出8999均通过，正式Slurm包装9001亦已实际运行。

方法保留原ODE的历史编码权重，用观测产生h/H，再按训练集拟合的距离从600个训练病例的压缩真值未来参数中选2条组合；未来不调用原ODE右端网络或完整场积分。这是需要额外600个长窗标签和参数库的代理器，不是原ODE权重单独换积分器，也不是已成功的神经网络蒸馏。原权重和默认ODE入口保留。参数共13,784,421,565字节，峰值GPU分配25,543,225,344字节；仅在32GB RTX5090、固定43573节点/132区域和2ms输出网格验证，不保证其他GPU、网格、病例分布或2000ms以外。

近窗激活microF1为.894020（原.902346），后段为.742703（原.174559）。近窗活动加权V/Ca NRMSE为4.431388/4.767515%（原3.965968/4.576257%），首次激活漏检也增加，因此只称四项场均值达到保精度门，不能称所有事件或波前指标无损。后段仍有V14/Ca13例达到或超过10%；旧测试集已开发暴露、单种子及有限合成初相位的限制保留，不写患者个体化结论。

实际可复用的254 Slurm入口：

```bash
cd '/data1/mhl/PDE 心脏代码2'
sbatch --output=/data1/mhl/encoded-kernel-%j.out NeuralODE/slurm/forecast_kernel.sbatch
```

默认预测batch_022/sample2，导出1000–2000ms的501帧。可在提交前设置`BATCH_FILE`、`SAMPLE_INDEX`、`START_MS`、`END_MS`，请求须在502–2000ms的2ms保存网格；内部始终产生全部750帧。每次新输出写入服务器`archive/预测模型/快速预测/预测输出/<jobid>/`，只读取查询的0–500ms。当前入口为`models/surrogates/kernel/forecast_kernel.py`，调用`models/surrogates/kernel/{latent_kernel,kernel_model}.py`、`models/Pure_ODE/acceleration/fast_encoder.py`与`models/common/host_runtime.py`和本目录现有configs/models；原实现移入此处，不再保留archive中的project副本。参数只存服务器的`轨迹库/checkpoint/`与`编码器/checkpoint/`，不下载本机，索引见`archive/整理记录/服务器文件索引.csv`。量化结果在`results/inference_speed/encoded_kernel_20261105/`；完整协议与历史冻结证据见`../archive/历史资料/快速预测/encoded_kernel_release.md`及同目录`claim-audit-encoded-kernel.md`。9225核查新入口与原输出NPZ逐字节相同。

2026-11-07研究者明确要求AI代理替代CRN；以下CRN重模拟/数值耦合内容仅为历史离线对照，已排除出部署候选，不再提交该路线实验。当前目标为仅从0–500ms观测初始化的纯AI持续预测：502–2000ms整窗V/Ca病例平均NRMSE，有监督各≤5%，无监督各≤10%；保持可续状态，完整输入编码及输出耗时一并验收。

当前监督主线为 `models/surrogates/distillation/stateful_student.py`，无监督研究入口为 `physical_state_student.py`。以下SoftInterval是历史低秩监督对照，不是Pure ODE直接蒸馏；其候选9593固定600次更新后，60val整窗病例平均NRMSE为V4.907975%/Ca4.997450%；完整状态接续及至5000ms的范围检查通过，9600独立90例为V4.658444%/Ca4.637521%，50/90逐例双5%；9629独立事件补评的900个场NRMSE与9600逐项一致；整段激活F1为0.531720，末窗为0.499505，末窗召回约42.9%，43例真值末窗有激活的病例中3例预测零激活。场均值双5不代表波传播已恢复；2000ms后准确性未知。9601同权重完整251帧编码及750帧双场热推理：RTX4090上GPU输入至独立GPU输出均179.099ms，CPU原始RAM输入至独立CPU输出均389.973ms，后者未达约300ms；加载、磁盘IO及预热另计。9602更改主机传输/归一化路径后CPU全路径均623.090ms，虽预测逐字节相同，性能退化，不采用。9634在导入阶段因局部importlib遮蔽报错，模型与计时调用均为0；原失败保留，不作为新速度结果。修正作用域后9682完成全90核查：GPU驻留输入至GPU输出均179.469ms；新接口从CPU原始RAM至独立、可正常修改的pinned CPU Tensor均197.211ms、P95199.737ms、最大202.494ms，270次均≤300ms，预测与9598逐字节一致。该接口仍在GPU计算，返回物理F32张量，省去额外NumPy深拷贝；真实保活与跨调用写入隔离已核。模型加载、磁盘读取和预热另计；旧NumPy接口390/623ms仍保留。无监督浓度松弛候选9585只用过去窗观测及离线物理先验训练，部署由神经网络更新完整状态；9594独立90例为V25.291746%/Ca15.967430%，未达双10%，末窗激活全部漏检。新64次离线约束更新9596仍出现电压平台，9599在同12例三个过去前缀上的V/Ca平均误差退化为22.980065%/96.414802%，该更新不采用。9625配对实验已完成：同12例三个过去前缀、均仅预测至500ms，父模型V/Ca为8.948299%/8.462216%，map-only96为8.451986%/5.970069%，联合初始化96为7.827251%/5.171967%，通过预注册过去窗对照门。联合权重87c906仅服务器保存，最新未来精度见下段9687结果；辅助held8的Ca单步误差仍有退化，不能称所有指标改善。分母固定150mV/0.0012mM；范围通过不等于波传播正确。最新量化直接放在现有 `results/long_horizon/free_window_methods_20261103/memory_physics/`，源、日志与权重保留254服务器archive；血缘与完整限制见工作台NODE-SOFT-INTERVAL-CASE-COEFFICIENT-FLOW-001及NODE-CONCENTRATION-RELAXATION-JOINT-001。

2026-11-09续评：无监督候选87c/joint96经9684通过12例至3000ms的范围与完整状态接续检查；9686固定90例预测全部冻结后，9687独立CPU评分正常完成，495项一致性检查通过。502–2000ms共750帧、43573节点，逐病例物理F64 RMSE除以150mV/1200nM后病例等权，V为18.376057%、Ca为15.077411%，两场均未达10%，逐例双10%为0/90。较原9594的25.291746%/15.967430%有所改善，仍未解决长窗：1502–2000ms激活F1为0.006619，43例真值末窗有激活中35例预测零激活。该支未来只续推NN估计的Q21；GRU记忆仅用于初始化，没有额外持续h/H，q19不是真实已识别状态，不能单凭这个结构事实归因误差。范围通过、过去窗改善与未来准确性分开；不据此宣称无监督达标或2000ms后准确。4项量化沿用下述memory_physics目录的concentration_relaxation_joint_9687_test90_*；原数据、权重、NPZ、源码和日志仍在254服务器，旧候选结果保留。

SoftInterval当前六例图在[`results/plots/soft_interval/`](results/plots/soft_interval/)：原六例各有600/800/1000ms的V/Ca场图和0–2000ms三点曲线，共18张PNG；CSV及`metrics.json`只存量化数据。9632直接调用本目录现有`visualizetions/generate_visualizations.py`公开函数，无renderer或NPZ副本；500ms为不计分的观测锚点，预测评分502–2000ms。图中整窗及单帧NRMSE与9600最大差分别为4.25e−15、1.34e−14（fraction）。服务器运行区只以软链接指向唯一交付文件；28个文件传至本机后逐SHA一致。

历史研究模式`finetune_physics.py --mode generator-map-preflight`只核固定训练病例的20ms混合物理组件，需同时保存q与h/H，不能当成普通`forecast_window`接口。两分支已完成数值、梯度与重载预检，量化见[固定映射短程表](results/long_horizon/memory_physics/generator_map_preflight_metrics.csv)；原连续步长合同失败及全部限制见工作台COMPANION-014–016。`coupled_shadow.pt`仅服务器保存的软件预检影子，不能作为正式训练父。

物理教师的计算核查直接复用`models/physics/generate_physics_teacher.py`：先用`--compiled-map-preflight --map-reference <固定参考目录>`核对同`.02ms`映射及成本，再用`--compiled-initialization-pair --preflight-dir <已准入目录> --map-reference <固定参考目录>`做初值精度配对；两者均通过现有`finetune_horizon.sbatch`指定`FINETUNE_ENTRY=models/physics/generate_physics_teacher.py`排队。配对仅改变0ms可见场，500ms共同使用最后观测，未来两份预测冻结后才评分。该基线使用额外训练初态先验、包含21物理态，不含学习h/H；不替代原Pure两分支或毫秒学生，完整适用范围见工作台COMPANION-017与[同映射数值表](results/long_horizon/memory_physics/compiled_map_numerics.csv)。

当前病例的物理初始化使用同一入口的`--initialize-past-only --batch <batch文件名> --sample <编号> --initial-visible raw0`，仍须由254 Slurm执行；冻结入口见工作台SOURCE_MAP的A34。`--data-dir`、`--dictionary`、`--graph`和`--output-dir`指向服务器现有材料，`--torch-cache-dir`可复用已有编译缓存。旧CLI的`--normalization-checkpoint`参数仍必填，但此分支不加载它，归一化固定为150mV/0.0012mM。

`replay_past_q500`从实际0ms V/Ca匹配训练52态字典，自主物理推进0–500ms，中间不强迫观测；`raw0`保留字典原F32可见态，`point0`仅在0ms换成观测代表值。返回重置前q500、仅按实际500ms校正V/Ca后的q500、251帧重建及质量记录。19个隐态在500ms边界保持，重置前后均核物理域。状态NPZ只保存在服务器archive；过去窗误差通过不证明隐态真值、未来精度或h/H耦合收益。旧固定病例双臂审计入口保留。
