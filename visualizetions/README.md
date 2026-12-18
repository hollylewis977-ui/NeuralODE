# 正式可视化

本目录自带生成正式图的代码，沿用 `plots/pure_baseline/b022_s00/` 的版式：

- `voltage.png`、`calcium.png`：三列600/800/1000ms，三行真值/预测/绝对误差；场用viridis，误差用magma，跨时刻共享物理色标，误差行标当前单帧NRMSE。
- `traces.png`：三个固定坐标最近节点的V/Ca曲线，500ms锚点保留显示，NRMSE只评分502–1000ms。坐标为(84.4,30.3)、(51.4,52.1)、(34.4,74.7)。
- `error.png`、`traces.csv`、`metadata.json`和根目录`snapshot_errors.csv`：节点误差分布、三点物理值、单帧及整窗量化值。NRMSE百分比的分母为150mV/1200nM。

`generate_visualizations.py`负责从一个rollout NPZ绘图；`plot_snapshot_sci.py`负责导出/复用病例、共享色标、逐帧指标核对、批量绘图与可选90例模型对比。二者不依赖仓库外部的绘图脚本或旧归档程序。

2026-11-06起只直接调用本目录已有文件，工作台索引指向这里。运行记录保存路径/参数/哈希，不再复制绘图脚本或整套configs/models/scripts；核查后图片移入原交付目录，暂存区不保留第二份。元数据在工作目录，交付目录只放图片和量化文件。

评分和显示分开：任务阶段与权重按工作台problem.md两阶段定义。两阶段输入均只到500ms；目标一train监督500–1000ms，目标二两分支分别微调、train监督可到2000ms，测试未来均仅评分。历史真值只追加到黑色参考曲线，不进入模型。本目录600/800/1000ms图和当前三点图评分502–1000ms；目标二后段另评1002–2000ms，不能因当前展示近窗就把长窗微调权重当成未微调基线。三点、单帧和整窗全场NRMSE分开，固定分母150mV/1200nM。9226复算六例168项一致；标题改为Input/Prediction/Point NRMSE，避免Full traces歧义。

2026-10-24：b022_s00/s01/s02及b023_s13的交付`traces.png`已扩展为0–1000ms完整真值，500ms虚线分开观测与预测。模型曲线仍是500ms观测锚点及502–1000ms自主预测；原模型没有0–500ms重建输出。完整绘图通过`plot_time_series(..., history=...)`追加观测真值。现在NPZ含`history_times_ms/history_v_points/history_ca_points`时，本目录入口自动追加0–498ms真值，观测段预测在CSV中为缺失值，不再复制旧session的source/reference/run.sbatch。旧冻结运行只在服务器保留供追溯。

## 复用已有预测重绘

以下命令在服务器的`NeuralODE/`下提交Slurm。`--reuse-predictions`支持`predictions/batch_022_sample00/rollout_selected.npz`及快速代理器的`predictions/b022_s00.npz`；若同目录有`manifest.json`或`export_manifest.json`，直接核对已有预测哈希，不复制预测。

```bash
sbatch --output ../archive/formal_plots-%j.out slurm/visualizetions.sbatch \
  --reuse-predictions ../archive/评估结果/训练评估/evaluation_20261014/plots_sci_20261014 \
  --work-dir ../cardiac-workspace/runs/plots/review_001 \
  --output-dir results/plots/pure_epoch246 \
  --model-name 'Pure ODE (epoch 246)' \
  --metrics-json ../archive/评估结果/历史结果/NeuralODE/results/ode_pure/eval/test90/metrics.json \
  --cases batch_022/sample00 batch_022/sample01
```

默认取上述两例，两例及其全部保存帧共用场显示范围，三个指定时刻跨病例共用误差色标。输出病例名为`b022_s00`、`b022_s01`；可改`--cases`。已有其他病例的`snapshot_errors.csv`行会保留。

`--metrics-json`可省略；提供时必须是完整90例test报告，所选病例全部250帧误差需与其一致。复刻指定历史图时使用相同预测、模型名称和病例组合，以保持色标范围一致。

## 从当前检查点导出后绘图

```bash
sbatch --gres=gpu:rtx5090:1 --output ../archive/formal_plots-%j.out slurm/visualizetions.sbatch \
  --checkpoint /path/to/best.pt --model pure \
  --data-dir /path/to/batch_npz_directory \
  --work-dir ../archive/预测模型/长窗口/预测输出/plot_001 \
  --output-dir results/plots/pure_baseline \
  --model-name 'Pure ODE' --cases batch_022/sample00
```

此入口直接调用现有`scripts/run.py --mode rollout`，只观测0–500ms，自主预测502–1000ms，不再冻结一套源码。预测NPZ只在服务器工作目录保存，核查后图片移至交付目录。工作台记录入口和哈希；本机不下载预测或展开运行副本。

## 快速代理器六例

服务器已有六例预测在`/data1/mhl/PDE 心脏代码2/archive/评估结果/快速预测绘图/session_001/predictions/`；本机不保留这套运行目录。直接用本入口的`--reuse-predictions`指向其父目录，`--model-name 'Encoded kernel surrogate'`，`--cases batch_022/sample00 batch_022/sample01 batch_022/sample02 batch_023/sample00 batch_023/sample13 batch_024/sample00`，输出仍指向`results/plots/encoded_kernel`。`--reference-metadata`可指向已有绘图metadata以包含原共享色标范围。Slurm9223已按此入口重绘，18PNG与原交付逐字节一致，运行中没有source/project副本。

快速代理器预测代码直接使用`../models/surrogates/kernel/forecast_kernel.py`和`../models/`，通过`../slurm/forecast_kernel.sbatch`提交；参数仍只在服务器保管。Slurm9225新入口导出与原075/9001/9210输出同SHA，不改变原模型结果。

## 单个NPZ与模型对比

单个NPZ可在CPU Slurm分配内直接调用：

```bash
srun --partition=CPU --cpus-per-task=4 --mem=8G --time=00:10:00 \
  /opt/miniconda3/bin/python -B visualizetions/generate_visualizations.py \
  --npz /path/to/rollout_selected.npz --output-dir /path/to/figures --model-name 'Pure ODE'
```

NPZ字段为`times_ms`、`coords`、`true_v`、`pred_v`、`true_ca`、`pred_ca`，V单位mV、Ca单位mM。

批量入口可重复追加`--comparison-report '名称=/path/to/metrics.json'`，生成`comparison/error_comparison.png`、`error_rmse.png`、`case_error_distribution.png`及量化`summary.json`。每份报告须有相同90例测试集的完整逐帧误差；支持当前ODE的`per_case[].trajectory`和旧AR部署报告。会核对时间窗、有限性、真值事件及锚点保持误差，不能用验证集或部分测试结果替代。
