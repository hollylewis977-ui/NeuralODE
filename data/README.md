# data

## 750sample

`750sample/batch_v10/data/batch_000.npz` 到 `batch_024.npz`，v10 生成器的二维 CRN 合成数据，每个文件 30 例，共 750 例。

- `u`：电压，单位 mV，形状 `[30, 1001, 43573]`，float16。v10 配置是 2000 ms、每 2 ms 一帧，NeuralODE 只用前 501 帧，即 0–1000 ms。
- `ca`：钙浓度，单位 mM，形状同 `u`。
- `x_uni`：43,573 个节点的参考坐标。
- `x_mesh`、`full_init`、`param`、`geo` 本项目不读。

文件必须是未压缩的 ZIP_STORED NPZ，读取器 `configs/data_loader.py` 的 `NpzBatch` 直接做内存映射，不要用 `np.load` 整体读入，也不要重新打包。
按文件顺序切分：前 20 个训练、中间 2 个验证、最后 3 个测试（`batch_022` 到 `batch_024`）。

## 500SAMPLE

`500SAMPLE/dimon_train_dataset.npy`、`u_norm_params.npy`、`ca_norm_params.npy`，原版 TC+GCN / FNO 用的点云数据与归一化参数。
`configs/data_loader.py` 读不了它，NeuralODE 的所有模型都只在 750sample 上训练和评估。
