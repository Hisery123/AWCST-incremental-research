# v2：统一实验代码

独立实现，非原作者代码。根目录的 B0–B3 脚本与结果不受影响。

- `awcst2.py`：单次运行（预处理 → 训练 → 评价）。协议开关与机制开关都是命令行参数，默认值等同 B1。
- `grid.py`：按阶段批量运行（P0 协议核查、P1 机制筛选）。
- `summarize.py`：按事前固定的主指标汇总 `all_metrics.csv`，输出每个变体相对参照变体的配对差、胜出次数和按供体的均值。
- `RUNBOOK_P0.md`：在实验机上运行 P0 的逐步操作与成功判据。
- `zero_train_check.py`：零训练检查（平滑 PCA 基线；基于已有预测的多种子共识）。不训练模型，输出到新的 `zero_train_check_<时间>/` 目录。
- `make_synthetic.py`：生成合成分层切片，仅用于冒烟测试，不作为任何证据。

## 环境变量

```powershell
$env:AWCST_DATA_DIR = "D:\paper\data\DLPFC"      # 内含 151508.h5ad 等
$env:AWCST_OUT_DIR  = "D:\paper\AWCST_reproduction\results_v2"
$env:RSCRIPT        = "C:\Program Files\R\R-4.5.1\bin\Rscript.exe"
```

未设置 `RSCRIPT` 且 PATH 中没有 Rscript 时，mclust 行记为 `no_Rscript`，只输出 K-means。

## 运行

```powershell
python grid.py --stage P0 --slices 151508 --seeds 42 43 44
```

```powershell
python grid.py --stage P1 --base graphst --slices 151507 151508 151669 151673 --seeds 42 43 44
```

标注列自动在 `cluster / ground_truth / layer_guess / Region / annotation` 中查找，也可用 `--label_key` 指定。

## 输出

每次运行：`<tag>_<slice>_s<seed>_<时间戳>/`，含 `config.json`（参数、代码 SHA-256、数据字节数）、`training_log.csv`（含位点权重的均值/标准差/极值）、`metrics.csv`、各聚类预测、`spot_weight_s.txt`。所有运行追加到 `all_metrics.csv`。

评价网格：输入 {rec_pca20, rec_pca50, emb} × 聚类 {kmeans, mclust_EEE} × 后处理 {none, refine50}，指标 ARI / NMI / HS。

## 已验证范围

仅在合成数据、CPU 上验证了全部 P0/P1 变体能跑通且数值有限（见 RESEARCH_JOURNAL/2026-12-11.md）。未在真实 DLPFC 数据或 GPU 上运行，`P0_legacy` 与历史 B1 的数值一致性尚未检验。
