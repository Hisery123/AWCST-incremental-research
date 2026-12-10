# P0 协议核查：实验机操作步骤

在 Windows PowerShell 中逐步执行；每一步确认“成功判据”后再做下一步。所有命令只新建文件，不修改根目录的 B0–B3 脚本和 `results\`。

## 第 0 步：放置代码

把 `v2\` 文件夹放到 `D:\paper\AWCST_reproduction\v2\`（从 GitHub 拉取或解压压缩包均可）。

成功判据：`D:\paper\AWCST_reproduction\v2\awcst2.py` 存在。

## 第 1 步：设置环境变量并做 5 轮试跑

```powershell
cd D:\paper\AWCST_reproduction\v2; $env:AWCST_OUT_DIR="D:\paper\AWCST_reproduction\results_v2"; $env:RSCRIPT="C:\Program Files\R\R-4.5.1\bin\Rscript.exe"; $py="D:\paper\spAttClu_reproduction\.venv\Scripts\python.exe"; $h5="D:\paper\spAttClu_reproduction\external_data\hf_hanshu_151508\DLPFC_151508.h5ad"; & $py awcst2.py --slice 151508 --h5ad $h5 --tag SMOKE --epochs 5
```

成功判据：最后一行以 `[SMOKE 151508 s42]` 开头，六个数值中 `mclust_EEE` 的三项不是 `nan`。
失败时：把完整报错贴回。若只有 mclust 为 `nan`，查看 `results_v2\SMOKE_*\metrics.csv` 的 `status` 列并贴回。

## 第 2 步：运行 P0（8 个变体 × 3 个种子 = 24 次）

在同一个 PowerShell 窗口中执行（沿用第 1 步的变量）：

```powershell
& $py grid.py --stage P0 --slices 151508 --seeds 42 43 44 --h5ad $h5 2>&1 | Tee-Object -FilePath "$env:AWCST_OUT_DIR\P0_console.log"
```

预计耗时：每次训练约 45 秒，加上 3 组 mclust 与 K-means 评价，全程大约 1–2 小时（估计值，未实测）。
成功判据：最后一行是 `FAILED RUNS: none`。有失败时照原样贴回，不要删除任何结果目录。

## 第 3 步：汇总并贴回

```powershell
& $py summarize.py --ref P0_legacy --prefix P0 2>&1 | Tee-Object -FilePath "$env:AWCST_OUT_DIR\P0_summary.txt"
```

把 `P0_summary.txt` 的全部内容贴回（或把 `results_v2\all_metrics.csv` 与 `P0_summary.txt` 提交到仓库）。

## 读结果时先看什么

1. `P0_legacy` 的 `rec_pca50 / mclust_EEE / none` 是否接近 B1 历史值（种子 42/43/44：0.467 / 0.496 / 0.385）。差得多说明新旧代码或环境有不一致，先停下来排查。
2. `P0_fixedw` 相对 `P0_legacy` 的配对差：检验“全局 MMD 权重等同于等权”。
3. `P0_nozc`、`P0_sym`、`P0_normall`、`P0_graphst` 相对 `P0_legacy` 的配对差：量化每项协议偏差的影响。
4. 母体 M0 的选定规则见 EXPERIMENT_PLAN_V2_20261211.md 第 2 节。P0 只用 151508 一张切片，结论仅用于确定母体协议，不作为方法优劣证据。
