# N4 小试计划：细胞组成特征接入 CellCharter 式域识别（2026-12-13，运行前固定）

作者：Claude。状态：**脚本已写好并用伪造输入测试，尚未在真实数据上运行。** 本目录为新增，未改动任何历史文件。

## 1. 前一轮的交接

第二轮 CoPotts 按事前规则未通过（主配置 ΔARI +0.0013、2/4 切片为正，且不优于普通多数投票），多尺度共识这条线停止。保留的发现：可靠性分数能区分判对与判错的位点（all100 池 AUROC 平均约 0.73）；全体共识加多数投票是一个较强的探索性对照。结果见 `new_direction_20261212/pilot_results/`。

## 2. 已从源码确认的资源（不需要再定位）

| 资源 | 位置 | 依据 |
|---|---|---|
| 位点级组成预测 | `D:\Research\STdeconv_benchmark\results\CTWRF_DLPFC_multislice_20261123_v1\<切片>\<方法>_prediction.csv`，行索引为条码，7 列细胞类型 | st-deconvolution-research `CTW-RF/experiments/ctw_dlpfc_multislice_application_batch.py` 第 41、119 行；完成记录 `records/2026-11-23_dlpfc_12slice_batch_complete.md` |
| scVI 5 维隐表示 | `D:\paper\CellCharter_reproduction\results\` 下含切片号的文件夹里的 `scvi_latent.npy`（151507：`cellcharter_v032_151507_seed22911_oracleK7`；151508：`cellcharter_151508_scvi22911_features_v2`；其余：`cellcharter_<切片>_scvi22911_features_batch_v1`） | st-clustering-research `scripts/cellcharter/` 下三个特征准备脚本 |
| 位点顺序与阵列坐标 | `D:\paper\ST_Benchmark_Planning\mvp\data\<切片>\spots_aligned.csv`（barcode、array_row、array_col） | 同上；特征准备脚本校验过它与表达矩阵条码顺序一致 |
| 25 维聚合缓存 | 同一文件夹的 `cellcharter_aggregated.npy` | 用于核对本脚本的聚合实现 |
| 标注 | `D:\paper\data\DLPFC\<切片>.h5ad` 的 `cluster` 列 | 前两轮小试已验证可读 |

**关于组成预测的三个事实（来自源码和完成记录）：**
- 8 种方法是 3 个参考式 NNLS 基础法（全部基因、前 300、每类 20 个标记基因）加 5 种融合或对照（EqualWeight、GlobalStacking、CTW_HardSelect、CTW_InvRMSE_p2、CTW_SoftOpt）。**不是** Tangram、RCTD 等六个工具的输出。
- 反卷积只用了参考与切片共有的 539 个基因；参考为 6997 个细胞、7 个大类。
- 151508 有 1 个位点没有预测（共有基因总表达为零）；脚本对缺失位点用该切片的平均组成填补，并在输出里报告个数。

## 3. 借鉴的成熟做法

- SPACEL 的 Splane 模块以反卷积得到的细胞组成为输入做域识别（Nat Commun 2023，[DOI](https://doi.org/10.1038/s41467-023-43220-3)）。
- CellCharter 的“特征 → 多跳邻域聚合 → 高斯混合”流程（Nat Genet 2024），本专题已有完整使用经验。
- 组成数据先做等距对数比变换（ILR）再进入欧氏模型，是成分数据分析的标准做法（Egozcue 等 2003）。直接用 CLR 会使协方差矩阵奇异，所以用 ILR，7 类得到 6 维。

## 4. 设计

所有分支只有 L0 特征块不同，其余完全相同：六邻接阵列图 → 环形（恰好 l 跳）邻域均值聚合 → 全协方差高斯混合，K 取标注层数（Oracle-K），5 个种子。两个尺度：**L0–L4 为主**（与前两轮基线一致），L0–L2 为次。

| 分支 | L0 特征块 | 回答的问题 |
|---|---|---|
| E_scVI(raw,baseline) | scVI 5 维原值 | 基线（表达） |
| E_scVI(z) | scVI 5 维标准化 | 标准化本身有无影响 |
| C_only:CTW_SoftOpt、C_only:NNLS_all | 组成 ILR 6 维 | 只用组成能做到什么程度 |
| **E+C:CTW_SoftOpt** | 标准化的 scVI + 组成 | **主分支：融合是否优于表达** |
| E+C:GlobalStacking、EqualWeight、NNLS_all | 同上，换组成来源 | 哪种组成输出对下游更有用 |
| E+C_shuffled:CTW_SoftOpt | 组成按位点随机置换 | 维数相同但无信息的对照 |
| E+C:CTW_SoftOpt\|pca | 融合特征聚合后降到与基线同维 | 排除“只是维数变多”的解释 |

实现说明：
- 聚合是按 CellCharter 源码逻辑重新实现的（不依赖 cellcharter 和 squidpy）。脚本会用缓存的 `cellcharter_aggregated.npy` 自动核对，输出最大绝对差。
- 高斯混合用 scikit-learn，不是 CellCharter 的 torch 实现，所以基线分支是重新拟合，数值不会与归档完全相同。脚本把归档的 E1/E2 均值并排打印供核对。所有分支用同一个聚类器，内部比较是公平的。
- 附带一个事后的信息量探针：用标注对各分支的特征做 5 折逻辑回归。它使用了标注，只用来回答“组成是否携带表达之外的层信息”，不属于任何方法。

共 10 个分支 × 2 个尺度 × 5 个种子 × 4 张切片 = 400 次高斯混合拟合，每次几秒，无 GPU 需求。

## 5. 判定规则（运行前固定）

主比较：`E+C:CTW_SoftOpt`（L0–L4）对 `E_scVI(raw,baseline)`。继续的条件是同时满足：
1. 平均 ΔARI ≥ +0.02 且 ≥ 3/4 切片为正；
2. NMI 不降；
3. 优于 `E+C_shuffled` 对照。

先看两项自检，任一不过就先停下来报告，不解读结果：
- `aggregate_max_abs_diff_vs_cache` 应在 1e-5 以内（聚合实现与 CellCharter 一致）；
- 基线分支的 ARI 与归档值同一量级（L0–L4：0.504 / 0.487 / 0.287 / 0.504）。因聚类器实现不同，允许有差异，但若相差超过 0.1 需要先查原因。

不满足继续条件时：如果探针显示组成没有增加层信息，N4 到此停止；如果探针显示有信息而聚类没有用上，允许一次调整（把聚合后的融合特征降到基线维数作为主分支，该分支本轮已一并计算，届时只是读数，不再重跑）。

组成来源之间的比较只作描述，不设门槛。

## 6. 预期与限制

- **[假设]** 组成对白质（少突胶质细胞）和第 1 层（星形胶质细胞）的区分最有帮助；对 L2–L6 帮助可能有限，因为只有 7 个大类，没有按层区分的兴奋性神经元亚型，而且 scVI 已经从 5000 个高变基因里学到了大部分细胞类型信息。
- 域识别变好不能说明某种组成估计更准确；真实 DLPFC 没有组成真值。
- 四张切片是已看过结果的开发切片，Oracle-K，探索性。边界 F1 是阵列六邻接图上的严格边级指标，不是专题冻结的线图容差指标。
- 测试只用了伪造输入（伪造数值无意义）。聚合函数与一个独立的最短路实现核对一致（最大差 1.2e-7），但与真实 CellCharter 缓存的一致性要等实验机上的自检。

## 7. 运行

第一步，只读检查文件是否齐全（不计算、不写文件）：

```powershell
cd D:\paper\AWCST_reproduction; git pull; & "D:\paper\spAttClu_reproduction\.venv\Scripts\python.exe" n4_composition_20261213\n4_composition_pilot_v1.py --slices 151507 151508 151669 151673 --locate_only
```

每张切片应列出 9 个文件且关键文件为 OK（`cached_aggregate` 和 `spot_order` 缺失不影响运行）。有 MISSING 就把输出贴回，这只是本地路径问题。

第二步，正式运行：

```powershell
& "D:\paper\spAttClu_reproduction\.venv\Scripts\python.exe" -u n4_composition_20261213\n4_composition_pilot_v1.py --slices 151507 151508 151669 151673 --label_key cluster --archived_csv "D:\paper\st-clustering-research\experiments\cellcharter_dlpfc\E1E2_20261119_RELEASE\derived\all_1200_tasks.csv" 2>&1 | Tee-Object -FilePath "D:\paper\n4_composition_pilot_console.txt"
```

路径与默认值不同时可用 `--feat_root`、`--pos_root`、`--comp_root`、`--data_dir` 指定。回传时请归档控制台文本和输出目录里的 `scores.csv`、`probe.csv`、`input_checks.csv`、`composition_checks.csv`。
