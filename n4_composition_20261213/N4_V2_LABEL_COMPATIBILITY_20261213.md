# N4 v2 标签兼容修订（2026-12-13；正式运行前）

用户本地 locate_only 显示12片特征、坐标、CTW_SoftOpt、GlobalStacking、NNLS_all 预测均存在，仅8片缺少h5ad。全盘限定 D:\paper 和 D:\Research 搜索仅找到151676的STAGATE结果h5ad，不使用该预测结果替代真值。历史 CellCharter 代码 scripts/cellcharter/prepare_dlpfc_10_sources.py、mvp_fixed15_dlpfc_10_sections.py 证实历史标注文件及来源：SEDR_analyses/data/DLPFC metadata_source.tsv 的 layer_guess 标准化（8片）；非本次新人工标注。用户核查12份 manual_layer_annotations.csv 存在；151507 CSV 有4961行、4264唯一条码、697额外重复记录、388冲突条码，不得去重后冒充真值，固定不用该CSV。其余11片无重复/冲突。151508、151669、151673 的 CSV 与已有h5ad归一化后有效掩码及标签逐位点一致。

用户最后核查输出（转录）：

```text
[151507] H5AD_ONLY spots=4226 labelled=4221 K=7
[151508] spots=4384 labelled=4381 K=7 extra=0
  mask_diff=0 label_mismatch=0
[151509] spots=4789 labelled=4788 K=7 extra=0
[151510] spots=4634 labelled=4595 K=7 extra=0
[151669] spots=3661 labelled=3636 K=5 extra=0
  mask_diff=0 label_mismatch=0
[151670] spots=3498 labelled=3484 K=5 extra=0
[151671] spots=4110 labelled=4093 K=5 extra=0
[151672] spots=4015 labelled=3888 K=5 extra=0
[151673] spots=3639 labelled=3611 K=7 extra=0
  mask_diff=0 label_mismatch=0
[151674] spots=3673 labelled=3635 K=7 extra=0
[151675] spots=3592 labelled=3566 K=7 extra=0
[151676] spots=3460 labelled=3431 K=7 extra=0
CHECK_FINISHED
```

新增 n4_confirm_v2_labels_v1.py，保留 Claude 原脚本及 N4_CONFIRM_V2_PLAN_20261214.md 不变。固定4 DEV使用原h5ad cluster，8 N4留出使用历史标注CSV，按条码对齐，Layer 1→Layer_1（同v1命名）；记录来源、对齐标签SHA256和预核查数量。新增全部输入预检：条码顺序、聚合缓存误差<1e-5、组成合法性和列顺序/完整行闭合、标签数量与K、缺失数量；151507无独立spot_order时维持已知例外。预检在任何拟合前结束；发现异常停止而不改原数据。原方案已规定开发切片复现检查，新增自动执行，容忍绝对ARI差0.0005（四位小数打印和微小数值波动的执行容忍度，不是性能验收调整）；不通过保留部分指标及预测并停止。运行时依次列4 DEV，再8留出，确保复现门槛先检验。

未改变模型、PCA、GMM、随机种子、尺度、n_init、组成填补、评价函数、冻结GO判据。12×7×5×3=1260次GMM拟合调用，内部初始化2940次。前置检查增加只读处理，不增加拟合。12片均曾用于历史CellCharter研究，8片仅N4未参与选型，不是独立测试。三供体映射沿用原方案。没有修改或上传原始标注/表达文件。本次为源码静态修订，尚未在用户电脑运行；须以真实输出为准。
