# AWCST independent reimplementation and incremental research

目标：依据《基于多视图对比学习的空间域识别方法研究》第五章独立实现 AWCST，建立可复核母体，再进行真实的增量方法设计。本仓库不是原作者代码，不是精确性能复现，也不是已完成的自主新方法。原作者贡献必须明确引用。

## 快速读档
AGENTS.md → PROJECT_STATE.md → RESEARCH_JOURNAL/2026-12-10.md → EXPERIMENT_SUMMARY.md → REPRODUCTION_NOTES.md → INNOVATION_BRIEF.md。`checkpoint_metrics.csv` 是根据对话中的终端输出整理的索引，原始结果以 results/ 中实际 CSV 为准。

## 本地运行（Windows）
- 项目：`D:\paper\AWCST_reproduction`；Python：`D:\paper\spAttClu_reproduction\.venv\Scripts\python.exe`。
- 原始输入：`D:\paper\spAttClu_reproduction\external_data\hf_hanshu_151508\DLPFC_151508.h5ad`。来源、许可及文件哈希待核实。不要公开上传数据或学位论文。
- 先运行 prepare_data.py 生成 prepared_151508.npz，再运行 model.py 和 losses.py 冒烟测试（已有成功日志）。B0：train_baseline.py；B1：diagnose_loss_scale.py；B2：diagnose_no_contrastive.py；B3：diagnose_fixed_weight.py。评价脚本 evaluate_*.py 绑定历史运行目录；重跑后要显式更换路径，不能覆盖历史。
- Rscript：`C:\Program Files\R\R-4.5.1\bin\Rscript.exe`，mclust 6.1.4。
- 当前代码硬编码路径，未做可移植化；不得声称仓库可在任意环境一键运行。

## 存档边界
Git 计划保留脚本、配置、训练日志、指标及研究文档。原始数据、模型、特征矩阵和逐位点预测默认留在本地，另行备份；未核实许可不公开分享。当前包仅为文档归档，不含用户本地代码或原始结果文件；尚未初始化或推送 Git。

## 2026-12-11 更新入口
PROJECT_STATE.md（最新状态）→ CANDIDATE_DESIGN_20261211.md（诊断与候选机制）→ LITERATURE_SCAN_20261211.md（初步查新，待交叉审查）→ EXPERIMENT_PLAN_V2_20261211.md（协议核查与筛选方案、事前判据）→ v2/README.md（统一运行器，路径由环境变量给定）。v2 代码尚未在真实数据上运行。
