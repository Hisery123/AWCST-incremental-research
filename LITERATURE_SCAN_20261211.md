# 文献查新记录（2026-12-11，初步检索）

**证据等级**：下列条目来自检索结果的题录与摘要；除标注“已读源码/全文”者外，均未通读全文。任何条目写入论文前必须核对原文。检索未命中不等于不存在。供其他 AI 交叉审查，欢迎补充反例。

## 检索方式

- PubMed：`spatial transcriptomics spatial domain multi-view graph contrastive learning`，2025 年至今，命中 9 篇，读取 8 篇摘要。
- 网页检索（6 组关键词）：MuCoST 代码与出处；AWCST BIBM 2025；空间域对比学习的假负样本/邻域正样本/位点级视图加权；node-level / spot-level adaptive view weights；通用多视图对比聚类的样本级可靠性加权；stCAMBL / Spatial-MGCN / MAEST。
- 公开源码：GraphST（JinmiaoChenLab/GraphST，已读 preprocess.py、utils.py、model.py）。

## 未能核实的事项

- **AWCST 会议论文**（仓库记录 DOI 10.1109/BIBM66473.2025.11356799）：网页检索未命中，未核实题录。
- **MuCoST 公开代码**：未找到仓库（xkmaxidian/MuCST 是另一个方法）；Zenodo 上有其评测数据记录。MuCoST 发表于 Brief Bioinform 2024，不是 Nat Commun。
- SEM 论文是否使用 MMD 作为差异度量：检索摘要未提及，需读全文确认（AWCST 的 MMD 加权与其思路同类，这是我的推断）。
- GATCL（AAAI）：仅在检索列表中出现，未核实内容。

## 条目

### 同类骨架（双视图 GCN 自编码器 + 对比）
| 方法 | 出处 | 与本课题的关系 |
|---|---|---|
| GraphST | Nat Commun 2023；源码已读 | AWCST 的预处理、单层 GCN、重构表达 + PCA + mclust + refine 约定的来源 |
| MuCoST | Brief Bioinform 2024，[DOI](https://doi.org/10.1093/bib/bbae255) | 共表达图 + 空间图 + 共享 GCN + InfoNCE；师兄论文三个方法的直接前作与对比基线 |
| DMGCN | PLoS Comput Biol 2025，[DOI](https://doi.org/10.1371/journal.pcbi.1013369) | 空间图 + 余弦特征图 + 注意力多视图编码 + 对比 |
| spCLUE | Genome Biol 2025，[DOI](https://doi.org/10.1186/s13059-025-03636-0) | 多视图图网络 + 对比 + 注意力，单/多切片 |
| STMIGCL | Adv Sci 2025，[DOI](https://doi.org/10.1002/advs.202413545) | 多视图 GCN + 隐空间对比增强 + 位点级注意力融合 |
| SpaHNR | BMC Bioinformatics 2026，[DOI](https://doi.org/10.1186/s12859-026-06545-6) | 稀疏注意力层次节点表示 + 跨视图对比 |
| CroSP | Bioinformatics 2026，[DOI](https://doi.org/10.1093/bioinformatics/btag829) | 多视图图自编码器 + 跨视图对比 + 度量学习（含图像） |

### 视图加权
| 方法 | 出处 | 加权粒度 |
|---|---|---|
| SEM | NeurIPS 2023 | 视图对级：按表示差异给对比损失加权 |
| SpaMWGDA | PLoS Comput Biol 2025，[DOI](https://doi.org/10.1371/journal.pcbi.1013667) | 视图级注意力融合 |
| SpatialDG | Brief Bioinform 2026 | 空间/分子/跨模态嵌入的自适应加权（视图级） |
| Spatial-MGCN、STMIGCL、MGCN-DCL（师姐论文） | — | 位点级，但加权对象是**融合表示**，不是对比损失 |
| DWCL、RAC-DMVC | arXiv 2024/2025 | 通用多视图聚类：视图质量 + 差异双权重；样本对级可靠性图 |
| AFSBGCN/SpaGCAC | IEEE TCBB 2024 | 节点级，平衡自身特征与邻居特征（非视图间） |

### 假负样本 / 正负样本构造
| 方法 | 出处 | 做法 |
|---|---|---|
| stDCL | Adv Sci 2024 | 空间感知对比（近邻拉近、远处推开）+ 聚类级对比 |
| ConSpaS | Brief Bioinform 2023 | 半易负采样 + 加权正样本 |
| IE-HERCL | IJCAI 2025 | 高阶随机游走检测潜在正样本 + 最优传输 |
| MGCF-Net | Front Physiol 2026，[DOI](https://doi.org/10.3389/fphys.2026.1967219) | 冗余削减 + 粒球（组级）对比，明确针对实例级假负 |
| stCAMBL | Brief Bioinform 2026，[DOI](https://doi.org/10.1093/bib/bbag215) | 有偏多视图对比 + 注意力掩码 |
| MCLEF（师兄论文） | — | 视图内对比：图邻居为正样本 |

### 重构目标
MAEST（图掩码自编码器，Bioinform Adv 2025）、DisConST（ZINB + 对比，bioRxiv 2025）。

## 对候选机制新颖性的初步判断

- **A 位点级可靠性加权对比损失**：未检索到在空间域识别中“按位点、由局部跨视图差异决定各视图对比损失权重”的工作。最近邻：SEM（视图级）、位点级注意力融合、RAC-DMVC（通用领域样本对级）。结论强度：弱，仅基于题录与摘要。
- **B 负样本剔除空间邻居**：已有多种相近做法，单独不构成创新。
- **C 位点级门控融合**：已有，属模块组合。
- 待精查关键词：`debiased contrastive spatial domain`、`boundary-aware contrastive spatial transcriptomics`、`uncertainty / reliability weighted contrastive spatial transcriptomics`、`local MMD`。
