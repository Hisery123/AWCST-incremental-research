# 复现说明及假设登记

来源：此前提供的学位论文《基于多视图对比学习的空间域识别方法研究》，AWCST章节5.2及相关实验；此前对话记录关联会议论文 DOI 10.1109/BIBM66473.2025.11356799（正式引用前再核验）。本次存档未重读PDF，以下按此前代码和对话记录，不视为原文逐句核验。

## 配置
- Windows，RTX4070 Laptop GPU，torch 2.7.1+cu126，torch-geometric 2.7.0，torch_scatter 2.1.2+pt27cu126，torch_sparse 0.6.18+pt27cu126，scanpy 1.11.5，anndata 0.11.4，numpy 1.26.4，scipy 1.15.3，scikit-learn 1.7.2，pandas 2.2.3，R 4.5.1，mclust 6.1.4。Python解释器完整版本待记录。
- 数据：151508，X为float32整数值（非零1–232），无raw/layers，支持计数判断但不证明原始来源；空间坐标为像素级数值；有效7类，3个无效标注保留训练、评价剔除。
- 此前对话记录的原文参数：HVG3000，PCA50，空间阈值150，空间/特征邻居6，特征余弦相似度，潜在50，5头，600 epochs，lr .001，lambda .015，tau .05，线性MMD。原文与实现细节须进一步核对。
- 实现假设：Seurat v3 HVG、target_sum=10000、log1p、scale max=10；有向邻居边加自环，按入度构建归一化稀疏矩阵（非对称图并不等于标准无向GCN）；单层线性图卷积、双视图拼接、全节点注意力、每头10维、Gaussian noise std .1仅特征视图训练时；GCN空间解码器；Adam；normalize后ReLU；线性核均值差平方；负MMD softmax，权重参与梯度；单向InfoNCE；所有spot为候选负样本。模型烟测参数470800。以上以实际model.py/losses.py为准，未声称完全符合原实现。
- B0：重构按spot平均的平方L2 + .015 CL。B1：逐元素MSE+.015 CL（等价于B0的CL系数增大3000倍后整体除3000；不等同于保持相对权重）。B2：逐元素MSE，CL系数0；B3：B1权重固定0.5/0.5。B0/B2之间还存在目标整体尺度及优化器数值影响，不直接归因。
- 输出歧义：此前原文核对记录重构矩阵与低维表示描述不一致。两种输入均报告；主要重构→PCA50→mclust EEE，补充融合50维与K-means。EEE和重构PCA是暂定实现，并未证实作者同配置。K=7来自人工类别数，非未知K。ARI/NMI只对4381有效spot计算，NMI arithmetic。
- R warning: mclust包为R 4.5.3构建、运行于4.5.1；已有成功结果，但D0 PCA50 EEE未返回classification，具体失败原因未确认，不归咎于原模型或作者。

## 复现脚本入口
prepare_data.py, model.py, losses.py, train_baseline.py, diagnose_pca.py, diagnose_loss_scale.py, diagnose_no_contrastive.py, losses_fixed.py, diagnose_fixed_weight.py, D1_seed43.py/D1_seed44.py/D2_seed43.py/D2_seed44.py, evaluate_*.py。D0 K-means及梯度诊断曾以PowerShell内联Python运行，未确认独立脚本保存；相应CSV已有终端记录。后续应补归档原始命令或复核脚本（不冒充原执行文件）。
