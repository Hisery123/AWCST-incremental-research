# N9 v1 云端轻量化小试（2026-12-15）

## 真实执行
用户上传 N9_cloud_inputs_20261215_181200(1).zip（SHA256 34f2fd6b6215fa990027c0d8bd4f93fc2d20a16a2e1c4354b258cc5c0302ca5a）。151507 D1 4226 spots/4221有标注/K7；151669 D2 3661/3636/K5；两片均33538基因，非负整数值CSR X。原输入检查因列索引未排序在任何拟合前停止；只做CSR规范排序，非零数未改变（5959380/6591121），原脚本及失败日志保留。没有改模型或验收门槛。坐标、条码、标签与N6历史文件一致。无零UMI位点。完整UMI 10955668/13823583，25%保留后2737012/3453870。72个新GMM配置全部收敛并达到Oracle-K，另6个历史CellCharter评分复算，共78行唯一指标、72个新预测。两供体两历史开发片，不是独立验证。一个下采样随机实现，3个GMM技术种子。Linux Python3.13.5, numpy2.3.5, scipy1.17.0, sklearn1.8.0, pandas2.2.3, h5py3.15.1, BLAS/OpenMP单线程。

## 事前冻结协议概要
full/25% binomial thinning seed20261215；每深度独立从观测counts过滤基因总数>=3，按log归一化表达的分箱标准化离散度选5000基因（非Seurat v3），library normalize 1e6 + log1p。PCA5 randomized seed22911 iter5；六邻接1–4跳精确环及自特征拼接25D。普通PCA、均匀、深度权重 sqrt(clip(UMI_j/median, .25,4))、相似度 exp(-d²/(2*median positive squared distance))下限.05（标准化PC距离）、两者乘积、先对log基因表达做自点+1跳均值再PCA5。环内归一化，空环填零。GMM full covariance/n_init1/kmeans/tol1e-3/reg_covar1e-6/max_iter100，seed7449/22911/25842。标签仅用于评分，K来自历史oracle协议。实际计划哈希 d2159a971a3d1c7d7173ce93d6b42bafd4274b7a1c02ac3510d1d4faf6f85c0d，原脚本29d84db1e58ec3c37608e556db155e4161fdef6181dfee2425a3323eb40298c5，输入修订版c4abf5687543260ee35af272aed772248592b2e89fac8fa21a1239ed5bc799ed，修订日志701b984284ce9482530649dc6603e7f7011b2f1b5e1c1ec77485090bf866b870。执行后四项哈希核对通过。

## 主目标FAIL
25% joint ARI .280248 vs uniform .264049，+ .016200未达.02，两片均正(+.000222,+.032178)；vs depth +.002242、vs similarity +.000929，未达各.005。MacroF1 -.015420、严格边级bF1 +.020473，平均质量护栏（-.02/-.01）通过，151669 MacroF1单片降.029716。先平滑再PCA低深度ARI .306884高于joint。原目标FAIL不变。

## 多维优势审查
低深度joint边界F1 .137680 vs uniform .117207（+ .020473，+17.47%相对），两片+ .022008/+ .018938；比depth .117481高，vs similarity .135298仅+.002382，1/2正（-.007059,+.011823）。vs preavg_pca .127290，+.010391，两片正。低深度joint bP .093263, bR .301041 vs uniform .084153/.230582；绝对精确率仍低。full joint bF1 .117041低于uniform .124547和similarity .152180，不能声称普遍边界优势。低深度joint seed agreement .679827 vs uniform .628865，但低于similarity .867058和depth .852712，ARI SD更高；鲁棒性：joint ARI从full .325393降至.280248，下降.045145；uniform .382316→.264049，下降.118267；joint较低起点且低深度不是最优，不能以保持率证明鲁棒。历史full CC ARI .381240、NMI .581821、macroF1 .535778，uniform PCA ARI .382316但NMI/macroF1低；历史预处理和聚类器协议不同，只作背景。无scVI同条件时间，不能宣称端到端提速。估计组件时间joint 25% 1.519 s、full 1.707 s（加载、归一化、PCA、环、加权、GMM之和，不含模拟下采样、记录及评分，不是独立重复端到端计时）。整片全过程RSS 727232/677684 KiB，非单臂比较。无生物学/可信度证据。

## 结论及下一步（未执行）
低深度边界SIGNAL但联合模块独立贡献弱；一次定向确认可先增加已有151508/151673开发片，预先冻结多个独立下采样实现、多个深度及边界F1主目标，对照uniform/depth/similarity/preavg，保留质量护栏。若无法超越仅相似度简单对照，不继续调参。正式论文需新独立样本和最近邻官方方法比较。文献初核：BANKSY (10.1038/s41588-024-01664-3) 邻域加权表达和梯度，PCA-based spatial domain identification (10.1093/bioinformatics/btaf005) 先邻域聚合再PCA，SPCS (10.1093/bib/bbac116) 空间和表达模式联合平滑。已有空间加权PCA和表达相似度平滑，UMI总量也可能反映生物学差异，不能直接当作纯技术可靠性。N9为候选、自主实现不等于已证原创；未完成官方复现/全面查新。项目总控及v1.4已读取，上游第三方SKILL未重新加载。用户下载包N9_cloud_pilot_20261215.zip含104个文件（真实完整CSV/预测、执行脚本、冻结计划、日志、环境、哈希），未包含用户源数据；本公开仓库仅归档汇总与报告，不上传原始输入或逐spot预测。
