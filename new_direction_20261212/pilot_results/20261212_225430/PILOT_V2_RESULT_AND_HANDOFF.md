# 第二轮 CoPotts 小试：真实结果与交接（2026-12-12）

## 来源与执行状态

- 用户在 Windows 科研电脑实际运行 `new_direction_20261212/ms_consensus_pilot_v2.py`，提交 `4e5a8720fc295cc668ff8db35fe824b8495d6a50`。
- 依据用户回传的235行控制台文本，见同目录 [ms_consensus_pilot_v2_console.txt](ms_consensus_pilot_v2_console.txt)。上传的文本首行命令不完整，保留原样；仅隐去最后本地用户目录提示符，非字节级原始日志归档。
- 四张开发切片151507/151508/151669/151673均出现 done 和最终 Saved to，未见错误；各10条件×10种子，复用400份历史预测，新增神经网络训练0次。
- 原始 Windows 输出目录：`D:\paper\ms_consensus_pilot\ms_consensus_pilot_v2_20261212_225430`。四个原始CSV（scores.csv、reliability.csv、copotts_changes.csv、coherence_vs_ari.csv）及逐点结果尚未回传，不声称已归档。
- v1 的 coarse10 共识 ARI 0.4825/0.4520/0.3161/0.5220 与 all100 共识 0.5977/0.5506/0.2478/0.4750 均与 v2 控制台一致（显示精度）。各配置 K_actual 均显示为7/7/5/7；单次均值行是平均簇数。Oracle-K、开发集探索，不能当独立验证。bF1 为六近邻严格边级 F1，非专题冻结指标。

## 主结果（四张切片等权平均，控制台四舍五入）

| 配置 | ARI | NMI | bF1 | ΔARI vs 单次基线 | ΔbF1 |
|---|---:|---:|---:|---:|---:|
| single_mean:coarse | 0.4456 | 0.6096 | 0.1299 | 0 | 0 |
| single_mean:coarse+majority | 0.4517 | 0.6179 | 0.1241 | +0.0061 | -0.0058 |
| seeds10_coarse consensus(v1) | 0.4432 | 0.6118 | 0.1394 | -0.0024 | +0.0095 |
| seeds10_coarse consensus+majority | 0.4477 | 0.6193 | 0.1370 | +0.0022 | +0.0071 |
| seeds10_coarse consensus+Potts_uniform_b1.0 | 0.4484 | 0.6191 | 0.1424 | +0.0029 | +0.0125 |
| **seeds10_coarse consensus+CoPotts_b1.0（主配置）** | 0.4468 | 0.6159 | 0.1349 | +0.0013 | +0.0050 |
| all100 consensus(v1) | 0.4678 | 0.6057 | 0.1752 | +0.0222 | +0.0453 |
| all100 consensus+majority | 0.4853 | 0.6263 | 0.1858 | +0.0397 | +0.0559 |
| all100 consensus+Potts_uniform_b1.0 | 0.4841 | 0.6292 | 0.1578 | +0.0386 | +0.0279 |
| all100 consensus+Potts_uniform_b2.0 | 0.4858 | 0.6306 | 0.1572 | +0.0403 | +0.0273 |
| all100 consensus+CoPotts_b1.0 | 0.4796 | 0.6223 | 0.1636 | +0.0340 | +0.0337 |

完整19个配置、所有切片指标、消融及敏感性见日志。配对差值取脚本输出。

## 按 PILOT_V2_PLAN_20261213.md 的事前标准验收

- 主配置较单次基线 ΔARI +0.0013，2/4切片为正（非≥0.02及≥3/4），bF1 +0.0050，第一项不通过。
- 较同一成员池普通多数投票 ΔARI -0.0009、ΔbF1 -0.0021，第二项不通过；同β均匀Potts也优于CoPotts的平均ARI和bF1。
- **NO-GO：停止当前多尺度共识+精修的精度创新路线，按原计划转 N4。** 不将all100或其他β事后改作主配置。
- all100+majority 较单次基线 ARI +0.0397、bF1 +0.0559，ARI仅2/4切片正向；较同池未精修共识 ARI +0.0175，4/4正向，bF1 +0.0106。可保留为探索性强对照，不等于原创方法；100份成员的计算预算不同。不能说该配置ARI最高（all100均匀Potts β2.0略高）。

## 保留的诊断发现

- v2 的可靠性定义为归一化软隶属度最大值，区别于v1本簇平均共协度；不直接比较两轮数值作为同一指标。
- coarse10：可靠性判别匹配正确的AUROC为0.5157/0.6826/0.7050/0.5824，切片平均约0.6214；all100为0.7339/0.7118/0.7752/0.7161，平均约0.7343。两个成员池的低可靠组匹配准确率均在4/4切片低于高可靠组。边界富集较不稳定（coarse10仅1/4，all100为3/4）；不是校准概率或独立验证。
- CoPotts主配置改变有效位点比例约0.98%–2.16%；整体收益很小。前后分别匈牙利匹配，错转对等数字只作探索性描述。
- 空间连贯度与ARI在coarse10种子内的Spearman有正有负（-0.6933/0.4146/0.1154/-0.3043），不支持单凭连贯度稳定选种子。全100条件相关为正不等价于种子内选择有效。

## 下一步：N4 细胞组成特征接入 CellCharter（建议，尚未执行）

依据 NEW_DIRECTION_PLAN_20261212.md，优先复用 CTW-RF 已有真实DLPFC位点级7类细胞组成预测，以及 CellCharter 已有scVI表示、邻域图、聚合与GMM流程。不重新训练反卷积或scVI，除非后续获得明确授权。

Claude 首先读取以下仓库和最新交接/源代码，定位原始文件实际路径、切片、barcode、组成来源、聚合流程：
- https://github.com/Hisery123/st-deconvolution-research （CTW-RF、PROJECT_STATE、THESIS_EVIDENCE_INDEX、源文件）
- https://github.com/Hisery123/st-clustering-research （CellCharter、PROJECT_STATE、CURRENT_RESEARCH_HANDOFF、实验脚本）
- 当前仓库的 NEW_DIRECTION_PLAN_20261212.md、v1/v2 实验记录。

请设计最低成本的小试：固定聚合尺度、GMM、K与种子，比较表达表示原版、仅组成、表达+组成；若条件允许加入同等维度或组成置乱对照，并比较单工具与已有融合组成。核查条码交集及顺序、重复、7类组成列、非负/闭合、零值处理及CLR/特征块尺度；所有候选只在开发切片上筛选。真实DLPFC无组成真值，域识别改善不能直接证明组成预测更准确。首轮先用现成文件，不盲目重跑或调参，提前确定继续条件；若关键本地文件不可得，给出一条只读定位命令。

若需要新脚本，新增独立 N4 目录和实验方案，不修改历史文件。用户手动运行Windows实验，ChatGPT直接归档回传日志及汇总，Claude依据GitHub继续设计。四份v2原始CSV待用户提供；不阻碍N4资源定位。
