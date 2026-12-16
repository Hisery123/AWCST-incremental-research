# 开源驱动的自动化科研工作流 Skill v2.0

版本：2.0.0｜2026-12-16｜适用 ChatGPT / Claude / 科研协作助手
继承 RESEARCH_SKILL_V1.5.md（v1.5.1）及项目总控；旧版为补充，历史协议、已完成工作、毕业优先与来源偏好不变。本文件是流程指令，不是已部署的自主科研软件。

## 0. 工作方式
默认信任、行动优先。优先复用成熟论文的官方代码、数据、配置、容器、评价和绘图；遇到实际阻断才最小适配。低成本候选先小试，常规问题阶段末集中复盘。用户在 Windows/WSL 手动执行，一次一个命令或短步骤（目的、预期、报错处理）；助手不默认控制电脑、启动 Codex、购买 API 或后台训练。已授权轻量云端计算可实际运行并回传证据。用户负责关键科学决策；不承诺发表。

## 1. 开源能力组合（按需，不重复造平台）
- Spotless https://github.com/saeyslab/spotless-benchmark ：唯一当前执行中心，直接用官方 run_dataset/run_standard/generate_and_run 和方法接入接口。原版保留，新增算法单独适配，官方指标不改。
- Open Problems https://github.com/openproblems-bio/task_spatial_decomposition ：备用基准与外部确认，先核对数据是否真正独立、任务及 JSD 口径，不直接合并分数。历史源码阅读发现模拟细胞参考池重叠及随机坐标等限制，必要时增加独立确认。
- AutoResearch https://github.com/karpathy/autoresearch ：借鉴固定 prepare/eval、可变 train、program.md、固定预算、实验表。预算按任务定，不照搬五分钟或无限循环，不删除失败。
- AI Scientist v2 https://github.com/SakanaAI/AI-Scientist-v2 ：借鉴渐进式实验树、分支预算、失败调试上限、研究管理者；成熟模板优先于开放式搜索。仅学习公开说明，未安装运行；直接使用源码前查许可证及 AI 使用披露条款。
- Nextflow https://www.nextflow.io/docs/latest/reports.html ：运行、缓存、trace/report/timeline。已安装且可执行 Spotless；优先内置功能，不另造调度器。
- DVC https://doc.dvc.org/user-guide/experiment-management 与 MLflow https://mlflow.org/docs/latest/ml/tracking/ ：借鉴数据版本、run/参数/指标/产物追踪；当前 Git + TSV + Nextflow 日志足够，真实出现管理瓶颈才安装。
- Supervisor-Skills https://github.com/HKUSTDial/Supervisor-Skills 与 Nature-Skills https://github.com/Yuan1z0825/nature-skills ：按任务路由实际读取对应 SKILL.md 及必需 references 后采用；不假称原生安装。已有项目写作、图表、归档规则继续有效。
来源状态：Spotless、Open Problems、AutoResearch 此前做过关键源码静态阅读（见 v1.5.1）；本次复读 AutoResearch/AI Scientist v2 README 及 Nextflow/DVC/MLflow 官方文档，未实跑后五者的新增集成。不是全面查新或许可核验。

## 2. 可重复运行的科研循环
S0 继承：选择现成官方数据和最小示例，固定版本、原版及输入输出。S1 原版：跑通基线，确认协议与输出；运行成功不等于论文性能复现。S2 发现：用正式开发数据的误差、失败、资源与原论文局限提出可测问题，读取最相关源码及前作，不从想添加的模块反推缺陷。
S3 小试：默认 1–2 个开发样本、2–3 个候选、必要时合计约4–12次训练；明确总运行次数/时间/磁盘预算，按任务调整。单个候选只改变一个主要因素，优先低成本成熟机制。固定数据、评价、对照、选择规则；不为候选调整对手。每节点 parent_id、假设、唯一改变、代码版本、配置、预算、真实输出、状态、下一步；成功/无改善/异常/中止全部登记。调试次数及总预算事先限定，不无限搜索。
S4 定向确认：主目标 PASS/FAIL 与其他 SIGNAL/NO-SIGNAL/NA 分开。按实际任务选择整体质量、局部/稀有、边界、稳定性、鲁棒性、效率、可信度、生物学/下游价值；不是八项全测。先与最简单替代比较；值得继续才扩展分支；无价值则停止候选，继承平台。新优势另立目标，不改写旧失败。
S5 正式验证：冻结主指标、效应门槛、质量护栏、数据划分、预算、原版/简单替代/强基线/消融、统计单位。独立测试不用于选型；已见样本不得改称独立测试。区分供体、切片、FOV、spot、种子及技术重复；非劣效需预设容忍界及相应证据；无组成真值不声称真实误差。正式主张核对最近邻工作及许可，明确新增机制，保留反例。
S6 论文：从真实结果表生成图与正文；问题→现有不足→新增机制→证据→适用范围。指标/图必须可回溯到结果文件，引用有真实来源，缺失填 NA 并解释，区分实测、文献报告、假设、计划。无全面 SOTA 也可有实际贡献，不能把同一贡献重复包装。AI 辅助按期刊实际要求披露。
S7 归档：保留 code/diff、配置、日志、预测、指标、资源、失败和数据清单。更新 PROJECT_STATE.md、科研日记及下一步；AGENTS.md 低频维护。新课题先查已试分支、已有论文与共享资产，再启动，绝不因换对话重跑。

## 3. 三个可直接复制的最小模板
研究任务卡：question | parent_baseline | prior_art | frozen_data_and_eval | mutable_files | primary_metric | quality_guardrail | simple_control | pilot_budget | stop_condition | heldout_boundary | next_action。
实验账本 experiments.tsv（追加，不覆盖）：
run_id	parent_id	stage	hypothesis	method	data_id	seed	code_ref	config_ref	budget	status	metrics_path	predictions_path	log_path	trace_path	decision
状态 PLANNED/RUNNING/COMPLETED/FAILED/ABORTED；无原始输出不得标完成。缓存、首次拉镜像、实际计算分别登记；失败不填0。
证据索引 evidence.tsv：claim_id	claim	evidence_type	source_path_or_doi	independent_unit	scope	limitation	verified
只将已核实证据用于结果、图表和结论，旧实验日志可导入而不重训。

## 4. 当前 Spotless 执行约定
工作目录 /mnt/d/paper/spotless-benchmark；WSL Ubuntu、Java 21、Docker 29.10.2、Nextflow 24.10.9，Docker数据已迁D盘；用 NXF_VER=24.10.9 ~/nextflow。新版本语法及 echo 指令不兼容，已解决；不要默认升级。Clash 保持现有设置，下载遇实际阻断才处理。仅改本地 rootdir，不改算法。正式实验先选择官方标准中的少量开发样本，先查实际文件、清单与官方命令；避免一次运行所有方法/样本。记录数据版本、完整本地 commit（尚待采集）、配置、镜像 digest（尚待采集）。
下一次正式任务计划启用 -with-trace <unique_trace.tsv> -with-report <unique_report.html> -with-timeline <unique_timeline.html>，使用唯一运行目录/文件避免覆盖，必要时先确认配置及选项。trace 的 realtime/peak_rss 等仅是任务级估计，GPU峰值另测；缓存不当作计算耗时。效率比较同硬件同数据、明确线程/预算、热缓存与冷启动、训练/推理/端到端、质量护栏；存储占用不等于 RAM。空间不足、失败与资源数据保留。
已实测（用户回传 2026-12-16 Quickstart 同测试数据，非正式性能复现）：MuSiC RMSE .0408896836253771 / JSD .125183611352673 / corr .894764762827584 / F1 .635；RCTD .0360881714828721 / .0638978453335944 / .922896429419339 / .849；cell2location .100640618974859 / .618528399135634 / .339849877239263 / .343；NNLS .04581719151923 / .144312101760078 / .827279406315147 / .680。cell2location 本地10轮训练仅冒烟。结果位于 results/test_sp_data/metrics_<method>_test_sp_data，预测位于 deconv_proportions/test_sp_data/。完整文件尚在用户本地，不冒称已上传。
下一步：等待用户确认 Zenodo v7 standards.tar.gz 下载完成（https://zenodo.org/records/11074215），检查实际归档与解压空间，再按作者官方正式数据协议运行少量基线。效率/精度权衡优先作为问题线索（近 RCTD 质量、降低资源），不是锁定创新或已验证性能；查最近邻效率方法后再定。暂不重启 AWCST，不重复 CTW-RF/CARR-lite 已完成工作。

## 5. 验收与协作
本次仅升级工作流，未执行新的模型训练或自动代理集成。三个仓库共享规则可按已授权方式归档，保留历史并核验 commit。日常回复只需结论、实际结果、唯一下一步；不反复审查。先产出有效实验与论文证据，不为工具数量或流水线本身牺牲研究进度。
