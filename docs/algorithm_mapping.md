# 提案逐节映射

文件路径以 treemem/ 为基准。状态 U 表示已写入、未运行，S 表示依赖服务器，A 表示外部适配。测试列指已编写的测试或待执行的服务器检查。

|节号与公式|文件和符号|配置|测试或核查入口|状态与工程假设|
|---|---|---|---|---|
|3.1 h=最后决策位置，s=[h,f]|models/frozen.py last、Frozen.state，environments/state.py State|model.context，train.depth、decisions|test_policy.test_last|S，零起点 decisions 等于 t−1|
|3.1 动作描述、冻结编码|models/frozen.py Frozen.encode，runtime.py Runtime|model.embedding、template|test_server.test_frozen_backend|S，左补齐后按掩码取末位，L2 归一|
|3.1 共享标量 MLP、独立 STOP|router/policy.py Policy.forward、validate，agents/registry.py legal|model.hidden|test_policy.test_masks_and_registration|U，STOP 放末列，无合法动作转强制结束|
|3.2 根 Top-K、尾部|tree/explore.py root_choices、Explorer.sample|root_min、root_max、mass、tail|test_policy.test_width_and_entropy|U，尾项替换、宽度保守预留|
|3.2 B=αH+(1−α)q(1−π_act)|tree/explore.py score、width、expand|train.alpha、cuts、disagreement|test_integration.test_prefix_and_duplicates|U，无可靠项直接取熵|
|3.3 R=正确×(1−λ_c C/Cmax)|evaluators/judge.py Judge.reward|train.lambda_c、depth|test_server.test_sandbox，服务器检查终局|S，路径成本按实际原子调用|
|3.3 Q、V、三种优势与访问权|tree/credit.py backup、credit|train.history、leaf|test_credit.test_hierarchy、test_history、test_leaf_and_forest|U，根权重按 S0 条件概率，其他节点均分|
|3.3 r、裁剪与熵|router/policy.py Decision.distribution，training/loss.py loss、clipped|train.clip、beta|test_policy.test_ratio_and_clip|U，根集合固定，宏一条边|
|3.3 更新与版本冻结|training/trainer.py train、update，training/checkpoint.py save、load|batch、accumulate、distributed、mixed|服务器恢复与多卡一致性检查|S，每轮发布一次或跳过|
|3.4 入口 N 与平均优势|memory/library.py Macro、discover、screen|memory.lengths、frequency、kind|test_credit.test_discovery|U，按入口边和序列去重|
|3.4 宏执行、修复复验|runtime.py Runtime.macro，agents/registry.py math、code、alf|domains/*.yaml|test_integration.test_macro_cost，test_memory.test_order_and_repair|U，内部失败交还路由|
|3.5 d、Δ、单侧下界、注册|memory/validation.py paired、validate、reject，memory/library.py statistics、Library.publish|memory.min_tasks、delta、limit|test_memory.test_task_equal、test_matching_snapshots|U，按题先平均，同批 Bonferroni|
|3.4–3.5 全错题池扩展|memory/failures.py FailurePool、training/trainer.py train、memory/validation.py validate|memory.validation_source、every、validation_size、min_rescued_tasks|test_failure_pool.py|U，训练题条件增益，heldout 可恢复提案协议|
|3.5.1 双路输入与配对原型|memory/library.py structure、channels、centroid、prototypes|group_by、order、mode|test_memory.test_task_equal、test_order_and_repair|U，分组只用执行前可见字段|
|3.5.2 同组融合、局部排序、q|memory/library.py fusion、retrieve、reliability|lambda_struct、threshold、k、gamma、tau_n|test_memory.test_paper_example_and_lcb|U，示例 A=0.565、B=0.825，匹配 B|
|3.6 全局 W、D、固定选择器|inference/search.py stage、allocate、aggregate、infer|infer.*|test_integration.test_global、test_one_commit_for_two_candidates|U，已完成路径占名额|
|4.1 三域划分及判题|datasets/splits.py prepare、Split，evaluators/judge.py Judge.final，environments/alfworld.py World|datasets、fractions、alf|test_server.test_game、test_sandbox|S，按题面规范化哈希及游戏 ID|
|4.2 固定池|agents/registry.py prompt、payload、Pool|domains、model|scripts/static_check.py|U，18 个文本哈希|
|4.3 同架构及系统方法|baselines/systems.py choose、fit、direct，baselines/prm.py，tree/credit.py group_credit|baselines、search|test_credit.test_leaf_and_forest，矩阵服务器运行|A，详见适配说明|
|4.4 重训和冻结对照|../experiments/run_matrix.py plan、main|ablations、experiments/matrix.yaml|服务器 --dry-run 与训练清单|U，D 冻结部署对照复用训练指纹|
|4.5 配对审计与统计|analysis/audit.py snapshots、audit，analysis/report.py bootstrap、analyze，../experiments/generate_figures.py|matrix.yaml、audit_repeats|服务器完整结果核对|S，任务级配对重采样|
|附录 A 数学|agents/prompts/math_*.txt，registry.py math，tools/sandbox.py Sandbox|sandbox|test_integration.test_macro_cost|S，C 工具结果交 N|
|附录 B 编程|agents/prompts/code_*.txt，registry.py code，tools/sandbox.py patch|sandbox.patch_limit|test_integration.test_black_box|S，未独立核实的测试不入库|
|附录 C 交互|agents/prompts/alfworld_*.txt，registry.py alf，environments/alf_worker.py serve|alf.steps、stagnation|test_integration.test_world_replay，test_server.test_game|S，固定实例逐步比对|
