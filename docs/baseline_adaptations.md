# 基线来源与适配边界

所有外部方法均为依据论文机制编写的本项目适配版本。未导入官方仓库代码，官方 commit 不适用。下列版本标识是核对用论文编号，未确认上游实现等价。引用时注明 TreeMem 角色接口适配，并同时给出成本与单独依赖。

|配置|来源与保留机制|任务改动和额外开销|
|---|---|---|
|single|提案 §4.3，完整任务提示|直接生成，允许隔离计算，ALF 每步给出一条命令|
|fixed|提案 §4.3，固定工作流|按域 YAML 顺序，跳过不合法角色，必要时进入可见错误恢复|
|prompted|提案 §4.3，冻结 LLM 选择 ID|展示合法动作描述并计入调用与 token，输出无效记录并回落到首个合法动作|
|puppeteer|[Multi-Agent Collaboration via Evolving Orchestration](https://arxiv.org/abs/2505.19591)，集中式 REINFORCE|同一双头策略，独立轨迹回报乘 log π，单次更新，未复现原系统图演化与异构模型|
|aflow|[AFlow](https://arxiv.org/abs/2410.10762)，工作流树搜索、模型提出修改、开发集回报回传|只用于数学和代码。受限工作流语言为带合法条件的角色序列，UCB 选父，冻结开发集最优方案。未复现任意 Python 工作流和原始算子库。额外搜索成本在 meta.json|
|flowevo|[FlowEvo](https://arxiv.org/abs/2607.21596)，成功流程编译、检索复用与负迁移筛除|训练题预建可调用角色序列，以其他训练题比较效用。ALF 提取首步流程。冻结库进入测试，未移植原持续演化、通用技能代码编译|
|A / flat|[DeepSeekMath](https://arxiv.org/abs/2402.03300)，独立轨迹组相对优势|按角色概率更新，全组均值和总体标准差，奖励统一，未加参考模型 KL|
|forest|[Tree-GRPO v1 §3](https://arxiv.org/html/2509.21240v1)，多初始链、随机非叶扩展、树内与跨树 z 分数相加|按决策步归一化后聚合共享边，以同一裁剪和熵正则代替原 token 目标。扩展次数受统一总预算约束|
|C|提案 §4.3，EAH-Tree-GRPO|无库，仅熵驱动的单树，推理 W=1|
|D / multi|提案完整方法|同一检查点单路径与共享前缀多路径|
|majority|数学单模型独立采样多数投票|按抽取的 boxed 文本投票，相同计数用首项。最终仍用数学判等|
|magicore|[MAgICoRe](https://arxiv.org/abs/2409.12147)，多解一致性、步骤评分、审查和按需修正|换为独立冻结 [Qwen2.5-Math-PRM-7B](https://huggingface.co/Qwen/Qwen2.5-Math-PRM-7B)，按换行分步，读取分隔位置正类概率，额外显存和调用单列。无原模型阈值复刻|
|mapcoder|[MapCoder](https://arxiv.org/abs/2405.11403)，类题回忆、规划、编程、调试|执行模型回忆类题，单计划，使用公开测试或编译反馈，不读取隐藏用例。无原多计划排序|
|react|[ReAct](https://arxiv.org/abs/2210.03629)，思考、行动和真实观察交替|单模型 JSON 输出，按命令步推进 ALF，无原 few-shot 示例|
|stateflow|[StateFlow](https://arxiv.org/abs/2403.11322)，状态机控制|观察、执行、校验、恢复转换到固定池，使用 ALF 可见反馈。未移植原任务实例和完整框架|

系统适配见 treemem/baselines/systems.py、prm.py。同架构采样见 tree/explore.py、tree/credit.py 和 training/loss.py。A、C 同时用于 2×2 对照。只统计一次，避免将相同训练当作重复证据。不同域禁止交叉加载。额外奖励模型仅由 magicore 使用。所有基线仍需同数据、同模型和对应资源在服务器实测。
