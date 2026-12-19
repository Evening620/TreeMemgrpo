# 实现与核查状态

静态检查不构成运行验证。各项按最接近当前状态的类别登记。

|阶段|交付|状态|
|---|---|---|
|1|空目录初始化、14 页提案阅读、18 份提示词与原文单词序列及 SHA-256 校验|Implemented|
|1|Conda、Python 3.11/3.12 包、OmegaConf、模型和分域 YAML、环境变量|Implemented but not runtime-tested|
|2|冻结状态及嵌入、HF、vLLM、兼容 API、模型锁与缓存|Requires server dependency|
|2|P/N/C/V/R 和固定 Agg、JSON 与版本检查、可见字段、补丁|Implemented but not runtime-tested|
|2|Linux seccomp 数学执行、Docker 隔离、Math-Verify、深度代码判题、真实 ALFWorld 重放|Requires server dependency|
|3|动态共享评分、STOP、单树、熵和分歧、三种优势、访问权、固定根集合损失|Implemented but not runtime-tested|
|4|连续路径发现、任务级配对、单侧 t、同批多重校正、注册与下一轮发布|Implemented but not runtime-tested|
|4 扩展|全错题池、多进程汇总、轮换抽样、实际挽回门槛、断点恢复及独立验证模式|Implemented but not runtime-tested|
|5|执行前成对原型、资格、同组融合、局部 LCB、可靠度、检索对照|Implemented but not runtime-tested|
|6|单路径、全局宽度、独立采样、预算、聚合、交互命令提交|Implemented but not runtime-tested|
|7|MATH、AIME、DeepCoder、ALFWorld 下载与准备、去重、清单和访问分离|Requires server dependency|
|7|Single、Fixed、Prompted、Majority、Flat、EAH、TreeMem 单路与多路|Implemented but not runtime-tested|
|7|Puppeteer、AFlow、FlowEvo、Tree-GRPO、MAgICoRe、MapCoder、ReAct、StateFlow|Adapted from external baseline|
|8|2×2 和树、成本、停止、结构、验证、执行、依赖、双路、顺序、宽深、鲁棒性矩阵|Implemented but not runtime-tested|
|8|独立审计、开发检索校准、逐题汇总、配对区间、四种表格格式及三种图片格式|Implemented but not runtime-tested|
|9|单机多 GPU、Accelerate、Slurm、原子检查点、恢复、重试、TensorBoard|Requires server dependency|
|10|单元、确定性环境、集成、服务器测试与远端 smoke 入口|Implemented but not runtime-tested|
|10|静态检查器、提案映射与部署说明|Implemented|
|外部完整复现|官方仓库逐提交等价验证、官方分数再现|Not completed|
|实际实验|依赖安装验证、端到端试跑、多种子训练、正式评测和论文数值|Not completed|

## 已执行和未执行

- 读取 PDF，核对全 14 页提取文本、第 2 页图示和附录提示词列。折叠行间空白，保留英文标点和内容。
- 本地仅在临时目录安装 Ruff 与 PyYAML 供静态检查。执行 Ruff 格式、lint、内存 AST 与 compile、内部导入名称核查、YAML 和 TOML 解析、Bash 语法和提示词摘要检查。未导入训练包。
- 未运行 pytest、smoke、矩阵 dry-run、模型生成、GPU 训练、真实 API、Docker、真实环境、数据下载、服务器安装或绘图。无可报告的真实实验结果。

## 仍需验证和限制

1. 依赖固定版本组合、各数据镜像的实际字段与许可、特殊题型、GPU 显存占用、容器资源强制效果、ALFWorld 版本的目标文本及重放确定性待服务器检查。异常划分和缺失金标会中止准备，避免无声删除。
2. 结构输出、前态合法性和补丁范围可程序检查，证明数学步骤依赖、生成测试语义、所有提示约束与无硬编码答案仍需抽样审核。没有参考程序时不信任新测试。通用判题器没有官方逐题特殊 checker。
3. 外部方法均为机制适配，差异见 baseline_adaptations.md。没有复现官方完整搜索语言、原奖励模型、异构编排或持续在线技能演化。
4. 默认检索参数由 pilot 扫描或显式回退。推理停机与分叉阈值为配置初始值，正式发表前需在开发集固定。审计均值正只用于快照相关性，不是显著性结论。重复批次的选择偏差需由独立审计检查。
5. 主程序没有保证 API 与本地 tokenizer 完全一致、容器可抵御所有恶意代码、异构 GPU 逐位相同或跨机器缓存复现。部署前按 server_deployment.md 检查资源隔离并保留版本。
