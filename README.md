# TreeMem-GRPO

本仓库依据 14 页 TreeMem 双路提案实现三领域研究流水线。语言模型、嵌入模型、工具和角色保持冻结。每个领域单独训练两个标量 MLP，保存独立记忆库和检查点。主实现位于 [treemem](treemem/)，训练与评测入口位于 [experiments](experiments/)。

**验证状态**　本地只做静态检查。仓库不附实验数值。真实模型、容器、数据转换、分布式训练及评测仍需在 Linux 服务器验证。外部方法为研究适配版，不代表官方性能。

## 服务器入口

在仓库根目录执行。先根据服务器修改 .env 中的模型、缓存、GPU、路径。下面的三域手工训练和矩阵训练是两套独立使用方式。矩阵先校准再训练，切换时为 OUTPUT_DIR、LOG_DIR、CHECKPOINT_DIR 指定另一组目录。

~~~bash
cp .env.example .env
bash scripts/setup_server.sh
bash scripts/download_models.sh
bash scripts/prepare_data.sh
source .venv/bin/activate
python -m pytest -q
TREEMEM_ALF=1 bash scripts/smoke.sh

# 单独运行，默认 D、seed 42、单路径
bash scripts/train.sh math
bash scripts/train.sh code
bash scripts/train.sh alfworld
bash scripts/resume_training.sh math
bash scripts/evaluate.sh math
bash scripts/evaluate.sh code
bash scripts/evaluate.sh alfworld
bash scripts/evaluate.sh math --tag multi --set infer.width=2

# 多 GPU 训练示例，另用一个种子
CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 bash scripts/train.sh math --set seed=123

# 论文矩阵，建议在单独的目录中运行
export CHECKPOINT_DIR=paper/checkpoints OUTPUT_DIR=paper/outputs LOG_DIR=paper/logs
bash scripts/run_all_experiments.sh --dry-run
bash scripts/run_all_experiments.sh
bash scripts/generate_paper_results.sh
~~~

单独调度可用 bash scripts/run_main_experiments.sh、bash scripts/run_baselines.sh 和 bash scripts/run_ablations.sh。三者均支持 --domain、--seed、--dry-run 和最后的 --set。默认矩阵遍历三域、三个种子。每一个训练变体都会启动独立训练。查看日志用 tensorboard --logdir paper/logs。

## 宏动作验证

默认每轮收集本次所有叶节点均失败的训练题，每 10 轮从池中轮换抽取最多 64 题。每个候选需要至少 8 道可配对题，至少挽回 1 道。以下命令演示每轮抽取最多 16 题，以及单独保存原提案的独立集对照。

~~~bash
bash scripts/train.sh math --set memory.every=1 memory.validation_size=16
CHECKPOINT_DIR=heldout/checkpoints LOG_DIR=heldout/logs OUTPUT_DIR=heldout/outputs \
  bash scripts/train.sh math --set memory.validation_source=heldout
~~~

续训使用相同配置。旧版配对训练检查点需指定 `memory.validation_source=heldout`。不同模式在独立目录训练和评测。全错题池复用训练题，收益仅描述该类难题，须另报独立审计和测试表现。

## 方法概览

1. 冻结因果模型读取原题与有序可见历史，从固定路由提示末尾取最后层表示，拼接预算、步数、错误和可提交标记。共享打分头按合法描述逐项评分，停机头只读状态。
2. 主方法每题一棵树。根按熵和质量确定集合，中间按联合熵和可靠记忆分歧定宽，再独立采样。共享前缀只执行一次，子节点保存独立快照。
3. 终局正确性乘路径成本折扣。根用旧策略条件均值，多分支用其他兄弟均值，单分支用其他根子树的条件均值或上一轮历史值。更新时重新计算固定根集合上的比值。
4. 从有成功分支的训练题中发现连续角色。默认在[全错题池](docs/experiment_protocol.md#全错题池)抽题，用同一快照比较宏动作与自由路由。按题聚合差值，要求有实际挽回且校正后的单侧 t 下界为正。通过的宏动作下一轮生效。提案原始独立集模式可切回 `memory.validation_source=heldout`。
5. 同组题面、结构向量分别算余弦后融合，匹配组提供局部证据。推理统一约束已完成和活跃路径的总数，只有多个合格提交才调用固定选择器。

## 导航

- [完整文件树](docs/file_tree.md) 和 [交付状态](docs/implementation_checklist.md)
- [公式、配置与测试映射](docs/algorithm_mapping.md) 和 [工程选择](docs/design_decisions.md)
- [环境、离线数据、GPU、Slurm 与恢复](docs/server_deployment.md)
- [实验清单、划分、统计与结果](docs/experiment_protocol.md)
- [基线来源、资源及适配限制](docs/baseline_adaptations.md)
- [提示词 SHA-256](docs/prompt_hashes.json)
