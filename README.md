# TreeMem-GRPO

本仓库依据 14 页 TreeMem 双路提案实现三领域研究流水线。语言模型、嵌入模型、工具和角色保持冻结。每个领域单独训练两个标量 MLP，保存独立记忆库和检查点。主实现位于 [treemem](treemem/)，训练与评测入口位于 [experiments](experiments/)。

**验证状态**　本地只做静态检查。仓库不附实验数值。真实模型、容器、数据转换、分布式训练及评测仍需在 Linux 服务器验证。外部方法为研究适配版，不代表官方性能。

## 服务器入口

### 已有 PyTorch 2.8.0 的租用服务器

在 Linux 项目根目录执行。先在终端激活镜像预装 PyTorch 的 Conda 环境，允许 Python 3.11 和 3.12。下面的安装会在该环境中安装或调整其余依赖，并禁止另装 Torch。如需保留预装环境原貌，可先用 Conda 克隆一份再激活副本。只在别的 Python 环境装过 Torch 时，新的 Conda 环境无法直接复用它。

~~~bash
conda env list
# 如果当前环境就是镜像提供的环境，可直接使用以下命令
python -c 'import sys,torch; print(sys.executable,torch.__version__,torch.version.cuda)'
export TREEMEM_ENV="${CONDA_DEFAULT_ENV:?Activate the image Conda environment first}"
export REQUIRE_PREINSTALLED_TORCH=1
export MATH_SANDBOX=seccomp
bash scripts/math_formal.sh env
bash scripts/math_formal.sh sandbox
~~~

换终端需重新导出这些变量，或把实际环境名和设置写入项目根目录的 `.env`。新建环境时不设置 `TREEMEM_ENV` 和 `REQUIRE_PREINSTALLED_TORCH`，直接运行 `bash scripts/setup_server.sh env`。默认创建 `treemem`，优先复用已有的 2.8.0 或 2.7.1。缺少 Torch 时按 `TORCH_VERSION`、`TORCH_INDEX_URL` 安装，默认使用 2.8.0 和 cu128，可按[官方版本表](https://pytorch.org/get-started/previous-versions/)选择。安装和训练脚本自动激活 Conda。正式和试跑的单卡配置会检查 CUDA 可用性与 BF16 矩阵计算。

数学默认在独立 Linux 进程中执行真实的 Python `solve()` 与 Math-Verify 判等，无需 Docker daemon。脚本检查 libseccomp、文件与网络访问限制、精确计算和等价判定。过滤器安装失败会停止，详见[部署说明](docs/server_deployment.md)。代码题仍使用 Docker。

### 正式 MATH 实验

~~~bash
# 上面的 env 和 sandbox 都成功后再下载数据与模型
bash scripts/math_formal.sh prepare
bash scripts/math_formal.sh check
# 显式启动主实验
bash scripts/math_formal.sh main
~~~

也可用 `bash scripts/setup_server.sh math` 连续完成安装、自检、下载和计划预览，不启动训练。正式实验目录默认为 `outputs/math-formal`，可提前通过 `TREEMEM_FORMAL_DIR` 指向数据盘。各阶段保持同一环境、路径与后端。已有 Docker 时可全程设置 `MATH_SANDBOX=docker`，由 sandbox 阶段构建并记录镜像。旧 Docker 训练的恢复需要保留原配置和镜像。

正式模型为 Qwen3-4B-Instruct-2507、Qwen3-4B-Base 和 Qwen3-Embedding-0.6B，另下载弱模型与 PRM 供消融和基线使用。单卡 BF16，每轮 8 次训练采样，1000 轮，默认全错题池。主实验包含三个种子的校准、主方法训练、审计和评估。用 `bash scripts/math_formal.sh full` 加入基线和消融。矩阵中的 pilot 是独立校准训练，沿用正式参数。

### 单种子正式实验

用 `bash scripts/math_formal.sh plan --seed 42` 预览，用 `bash scripts/math_formal.sh main --seed 42` 启动。省略种子时沿用三种子矩阵。每个种子先独立训练 Pilot，在开发集用配对收益确定哪些宏动作有帮助，再按这些动作的召回率选择结构权重和相似度阈值。D 用选出的参数从头训练，使用独立的检查点和记忆库。校准结果保存在正式目录下的 `outputs/math/pilot/42/dev/selection.json`。没有有效正例时保留默认值。直接启动 D 的试跑请使用独立的日志、模型检查点和输出目录。

训练时可用 `tail -F train_seed42.log` 查看逐题日志（假设启动时重定向到这个文件）。每次生成和节点处理完成后立即打印，长任务默认每 15 秒补报一次。用 `TREEMEM_PROGRESS_SECONDS=30` 调整补报间隔，设为 0 关闭训练进度输出。生成调用按请求计数，含执行中的请求，分母是预算上限。树会动态增长，节点数显示已处理数和当前已建数。每个进程独立估算时间，首题结束后用平均题耗时估算，首轮结束后用完整轮耗时估算当前训练阶段，不含后续校准或其他阶段。续训后重新计时。

MATH 的 EAH 训练使用 seccomp 时默认让已结束分支的判题与后续探索重叠。判题仍按遍历顺序汇总。CPU 资源紧张或需对照串行判题时可设 `TREEMEM_OVERLAP_JUDGE=0`。在 `logs/math/<阶段>/<种子>/rounds.jsonl` 查看每轮采样吞吐量 `sampling_tokens_per_second`（输出 token 数除以各题采样耗时之和）和主进程 PyTorch 显存峰值 `peak_allocated_gib`、`peak_reserved_gib`。

### 20 轮单卡 MATH 试跑

~~~bash
bash scripts/math_pilot_conda.sh setup
bash scripts/math_pilot_conda.sh prepare
nohup bash scripts/math_pilot_conda.sh train > pilot.log 2>&1 &
tail -F logs/pilot/math/D/42/rounds.jsonl
~~~

只下载三个 Qwen3 模型用 `bash scripts/math_pilot_conda.sh download`。单独准备数据用 `data`，续训用 `resume`。每 5 轮评估 16 道开发题，候选与全错题足够时验证宏动作。目录分别为 `models/math-pilot`、`data/math-pilot`、`logs/pilot` 和 `checkpoints/pilot`。正式与试跑使用不同输出目录。

### Docker 三领域实验

在仓库根目录执行。先根据服务器修改 .env 中的模型、缓存、GPU、路径。下面的三域手工训练和矩阵训练是两套独立使用方式。矩阵先校准再训练，切换时为 OUTPUT_DIR、LOG_DIR、CHECKPOINT_DIR 指定另一组目录。

~~~bash
cp .env.example .env
INSTALL_ALF=1 bash scripts/setup_server.sh docker
bash scripts/download_models.sh
bash scripts/prepare_data.sh
conda activate "${TREEMEM_ENV:-treemem}"
python -m pytest -q
TREEMEM_ALF=1 TREEMEM_DOCKER=1 bash scripts/smoke.sh

# 单独运行，默认 D、seed 42、单路径
bash scripts/train.sh math
bash scripts/train.sh code
bash scripts/train.sh alfworld
bash scripts/resume_training.sh math
bash scripts/evaluate.sh math
bash scripts/evaluate.sh code
bash scripts/evaluate.sh alfworld
bash scripts/evaluate.sh math --variant multi

# 多 GPU 训练示例，另用一个种子
CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 bash scripts/train.sh math --set seed=123

# 论文矩阵，建议在单独的目录中运行
export CHECKPOINT_DIR=paper/checkpoints OUTPUT_DIR=paper/outputs LOG_DIR=paper/logs
bash scripts/run_all_experiments.sh --dry-run
bash scripts/run_all_experiments.sh
bash scripts/generate_paper_results.sh
~~~

单独调度可用 bash scripts/run_main_experiments.sh、bash scripts/run_baselines.sh 和 bash scripts/run_ablations.sh。三者均支持 --domain、--seed、--dry-run 和最后的 --set。默认矩阵遍历三域、三个种子。每一个训练变体都会启动独立训练。查看日志用 tensorboard --logdir paper/logs。

## 配置与宏动作来源

默认 D 从空记忆库开始。执行角色与提示词固定，路由头和停机头学习如何选择动作。候选是从真实训练树中挖出的长度 2 或 3 的连续片段。普通配置中的 `workflow` 供固定流程等基线使用，不会注册到 D。

只有 `--variant manual` 读取 [人工白名单](configs/ablations/manual.yaml)。序列必须在实际轨迹中出现并通过合法性与成本检查。该对照用发现时的题目和前态建库，不做配对收益验证。默认 D 在全错题上验证通过后才入库。入库记录在 `logs/领域/变体/种子/macros.jsonl`，含角色序列、触发条件和角色提示组成的描述、证据题 ID、一道示例题及统计量。完整题面与前态在检查点的 `memory.items[宏ID].raw` 中。日志包含训练数据，注意访问权限。

[矩阵配置](configs/experiments/matrix.yaml) 列出训练与部署变体。`multi`、`shared`、`independent`、`shuffle`、`delete`、`both`、`weak`、`noise`、`atomic`、`no_recall` 默认读取同一 D 检查点，仅用于评测。可单独用 `--variant heldout` 训练独立验证集对照。通过 `python scripts/static_check.py` 检查配置与矩阵引用。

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
