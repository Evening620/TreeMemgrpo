# TreeMem 小规模验证

先看成功轨迹里能否找到跨题复现的角色片段，再检查强制执行一段是否有益，最后分别测部署记忆和树训练。复用仓库的五个原子角色、合法动作、终局判题、两头路由器、Explorer 和 GRPO 损失。所有结果单独保存，原有训练脚本和检查点不变。

## 服务器检查和缺失项下载

进入解压后的项目根目录并激活 Python 环境。下面假设沿用 AutoDL 旧数据盘，换路径时修改第一行。先执行检查，模型和数据无缺失时可跳过下载。检查不会启动训练。

```bash
export ROOT=/root/autodl-tmp/treemem-math
export MODEL_DIR="$ROOT/models" DATA_DIR="$ROOT/data" HF_HOME="$ROOT/hf"
export MATH_SANDBOX=seccomp
nvidia-smi
df -h .
python -m pip check
python -m pilot.server check math
python -m pilot.server check code
```

缺依赖时，使用 Python 3.11/3.12 和项目兼容的 PyTorch 环境，执行 `python -m pip install -r requirements.txt`。默认检查模型文件、分片长度、抽样题目和标签，并实际调用所选沙箱。若服务器禁止 Docker，只能先验证数学。以下按需分别执行。

```bash
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
python -m pilot.server models --source modelscope
# 模型源备选
python -m pilot.server models --source hf
python -m pilot.server data math
python -m pilot.server data code
docker build -t treemem-sandbox:1 treemem/tools
python -m pilot.server check math --load
python -m pilot.server check code --load
```

模型下载复用通过检查的本地模型，并将新增版本合并到 MODEL_DIR/lock.json。数据下载使用仓库的完整预处理，数学走 ModelScope，编程走 Hugging Face。已有 manifest 时仅校验。如已有数据损坏，请改用新的 DATA_DIR 重建。不要并发运行两个下载命令。`--load` 在当前可见的 GPU 上同时加载三个模型、编码并生成最多 4 个 token，会占用显存，不执行训练。

## 从哪里开始

服务器压缩包解压后进入 `treemem-pilot`，使用完整仓库时进入项目根目录。用已有的 TreeMem Python 3.11/3.12 环境运行。新环境安装 `python -m pip install -r requirements.txt`。默认单进程、本地 Hugging Face、BF16。模型沿用正式数学实验的 Qwen3-4B-Instruct-2507、Qwen3-4B-Base 和 Qwen3-Embedding-0.6B。可以用 `AGENT_MODEL_ID`、`ROUTER_MODEL_ID`、`EMBEDDING_MODEL_ID` 改成模型目录或模型 ID。

已有服务器数据时，`DATA_DIR` 指向包含 `math/manifest.json` 或 `code/manifest.json` 的上级目录，`MODEL_DIR` 指向有 `lock.json` 的目录。以下示例沿用 V4 服务器目录，按实际位置修改。没有预下载模型时去掉 `--offline`。

```bash
export DATA_DIR=/root/autodl-tmp/treemem-math/data
export MODEL_DIR=/root/autodl-tmp/treemem-math/models
export MATH_SANDBOX=seccomp
python -m pilot.run_math --stage plan
python -m pilot.run_math --stage discover --offline
```

没有数学 manifest 时，可在独立数据目录执行 `python -m experiments.prepare math` 走原仓库准备流程，或直接用下方的训练 JSONL 跳过全量数据准备。数学默认使用 Linux seccomp，需 libseccomp 和 pyseccomp。编程使用仓库 Docker 判题，数学也可设 `MATH_SANDBOX=docker`。编程题可用已有 DeepCoder-Preview 划分，或在独立数据目录运行仓库的准备命令。已有镜像和数据可跳过构建与准备。

```bash
docker build -t treemem-sandbox:1 treemem/tools
export DATA_DIR="$PWD/data"
python -m experiments.prepare code
python -m pilot.run_coding --stage plan
python -m pilot.run_coding --stage discover --offline
```

也可以给任一阶段追加 `--input 文件.jsonl`，直接用本地训练题，无需 manifest。每行一题，缺省 split 视为 train，只读 train，按规范化题面去重。只提供允许用于训练的数据，脚本无法识别自行混入的未标记测试题。以下两行分别属于两个文件。

```jsonl
{"problem":"Compute 1+1.","answer":"2"}
{"problem":"Read an integer and print its square.","tests":[{"input":"3\n","output":"9\n"}]}
```

数学也可提供带 boxed 答案的 `solution`。编程的 `tests` 是隐藏用例，函数题另加 `fn` 和可选 `starter_code`。公开样例用 `public_tests`，格式同 tests。可选 `oracle` 是仅在 Docker 中校验 V 自拟用例的参考 Python 程序。没有参考程序时自拟用例不会加入可信测试。隐藏用例不进入提示或记忆。默认数学准确率和编程最终一次提交通过所有隐藏用例的 Pass@1 均按题统计。

## 分步运行

每领域默认 500 道不同题，种子 42。已有仓库数据从 train、validation、dev 分别抽 250、100、150 题，不动官方 test、AIME 和 audit。自带 JSONL 先打乱再互斥切分。500 是题数，同题会有多条路径和多个对照。首次建议用独立目录试 20 题，验证样本过少时允许空库。

```bash
python -m pilot.run_math --stage all --sizes 8 8 4 --out outputs/check20 --offline
python -m pilot.run_coding --stage all --sizes 8 8 4 --out outputs/check20 --offline
```

小实验可以逐步运行，先看每一步的输出再决定是否继续。

```bash
python -m pilot.run_math --stage validate --offline
python -m pilot.run_math --stage memory --offline
python -m pilot.run_math --stage tree --offline
```

数学用 `python -m pilot.run_math --stage 阶段名`，编程换成 `python -m pilot.run_coding`。沿用相同的模型、数据、参数和离线选项。省略阶段默认只做 discover。

| 阶段 | 新做的工作 | 先看什么 |
|---|---|---|
| plan | 检查题量、去重、固定题号，不加载模型 | plan.json |
| discover | 无库 Flat-GRPO 训练一遍，提取同一路径连续 2 或 3 个成功调用 | discovery.json 中 tasks、success_tasks、entry |
| validate | 在独立题上比较执行候选和自由路由 | memory.json 中 n、mean、lcb、wins、losses、reason |
| memory | 同一个冻结 Flat 路由头，测试无库、高频库、验证库和删一条结构 | summary.json 中 verified_minus_flat、verified_minus_deleted |
| tree | 跳过记忆验证，独立训练无库 EAH-Tree-GRPO，与 Flat 比较 | train_tree_minus_flat、tree_minus_flat |
| all | 完成以上两条对照 | summary.json |

阶段自动补齐前置步骤。结果放在 `outputs/pilot/{math,code}/42/`。训练每批保存，验证和评测逐题保存，重跑原命令续接。一个目录同时只运行一个进程。题号和协议会校验，换模型、参数、数据或代码版本时请换 `--out`。离线流程测试用 `python -m pytest -q pilot`，其中 agent 与工具返回为模拟值。

## 怎么判断

1. **是否出现可复用的结构**。一个条目是可观察的入口条件加有序角色序列，例如 `math:PN@START`。条件包括末角色、是否有答案、错误和计算请求。相同题的多次出现只贡献一个成功题号。默认在至少 3 道成功题上出现，按成功题数、平均入口优势排序，最多验证 3 条。所有候选均可在 discovery.json 查看。高频只能说明复现。沿用原接口，数学有明确错误时可出现 R→V，编程 R 后会自动跑可信测试，当前合法性规则不注册编程 R→V。
2. **单条是否有收益**。每条候选每道验证题只取首个合法快照。自由路径原样复用，另一边从该快照执行整段再交还同一贪心路由器。两边的剩余预算一致，按题号、位置和角色配对采样。同一条路径上宏动作中断也计入结果。回报为 `正确 × (1 − 0.15 × 实际调用次数 / 5)`。至少 8 道适用题，平均片段成本不超过 3，无预算溢出，至少一次完整执行后有正收益，且按候选数做 Bonferroni 校正的单侧 t 下界大于 0 才入库。回报可能只因正确答案更便宜而提高，另看挽回和损失题数。
3. **启用库是否对整题有帮助**。Bank 按整条结构增加、按入口和剩余预算查询、按结构 ID 删除。每题首次匹配就执行一条，之后自由路由。高频库按发现排序，验证库按下界排序，删库对照移除验证排名第一条，只有一条时直接复用无库结果。看留出集全部题的 score.delta、ci95、wins、losses、hit_rate、completed 和实际 tokens。若 fixed_prefix 为 true，所有题都从同一个宏动作开始，只支持对这个固定前缀作判断。空库或未命中不能证明记忆无用。此处测冻结策略加结构复用，尚未引入双路检索、记忆联合训练或多路径推理。
4. **树训练是否降低实际 token**。两组相同初值、题序和更新计划，默认每 5 题一批、每批 2 步优化，路径深度 5，每题上限 20 次生成。Flat 最多 4 条独立路径，树按熵分支，实际叶数可不同。数学用 math-v2，避免 V4 独有的恢复奖励和续写。编程去掉整段 Markdown 围栏和进入路由提示的 Docker 计时。训练看 train_tree_minus_flat.token_saving_fraction，正数代表节省，同时检查 leaves、tokens_per_leaf、any_correct_rate。留出集再看 tree_minus_flat.score 和 tokens，区分训练成本和部署成本。shared_agent_tokens 只估计同一批叶路径不共享前缀时会多生成和读取的 agent token，不能代替实测 Flat 对照。

tokens 计入模型实际输入、输出和路由状态编码。动作嵌入预热见 protocol.json，配对验证单列在 validation.tokens，工具调用只记次数。所有 `X_minus_Y` 的 delta 为逐题 X 减 Y 的均值，分数范围 0 到 1。ci95 使用 2,000 次按题配对 bootstrap。单种子结果仅用于筛查，训练过程中的题存在先后依赖，训练成本区间仅作描述。区间跨零、覆盖率低或正确率下降时不宜声称稳定增益。
