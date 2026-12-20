# Linux 部署与恢复

## Conda 与无嵌套 Docker 的数学计算

Linux x86-64，Python 3.11 或 3.12。环境名由 `TREEMEM_ENV` 选择，默认 treemem。已有镜像中的 2.8.0 或 2.7.1 可保留，包括带 CUDA 后缀的版本。指定 `REQUIRE_PREINSTALLED_TORCH=1` 可禁止脚本新建主环境或在找不到 Torch 时下载。主环境其余依赖按 requirements.txt 安装，可能调整已有版本。建议在专用环境中执行。若使用新环境，environment.yml 只负责 Python 和 pip，完整安装用 `bash scripts/setup_server.sh env`。脚本记录 pip freeze 并运行 pip check。不同镜像的 GPU 和依赖组合仍需实测。

默认 `MATH_SANDBOX=seccomp`。先执行 [README 的 env 和 sandbox 步骤](../README.md)。无 GPU 的单独数学工具检查可在安装依赖后运行 `bash scripts/math_formal.sh sandbox`。缺少系统 libseccomp 时，安装脚本尝试安装 [conda-forge seccomp](https://anaconda.org/conda-forge/seccomp)。Linux 必须允许加载附加过滤器。若报 Permission denied 或 Operation not permitted，先确认提供方允许在容器内加载 seccomp 过滤器。若不允许，需要支持该能力的实例或可用的独立 Docker 执行环境。不要关闭过滤器或直接执行生成代码。

每次计算或判等启动单独的 Python 进程，清理环境变量，预加载 math、fractions、decimal、sympy 等模块，设置资源上限，装载系统调用白名单并检查拒绝文件和网络操作后才读取请求。未预载的模块和部分需要延迟读取文件的操作可能失败。默认限制为 4 秒 CPU、10 秒总时间、768 MiB 地址空间及 64 KiB 输出。[Linux 内核文档](https://docs.kernel.org/userspace-api/seccomp_filter.html) 说明了系统调用过滤的边界。建议用专用非特权账号、最小挂载及资源限制运行。若选择 Docker 后端，全程使用 `MATH_SANDBOX=docker`。

### pip 无法获取 setuptools

如果日志先出现 `Reusing torch`，然后在 `Installing build dependencies` 阶段报告 `setuptools>=69 (from versions: none)`，说明 pip 在当前索引下没找到可用的构建依赖。先在预装 Torch 的 Conda 环境中用另一可用索引重试。下例假设环境名为 base，设置仅对当前终端及其子进程生效。

~~~bash
conda activate base
export TREEMEM_ENV=base REQUIRE_PREINSTALLED_TORCH=1 MATH_SANDBOX=seccomp
export PIP_INDEX_URL=https://pypi.org/simple
bash scripts/math_formal.sh env && bash scripts/math_formal.sh sandbox
~~~

新版安装脚本先检查并补齐 setuptools 和 wheel，再安装 requirements.txt 中的依赖，并锁定已检测到的 Torch 版本。仅本地项目的可编辑安装使用 [pip 的 --no-build-isolation](https://pip.pypa.io/en/stable/reference/build-system/#disabling-build-isolation)。如果仍报 `from versions: none`，用 `python -m pip index versions setuptools -v` 查看索引访问、证书或代理错误。其余未安装的依赖仍需要可用的包源。

## AutoDL 通过 ModelScope 准备正式 MATH 输入

在已经装好依赖的 Conda 环境和项目根目录中执行。先用 `jobs -l` 确认旧的 prepare 任务，按实际作业号执行 `kill -TERM %编号`。换过终端时用 `ps -eo pid,ppid,pgid,args` 查找原脚本及 Python 下载子进程，确认归属后按 PID 停止。不要并行运行两种下载器。

~~~bash
conda activate base
export TREEMEM_ENV=base MATH_SANDBOX=seccomp
export TREEMEM_FORMAL_DIR=/root/autodl-tmp/treemem-math
nohup python -u -m experiments.prepare_modelscope > modelscope.log 2>&1 &
echo $! > modelscope.pid
tail -f modelscope.log
~~~

此入口直接使用 ModelScope 的公开接口，下载五个 Qwen 模型和 [AIME2025](https://www.modelscope.cn/datasets/opencompass/AIME2025)。MATH 改用 [OpenCompass 的 competition_math](https://www.modelscope.cn/datasets/opencompass/competition_math)，校验原始训练和测试题数为 7500、5000，按原工程规则提取答案、去重和划分。不同镜像的题面、标注和顺序可能不同，不应假设与其他来源的清单相同。数据记录文件摘要，模型 lock 的 sha 为文件哈希清单的摘要。中断后可重跑同一命令，服务器支持 Range 时续传。保留已有 manifest、input.jsonl 和模型锁，若希望所有输入都来自 ModelScope，可指定全新的实验目录。沿用之前的目录可复用已完成的准备阶段，不能续接 Hugging Face 未完成的分片。

若曾遇到 `invalid AIME label`，请更新 `experiments/prepare_modelscope.py`，保留原目录和下载缓存。先运行 `python -u -m experiments.prepare_modelscope --data-only`，看到 `Data ready` 后再运行上面的后台命令。首次失败留下的 `modelscope.jsonl.tmp` 会从头重写，完整写入后才替换为 `input.jsonl`。脚本将 AIME 整数后的度数符号规范化，在清单中用 `label_handling` 标记相关记录。MATH 另兼容末尾无花括号的单数字答案。训练集 number_theory 的 7115 和 7117 原答案框为空，两题原解均证明素数个数为零。仅在路径和原始 JSON 的 SHA-256 都匹配时将这两条标为零，其他未识别的空标签仍报错。

看到 `Inputs ready` 后，在同一组环境变量下执行 `bash scripts/math_formal.sh check`，成功后再运行 `bash scripts/math_formal.sh main`。用 `Ctrl+C` 可退出日志查看。上述变量需在新终端重新导出。

## 另有 Docker 时的三域部署

代码题使用独立 Docker daemon。建议使用专用无敏感挂载的执行主机。不要把宿主 Docker socket 提供给生成代码。ALFWorld 和 vLLM 各有独立 Conda 环境，分别由 ALF_ENV、VLLM_ENV 命名。以下命令还会安装可选的服务环境。

~~~bash
cp .env.example .env
INSTALL_ALF=1 INSTALL_VLLM=1 bash scripts/setup_server.sh docker
bash scripts/download_models.sh
bash scripts/prepare_data.sh math code alfworld
conda activate "${TREEMEM_ENV:-treemem}"
python scripts/static_check.py
python -m pytest -q
TREEMEM_ALF=1 TREEMEM_DOCKER=1 bash scripts/smoke.sh
~~~

.env 使用每行 KEY=value，不含引号、变量展开及行末注释。现有进程环境优先。仅做数学和代码时可在安装前设置 INSTALL_ALF=0。安装脚本记录依赖快照。下载脚本按已解析 SHA 保存五种模型，包含弱化角色与数学专用 PRM。保留 MODEL_DIR/lock.json、原目录、数据清单、日志和检查点。API_KEY 仅由 HTTP 客户端读取，勿写入配置或命令。离线运行使用 --set model.offline=true，并保留完整模型目录。若只有服务端生成接口，状态和嵌入仍须本地部署。兼容服务需要与配置一致的聊天模板和 tokenizer，返回 usage 并支持 seed。

~~~bash
# 独立推理服务进程，AGENT_PATH 指向已下载的 SHA 目录
CUDA_VISIBLE_DEVICES=2,3 TENSOR_PARALLEL=2 GPU_MEMORY_UTILIZATION=0.85 \
  AGENT_PATH=/mnt/models/agent bash scripts/serve_vllm.sh
# 在另一终端使用两个采样进程
CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 bash scripts/train.sh code --set model.backend=vllm
CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 bash scripts/resume_training.sh code --set model.backend=vllm
bash scripts/evaluate.sh code --set model.backend=vllm
# 本机 HF 执行模型与状态模型分卡
CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=1 bash scripts/train.sh math --set model.device=cuda:0 model.agent_device=cuda:1
# 只由主进程更新两个头
NUM_GPUS=2 CUDA_VISIBLE_DEVICES=0,1 bash scripts/train.sh alfworld --set train.distributed=false
sbatch --array=0-8%2 --gpus=2 scripts/submit.sh
~~~

多 GPU 默认每进程一份冻结模型，一个 rank 处理一部分独立任务。全局 batch 乘 accumulate 需整除进程数。各进程从同一策略和记忆开始。分布式模式逐参数归约梯度，集中模式汇总树后广播参数。只有主进程做记忆注册、写日志和保存检查点。大树的对象通信、长时间配对验证和多进程显存须先在短配置验证。Slurm 数组按域和种子拆分，GPU 环境由调度器设置。

检查点路径为 CHECKPOINT_DIR/领域/变体/种子/latest.pt。每轮写同目录临时文件再原子替换。恢复校验模型版本、提示词、数据清单和完整训练配置，恢复两个头、优化器、调度器、缩放器、轮数、全局步、任务采样器、历史值、随机状态、全错题池及抽样进度和记忆。仅加载受信任的自有检查点。轮中中断会重做该轮，聚合前应检查中断轮是否有重复日志。矩阵作业按签名跳过完成项，单题评测按 ID 续写。不同配置使用独立实验目录。

### 数据契约

默认读取 [MATH 镜像](https://huggingface.co/datasets/Maxwell-Jia/MATH)、[AIME 2025](https://huggingface.co/datasets/opencompass/AIME2025)、[DeepCoder 数据卡](https://huggingface.co/datasets/agentica-org/DeepCoder-Preview-Dataset/blob/main/README.md) 和 [ALFWorld](https://github.com/alfworld/alfworld)。默认从 ALF_ENV 定位独立解释器，亦可显式设置 ALF_PYTHON。设置 OFFLINE=1 可跳过 ALF 下载。生成的游戏需带 solvable 标志，使用 [TextWorld 环境接口](https://github.com/alfworld/alfworld/blob/master/alfworld/agents/environment/alfred_tw_env.py) 的无随机改名包装器。准备后不要移动游戏文件。

也可以直接迁移 DATA_DIR 下准备好的各域目录。自备输入放到 DATA_DIR/领域/input.jsonl，每行对象包含 meta、task、judge。优先写 test 和 dev，再写 train。meta 必须含 source_split、subset、revision 和稳定来源索引。数学 task 含 q 和 public.aime，judge.answer 为去掉外框的答案。AIME 两份子集名用 AIME2025-I、AIME2025-II。代码 public 支持 starter、fn 和 examples，每例含 input、output。judge.hidden 必须非空，可用独立的 judge.oracle 提供 Python 参考程序。交互 task 仅需 game 绝对路径及 game_id，judge 为空对象。禁止将私有测试复制进 examples。

Docker 后端每次编译、计算、用例和符号判等均启动独立容器。无网络，无宿主卷，只读文件系统，限制权限、进程、CPU、内存、时间及回传字节。判题期待值只在宿主比较。默认函数题接受 JSON 参数列表、关键字字典或逐行 JSON，支持 Solution 方法。标准输出按空白分词比较。未实现竞赛特殊判题器、任意多解校验或各题自定义浮点容差。数据版本若需要这些规则，应先接入对应 checker。每例单容器的启动成本较高，需在服务器评估吞吐。

若使用服务别名，传入 --set model.backend=api model.api_tokenizer=/mnt/tokenizers/served model.api_revision=部署版本，另设 AGENT_MODEL_ID 为服务别名。状态编码器仍用真实本地模型。服务必须接受匹配的消息模板。模型批处理函数支持多请求，树内有数据依赖的调用逐步发出，vLLM 服务可合并不同采样进程的并发请求。

为便于追溯，logs/领域/变体/种子/pairs/轮次/ 保存配对前快照和接受或拒绝信息。此目录和检查点可能很大，应先检查磁盘容量与日志访问权限。
