# TreeMem MATH 快速预实验 V3

在 AutoDL 的 base 环境中从解压目录运行。模型与数据沿用 /root/autodl-tmp/treemem-math。无需联网。先用 bash scripts/quick_tmux.sh probe 诊断，再用 bash scripts/quick_tmux.sh train 训练。两者共用 treemem-v3 会话，不能同时启动。运行期间按 Ctrl+B 再按 D 分离。日志追加到 /root/autodl-tmp/quick_v3_probe.log 和 quick_v3_train.log。

启用 model.template=math-v3 的单卡本地 HF 生成路径，每个角色动作首次最多输出 1536 个 Token。只有达到上限且未遇到 EOS，同时检测到未完成的结构时才尝试一次续写。续写直接复用完整前缀 Token ID，最多再生成 1536 个 Token。每次实际生成计一次模型调用和一次路径成本，续写不产生额外路由决策。输入按每次完整前缀分别计费。Usage 中的 continuation_input_tokens 和 continuation_output_tokens 已包含在总量里，不应重复相加。调用、上下文、路径或预留预算不足时跳过续写，最终格式不合格则记为失败。聚合器仍使用原来的独立预留。

V3 使用单独的 quick-v3/seed42 输出目录。诊断最多生成 8 次，实际样本未必触发续写。训练每题调用上限 32，路径上限 8，Pilot 5 轮，D 10 轮。保留原来的 V、R 分工、最终判题和 seccomp 沙箱。仅用于流程验证。默认正式配置不自动启用 V3。
