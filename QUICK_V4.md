# MATH 快速预实验 V4

在解压后的项目根目录使用 bash scripts/quick_tmux_v4.sh probe 进行 8 次生成以内的格式与交接诊断。使用 train 启动 Pilot 和 D，使用 test 单独评测完整测试集。tmux 会话 treemem-v4，日志位于 /root/autodl-tmp/quick_v4_{probe,train,test}.log。输出和检查点在 treemem-math/quick-v4/seed42。V3 继续使用 scripts/quick_tmux.sh 和 quick-v3。请勿在同一 GPU 同时运行。

V4 是独立的训练变体。math-v4 开启分支内上一次失败的结构化反馈、同角色恢复和计算失败后的独立推导。V 仍负责数学核验，R 负责局部修正。没有新模型或隐式重试。保持 V3 的采样与续写预算。

仅在训练树叶子原始得分为正时计算辅助奖励。首次成功恢复最多 0.01，包括同角色恢复或 C 失败后 N 给出最终正确候选。首次 V 定位错误、R 修正后最终 V 通过且实际从错到对，分别对首次 V 和最终修正 R 所在边加 0.03 和 0.01。仅训练阶段用训练标签额外判定旧答案，不向角色传递标签。无效比较不加分。按后续分支均值回传至对应动作边，宏动作内部不重复创建策略决策。只有一个合法动作时，额外信用本身无法改变其概率。辅助奖励只进入策略优化，基础回报、记忆库筛选与配对判定及测试打分不加分。

rounds.jsonl 中 verify_opportunities 表示有候选答案且 V 合法的路由次数。eligible_stop_sum 与 verify_probability_sum 除以该次数得到条件平均概率。recovery_success_leaves 和 repair_success_leaves 分别统计获得恢复或数学修正奖励的正确叶子，可能重叠。trees.jsonl 的 issue_ 开头字段按角色分类统计失败。训练结果同时受反馈和奖励影响，单次比较无法分离因果效应。
