# 项目文件树

源码归档不含缓存、密钥、运行输出和归档自身。

~~~text
TreeMem-GRPO/
├── checkpoints/
├── configs/
│   ├── ablations/
│   │   ├── A.yaml
│   │   ├── B.yaml
│   │   ├── C.yaml
│   │   ├── D.yaml
│   │   ├── atomic.yaml
│   │   ├── both.yaml
│   │   ├── concat.yaml
│   │   ├── delete.yaml
│   │   ├── entropy.yaml
│   │   ├── fixed_stop.yaml
│   │   ├── fixed_width.yaml
│   │   ├── frequency.yaml
│   │   ├── full.yaml
│   │   ├── heldout.yaml
│   │   ├── leaf.yaml
│   │   ├── manual.yaml
│   │   ├── mean.yaml
│   │   ├── no_cost.yaml
│   │   ├── no_recall.yaml
│   │   ├── noise.yaml
│   │   ├── pilot.yaml
│   │   ├── repair.yaml
│   │   ├── seq.yaml
│   │   ├── shuffle.yaml
│   │   ├── structure.yaml
│   │   ├── task.yaml
│   │   └── weak.yaml
│   ├── baselines/
│   │   ├── aflow.yaml
│   │   ├── fixed.yaml
│   │   ├── flat.yaml
│   │   ├── flowevo.yaml
│   │   ├── forest.yaml
│   │   ├── magicore.yaml
│   │   ├── majority.yaml
│   │   ├── mapcoder.yaml
│   │   ├── prompted.yaml
│   │   ├── puppeteer.yaml
│   │   ├── react.yaml
│   │   ├── single.yaml
│   │   └── stateflow.yaml
│   ├── domains/
│   │   ├── alfworld.yaml
│   │   ├── code.yaml
│   │   └── math.yaml
│   ├── experiments/
│   │   └── matrix.yaml
│   ├── inference/
│   │   ├── default.yaml
│   │   ├── independent.yaml
│   │   ├── multi.yaml
│   │   └── shared.yaml
│   ├── models/
│   │   └── default.yaml
│   ├── training/
│   │   └── default.yaml
│   ├── accelerate.yaml
│   └── default.yaml
├── data/
├── docs/
│   ├── algorithm_mapping.md
│   ├── baseline_adaptations.md
│   ├── design_decisions.md
│   ├── experiment_protocol.md
│   ├── file_tree.md
│   ├── implementation_checklist.md
│   ├── prompt_hashes.json
│   └── server_deployment.md
├── experiments/
│   ├── __init__.py
│   ├── analyze_results.py
│   ├── audit_memory.py
│   ├── download.py
│   ├── evaluate.py
│   ├── generate_figures.py
│   ├── prepare.py
│   ├── prepare_modelscope.py
│   ├── run_matrix.py
│   ├── train.py
│   └── validate_memory.py
├── logs/
├── outputs/
├── results/
├── scripts/
│   ├── common.sh
│   ├── download_models.sh
│   ├── evaluate.sh
│   ├── generate_paper_results.sh
│   ├── install.sh
│   ├── math_formal.sh
│   ├── math_pilot_conda.sh
│   ├── math_pilot_venv.sh
│   ├── prepare_data.sh
│   ├── resume_training.sh
│   ├── run_ablations.sh
│   ├── run_all_experiments.sh
│   ├── run_baselines.sh
│   ├── run_main_experiments.sh
│   ├── serve_vllm.sh
│   ├── setup_server.sh
│   ├── smoke.sh
│   ├── static_check.py
│   ├── submit.sh
│   └── train.sh
├── tests/
│   ├── linux_math_check.py
│   ├── test_configs.py
│   ├── test_credit.py
│   ├── test_failure_pool.py
│   ├── test_integration.py
│   ├── test_memory.py
│   ├── test_modelscope_labels.py
│   ├── test_policy.py
│   ├── test_protocol.py
│   ├── test_server.py
│   └── test_training_progress.py
├── treemem/
│   ├── agents/
│   │   ├── prompts/
│   │   │   ├── alfworld_Agg.txt
│   │   │   ├── alfworld_C.txt
│   │   │   ├── alfworld_N.txt
│   │   │   ├── alfworld_P.txt
│   │   │   ├── alfworld_R.txt
│   │   │   ├── alfworld_V.txt
│   │   │   ├── code_Agg.txt
│   │   │   ├── code_C.txt
│   │   │   ├── code_N.txt
│   │   │   ├── code_P.txt
│   │   │   ├── code_R.txt
│   │   │   ├── code_V.txt
│   │   │   ├── math_Agg.txt
│   │   │   ├── math_C.txt
│   │   │   ├── math_N.txt
│   │   │   ├── math_P.txt
│   │   │   ├── math_R.txt
│   │   │   └── math_V.txt
│   │   ├── __init__.py
│   │   └── registry.py
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── audit.py
│   │   └── report.py
│   ├── baselines/
│   │   ├── __init__.py
│   │   ├── prm.py
│   │   └── systems.py
│   ├── datasets/
│   │   ├── __init__.py
│   │   └── splits.py
│   ├── environments/
│   │   ├── __init__.py
│   │   ├── alf_worker.py
│   │   ├── alfworld.py
│   │   └── state.py
│   ├── evaluators/
│   │   ├── __init__.py
│   │   └── judge.py
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── evaluate.py
│   │   └── search.py
│   ├── memory/
│   │   ├── __init__.py
│   │   ├── failures.py
│   │   ├── library.py
│   │   └── validation.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── frozen.py
│   ├── router/
│   │   ├── __init__.py
│   │   └── policy.py
│   ├── tools/
│   │   ├── Dockerfile
│   │   ├── __init__.py
│   │   ├── sandbox.py
│   │   └── worker.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── checkpoint.py
│   │   ├── loss.py
│   │   ├── progress.py
│   │   └── trainer.py
│   ├── tree/
│   │   ├── __init__.py
│   │   ├── credit.py
│   │   └── explore.py
│   ├── __init__.py
│   ├── config.py
│   └── runtime.py
├── .env.example
├── .gitignore
├── Makefile
├── README.md
├── environment.yml
├── pyproject.toml
└── requirements.txt
~~~
