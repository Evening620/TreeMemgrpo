#!/usr/bin/env bash
# AutoDL single GPU. Run "bash autodl.sh help" for the stages.
set -eo pipefail
cd "$(dirname "$0")"
umask 077
die() { echo "[失败] $*" >&2; exit 1; }
usage() {
    cat <<'HELP'
bash autodl.sh [tmux] setup       配置 base 下的项目依赖、下载、自检，不训练
bash autodl.sh [tmux] start       setup 成功后启动 math discover
bash autodl.sh [tmux] env         仅安装/复用项目依赖并检查 GPU 与 seccomp
bash autodl.sh [tmux] models      仅准备三个模型，默认 ModelScope
bash autodl.sh [tmux] data        仅准备 MATH 数据
bash autodl.sh [tmux] check       离线自检、三模型短生成、500 题计划
bash autodl.sh [tmux] check20     8/8/4 小实验，独立目录
bash autodl.sh [tmux] discover    250 题结构发现，重跑续训
bash autodl.sh [tmux] validate|memory|tree|all
bash autodl.sh [tmux] code-setup  可选，Docker 自检并准备编程数据
bash autodl.sh [tmux] code-discover|code-check20|code-validate|code-memory|code-tree|code-all
HELP
}
case "${1:-help}" in help|-h|--help) usage; exit 0;; esac
detached=0
if [[ "$1" == tmux ]]; then detached=1; shift; fi
[[ $# == 1 ]] || { usage; exit 2; }
action=$1
domain=math
stage=$action
case "$action" in
    code-*) domain=code; stage=${action#code-} ;;
esac
case "$stage" in
    setup|check20|discover|validate|memory|tree|all) ;;
    start|env|models|data|check) [[ "$domain" == math ]] || die "无此阶段 $action" ;;
    *) usage; exit 2 ;;
esac
[[ "$(uname -s)" == Linux ]] || die "请在 AutoDL Linux 服务器执行"
log="${domain}_${stage}.log"
session="${domain}_${stage}"
if ((detached)); then
    command -v tmux >/dev/null || die "缺少 tmux，可在 Ubuntu 执行 apt-get update && apt-get install -y tmux"
    if tmux has-session -t "=$session" 2>/dev/null; then
        die "$session 已存在，请执行 tmux attach -t $session"
    fi
    # Pass overrides explicitly, even if a previous tmux server has a stale environment.
    tmux new-session -d -s "$session" -c "$PWD" \
        -e "PILOT_CONDA=${PILOT_CONDA:-/root/miniconda3}" \
        -e "TREEMEM_FORMAL_DIR=${TREEMEM_FORMAL_DIR:-/root/autodl-tmp/treemem-math}" \
        -e "PILOT_INDEX=${PILOT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}" \
        -e "PILOT_SOURCE=${PILOT_SOURCE:-modelscope}" \
        -e "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" \
        -e "TREEMEM_PROGRESS_SECONDS=${TREEMEM_PROGRESS_SECONDS:-15}" \
        "bash ./autodl.sh $action"
    echo "tmux attach -t $session"
    echo "tail -F $PWD/$log"
    exit 0
fi

source ./pilot_env.sh
set -u
mkdir -p "$ROOT" "$MODEL_DIR" "$DATA_DIR" "$HF_HOME" .autodl
command -v flock >/dev/null || die "缺少 flock，请安装 util-linux"
exec 9>"$ROOT/.pilot-run.lock"
flock -n 9 || die "另一项配置或训练正在使用 $ROOT，请先查看 tmux ls"
exec > >(tee -a "$log") 2>&1
trap 'rc=$?; echo "[$(date -Is)] $action 退出码=$rc"' EXIT
echo "[$(date -Is)] $action  项目=$PWD  模型=$MODEL_DIR  数据=$DATA_DIR"
py="$CONDA_PREFIX/bin/python"
[[ "$py" -ef "$(command -v python)" ]] || die "python 与 base 不匹配"

base_check() {
    df -h "$ROOT" "$PWD"
    "$py" -I - <<'PY'
import ctypes, sys, torch
print("base",sys.executable,sys.version.split()[0],"PyTorch",torch.__version__,"CUDA",torch.version.cuda)
if sys.version_info[:2] not in ((3,11),(3,12)):
    raise SystemExit("请使用 Python 3.11/3.12 镜像")
if torch.__version__.split("+")[0] not in ("2.7.1","2.8.0"):
    raise SystemExit("请使用预装 PyTorch 2.8.0 或 2.7.1 的镜像，本脚本不会替换 torch")
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("当前 GPU 不可用或不支持 BF16，请检查 nvidia-smi 和可见设备")
print("GPU",torch.cuda.get_device_name(0))
try:
    ctypes.CDLL("libseccomp.so.2")
except OSError:
    raise SystemExit("缺少 libseccomp2，Ubuntu 可执行 apt-get update && apt-get install -y libseccomp2")
PY
}

verify_env() {
    "$py" - <<'PY'
from pathlib import Path
import os, sys
import numpy, scipy, torch
from scipy.stats import t
from pilot.server import check_env, check_gpu, check_sandbox
for mod,ver in [(numpy,"1.26.4"),(scipy,"1.14.1")]:
    print(mod.__name__,mod.__version__,mod.__file__)
    if mod.__version__!=ver or not Path(mod.__file__).resolve().is_relative_to(Path(os.environ["PYTHONPATH"]).resolve()):
        raise SystemExit("未使用项目独立依赖")
if not Path(torch.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit("torch 未来自 base")
if not 1.81<t.ppf(.95,10)<1.82:
    raise SystemExit("SciPy 统计测试未通过")
print(check_env())
print(check_gpu())
print("数学沙箱",check_sandbox("math"))
PY
}

install_env() {
    base_check
    local fingerprint deps index
    fingerprint=$("$py" -I - <<'PY'
import hashlib,sys
from pathlib import Path
h=hashlib.sha256(str((sys.executable,sys.version)).encode())
for path in ("pilot/autodl-requirements.txt","autodl.sh","pilot_env.sh"):
    h.update(Path(path).read_bytes())
print(h.hexdigest()[:16])
PY
)
    if [[ -s "$PILOT_DEPS/ready" && "$(cat "$PILOT_DEPS/ready")" == "$fingerprint" ]]; then
        echo "复用已配置依赖"
        verify_env
        return
    fi
    deps=$(mktemp -d "$PWD/.autodl/deps.XXXXXXXX")
    index=${PILOT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}
    # --target resolves dependencies independently. Do not let a transitive dependency pull torch.
    echo 'torch==0' > "$deps/no-torch.txt"
    local pip=("$py" -I -m pip --isolated install --no-cache-dir --disable-pip-version-check
               --index-url "$index" --timeout 120 --retries 3 --target "$deps/packages")
    "${pip[@]}" -r pilot/autodl-requirements.txt -c "$deps/no-torch.txt"
    "${pip[@]}" --no-deps accelerate==1.9.0
    # -I ignores PYTHONPATH. Give only the judge a private site-packages directory.
    "$py" -I -m venv --without-pip "$deps/judge"
    "$deps/judge/bin/python" -I - "$deps/packages" <<'PY'
import sys,sysconfig
from pathlib import Path
site=Path(sysconfig.get_path("purelib"))
(site/"pilot.pth").write_text(sys.argv[1]+"\n")
PY
    (
        export PYTHONPATH="$deps/packages" TREEMEM_SECCOMP_PYTHON="$deps/judge/bin/python"
        verify_env
    )
    "$py" -I -m pip freeze --path "$deps/packages" > "$deps/installed.txt"
    echo "$fingerprint" > "$deps/ready"
    ln -s "$(basename "$deps")" "$deps.link"
    mv -Tf "$deps.link" "$PILOT_DEPS"
    echo "依赖安装完成 $PILOT_DEPS/installed.txt"
}

require_env() {
    [[ -f "$PILOT_DEPS/ready" && -x "$TREEMEM_SECCOMP_PYTHON" ]] || die "先运行 bash autodl.sh setup"
}
prepare_models() {
    "$py" -m pilot.server models --source "${PILOT_SOURCE:-modelscope}"
}
offline_check() {
    "$py" -m pilot.server check "$domain" --load
    "$py" -m "$entry" --stage plan --offline
}
entry=pilot.run_math
[[ "$domain" == code ]] && entry=pilot.run_coding
case "$stage" in
    setup|start|env) install_env ;;
    *) require_env ;;
esac
case "$stage" in
    env) exit 0 ;;
    models) prepare_models; exit 0 ;;
    data) "$py" -m pilot.server data math; exit 0 ;;
    check) offline_check; exit 0 ;;
    setup|start)
        if [[ "$domain" == code ]]; then
            "$py" -c 'from pilot.server import check_sandbox; print(check_sandbox("code"))'
        fi
        prepare_models
        "$py" -m pilot.server data "$domain"
        offline_check
        if [[ "$stage" == setup ]]; then
            echo "配置完成，未启动训练。下一步 bash autodl.sh tmux ${action%setup}discover"
            exit 0
        fi
        stage=discover ;;
esac
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
if [[ "$action" != start ]]; then
    "$py" -m pilot.server check "$domain"
fi
if [[ "$stage" == check20 ]]; then
    "$py" -m "$entry" --offline --stage all --sizes 8 8 4 --out outputs/check20
else
    "$py" -m "$entry" --offline --stage "$stage"
fi
