#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")"
out=runs/experiment-0.2
if [[ ! -d "$out" && -d runs/experiment-1 ]]; then out=runs/experiment-1; fi
out=$(realpath "$out")
state=$(realpath runs/.worker-storage)
docker_config=$(realpath runs/pilot1-duckdb/control/docker-client)
unit=elt-eval-comparison-1320-v2
log="$out/control/manager.log"
exec_args=("$HOME/elt-venv/bin/python" -Bu "$PWD/comparison_queue.py" run)
if [[ "${1:-}" == verify ]]; then
    arm=$2
    case "$arm" in
        original) summary=native ;;
        pilot1|pilot2) summary=off ;;
        *) exit 2 ;;
    esac
    shift 2
    unit="elt-eval-comparison-1320-check-$arm"
    log="$out/validation/$arm-$(date -u +%H%M%S).log"
    exec_args=(/usr/bin/env ELT_COMPARE_ARM="$arm" ELT_EVAL_PROFILE=pilot1 ELT_EVAL_REPAIRS=native-repair-v2
        ELT_EVAL_SUMMARY="$summary" ELT_ENVIRONMENT_ROOT=/mydata/ELT-Environment
        ELT_EVAL_PYTHON="$HOME/elt-venv/bin/python" ELT_EVAL_TINKER_RENDERER=tml_v0
        /mydata/ELT-Environment/.venv/bin/python -Bu "$PWD/verify_queue_clients.py" "$@")
elif [[ "${1:-}" == wait ]]; then
    exec_args=("$HOME/elt-venv/bin/python" -Bu "$PWD/comparison_queue.py" wait)
elif [[ "${1:-}" != run ]]; then
    echo 'Use verify <arm> or wait or run' >&2
    exit 2
fi
touch "$log"
exec sudo -n systemd-run --unit="$unit" --collect --service-type=exec --slice=eltevalduckdb.slice \
    --uid="$(id -u)" --gid="$(id -g)" --property=SupplementaryGroups=docker \
    --property=UMask=0077 --property=WorkingDirectory="$PWD" \
    --property=StandardOutput="append:$log" --property=StandardError=inherit \
    --setenv=HOME="$HOME" --setenv=USER="$USER" --setenv=PATH="$HOME/elt-venv/bin:$PATH" \
    --setenv=DOCKER_CONFIG="$docker_config" --setenv=ELT_WORKER_SLICE=eltevalduckdb.slice \
    --setenv=TMPDIR="$state" --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=OPENBLAS_NUM_THREADS=1 \
    --setenv=PYTHONPATH="$PWD:/mydata/ELT-Environment/src" --setenv=ELT_QUEUE_PROFILE=pilot1 \
    --setenv=ELT_EVAL_WORKER_STORAGE="$state" "${exec_args[@]}"
