#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")"
out=$(realpath runs/experiment-0.3)
export PYTHONPATH="$PWD:/mydata/ELT-Environment/src" ELT_QUEUE_PROFILE=pilot1 OPENBLAS_NUM_THREADS=1
python="$HOME/elt-venv/bin/python"
test -e "$out/validation/kimi-128k/handoff/transfer.json"
state=$(realpath runs/.worker-storage)
exec sudo -n systemd-run --unit=elt-eval-03-primary --collect --service-type=exec \
    --slice=eltevalduckdb.slice --property=SupplementaryGroups=docker \
    --setenv=DOCKER_CONFIG="$(realpath runs/pilot1-duckdb/control/docker-client)" \
    --setenv=ELT_WORKER_SLICE=eltevalduckdb.slice --setenv=TMPDIR="$state" \
    --setenv=ELT_EVAL_WORKER_STORAGE="$state" \
    --uid="$(id -u)" --gid="$(id -g)" --property=UMask=0077 --property=WorkingDirectory="$PWD" \
    --property=StandardOutput="append:$out/control/run.log" --property=StandardError=inherit \
    --setenv=HOME="$HOME" --setenv=USER="$USER" --setenv=PATH="$HOME/elt-venv/bin:$PATH" \
    --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=OPENBLAS_NUM_THREADS=1 \
    --setenv=PYTHONPATH="$PYTHONPATH" --setenv=ELT_QUEUE_PROFILE=pilot1 \
    "$python" -Bu "$PWD/model_queue_transfer.py"
