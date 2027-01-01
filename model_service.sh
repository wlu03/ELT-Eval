#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$(realpath "$0")")"
out=$(realpath runs/experiment-0.3)
export PYTHONPATH="$PWD:/mydata/ELT-Environment/src" ELT_QUEUE_PROFILE=pilot1 OPENBLAS_NUM_THREADS=1
python="$HOME/elt-venv/bin/python"
case "$1" in
    create|sync|verify) exec "$python" -Bu model_queue.py "$1" ;;
    watch)
        unit=elt-eval-03-mini-import
        args=(--property=Restart=on-failure --property=RestartSec=30) ;;
    run)
        if test -e "$out/control/pause"; then
            echo 'Staged only. Dispatch remains paused.' >&2
            exit 1
        fi
        unit=elt-eval-03-models
        state=$(realpath runs/.worker-storage)
        args=(--slice=eltevalduckdb.slice --property=SupplementaryGroups=docker
            --setenv=DOCKER_CONFIG="$(realpath runs/pilot1-duckdb/control/docker-client)"
            --setenv=ELT_WORKER_SLICE=eltevalduckdb.slice --setenv=TMPDIR="$state"
            --setenv=ELT_EVAL_WORKER_STORAGE="$state") ;;
    *) exit 2 ;;
esac
exec sudo -n systemd-run --unit="$unit" --collect --service-type=exec "${args[@]}" \
    --uid="$(id -u)" --gid="$(id -g)" --property=UMask=0077 --property=WorkingDirectory="$PWD" \
    --property=StandardOutput="append:$out/control/$1.log" --property=StandardError=inherit \
    --setenv=HOME="$HOME" --setenv=USER="$USER" --setenv=PATH="$HOME/elt-venv/bin:$PATH" \
    --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=OPENBLAS_NUM_THREADS=1 \
    --setenv=PYTHONPATH="$PYTHONPATH" --setenv=ELT_QUEUE_PROFILE=pilot1 \
    "$python" -Bu "$PWD/model_queue.py" "$1"
