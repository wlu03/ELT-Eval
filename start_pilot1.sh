#!/bin/bash
set -eu
umask 077
cd /mydata/ELT-Eval-pilot1
control=/mydata/ELT-Eval/runs/pilot1-duckdb/control
runstate=/mydata/ELT-Eval/runs/.worker-storage
test -d "$runstate"
test -f "$PWD"/queue_manager.py
exec sudo -n systemd-run --unit=elt-eval-pilot1 --collect --service-type=exec --slice=eltevalduckdb.slice --setenv=ELT_QUEUE_PROFILE=pilot1 --setenv=ELT_WORKER_SLICE=eltevalduckdb.slice \
    --uid="$(id -u)" --gid="$(id -g)" --property=SupplementaryGroups=docker \
    --property=UMask=0077 --property=WorkingDirectory="$PWD" \
    --property=StandardOutput="append:$control/manager.log" --property=StandardError=inherit \
    --setenv=HOME="$HOME" --setenv=USER="$USER" --setenv=PATH="$HOME/elt-venv/bin:$PATH" \
    --setenv=DOCKER_CONFIG="$control/docker-client" \
    --setenv=TMPDIR="$runstate" --setenv=PYTHONDONTWRITEBYTECODE=1 --setenv=OPENBLAS_NUM_THREADS=1 \
    --setenv=PYTHONPATH="$PWD:/mydata/ELT-Environment/src" \
    "$HOME"/elt-venv/bin/python -Bu "$PWD"/queue_manager.py
