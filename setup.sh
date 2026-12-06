#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
mkdir -p source

clone_source() {
    [ -d "source/$1/.git" ] || git clone --depth 1 --branch "$3" "$2" "source/$1"
}

clone_source "ELT-Bench" "https://github.com/uiuc-kang-lab/ELT-Bench.git" "elt_bench++"
clone_source "Spider2" "https://github.com/xlang-ai/Spider2.git" "main"
clone_source "DAComp" "https://github.com/ByteDance-Seed/DAComp.git" "main"
clone_source "data-eng-bench" "https://github.com/Snowflake-Labs/data-eng-bench.git" "master"
clone_source "ade-bench" "https://github.com/dbt-labs/ade-bench.git" "main"
clone_source "astronomer-de-bench" "https://github.com/astronomer/de-bench.git" "main"
clone_source "dec-bench" "https://github.com/514-labs/agent-evals.git" "main"
clone_source "DataClawEval" "https://github.com/Dicemy/DataClawEval.git" "master"
clone_source "BIRD-CRITIC-1" "https://github.com/bird-bench/BIRD-CRITIC-1.git" "main"
clone_source "pipelinebench" "https://github.com/joakimarvidsson/pipelinebench.git" "main"
clone_source "DataAgentBench" "https://github.com/ucbepic/DataAgentBench.git" "main"
clone_source "CoDA-Bench" "https://github.com/ruc-datalab/CoDA-Bench.git" "main"
clone_source "Spider2-V" "https://github.com/xlang-ai/Spider2-V.git" "main"
