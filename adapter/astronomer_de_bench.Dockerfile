FROM python:3.12-slim AS default

ENV AIRFLOW__CORE__LOAD_EXAMPLES=False \
    AIRFLOW__COSMOS__ENABLE_TELEMETRY=False \
    AIRFLOW__COSMOS__ENABLE_CACHE=0 \
    AIRFLOW__COSMOS__ENABLE_DAG_VERSIONING=False \
    DBT_SEND_ANONYMOUS_USAGE_STATS=False \
    DO_NOT_TRACK=1 \
    SCARF_NO_ANALYTICS=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl file git iproute2 jq procps psmisc ripgrep sqlite3 unzip \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir apache-airflow==3.0.3 \
    apache-airflow-providers-standard apache-airflow-providers-amazon \
    apache-airflow-providers-cncf-kubernetes apache-airflow-providers-common-sql \
    apache-airflow-providers-google apache-airflow-providers-http \
    apache-airflow-providers-postgres apache-airflow-providers-snowflake \
    --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.0.3/constraints-3.12.txt
RUN pip install --no-cache-dir uv \
    && uv pip install --system --no-cache pytest pytest-timeout 'duckdb>=1.1' 'dbt-duckdb>=1.8' \
        'dag-factory>=0.22' astronomer-cosmos==1.15.0 airflow-blueprint==0.4.0 modal==1.5.3 \
    && uv python install 3.11 \
    && airflow db migrate \
    && git config --system --add safe.directory /work \
    && printf '%s\n' 'if [ -n "${VIRTUAL_ENV:-}" ]; then export PATH="$VIRTUAL_ENV/bin:$PATH"; fi' > /etc/profile.d/de-bench-venv.sh

FROM default AS copperline-runtime

ARG TARGETARCH
RUN pip install --no-cache-dir apache-airflow==3.3.1 apache-airflow-providers-standard \
    --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.3.1/constraints-3.12.txt \
    && pip install --no-cache-dir astronomer-cosmos==1.14.0 duckdb==1.5.5 pyyaml \
    && uv venv --python 3.11 /opt/dbt-venv \
    && uv pip install -p /opt/dbt-venv/bin/python dbt-core==1.6.14 dbt-duckdb==1.6.2 duckdb==1.5.5 \
    && curl -fsSL --retry 3 "https://github.com/duckdb/duckdb/releases/download/v1.5.5/duckdb_cli-linux-${TARGETARCH}.zip" -o /tmp/duckdb.zip \
    && unzip /tmp/duckdb.zip -d /usr/local/bin \
    && rm /tmp/duckdb.zip \
    && airflow db migrate

FROM copperline-runtime AS copperline-data

ARG BAKE_SHA
WORKDIR /opt/gen
COPY tools/gen_copperline gen_copperline
COPY tools/gen_copperline_load_fixtures.py load_fixtures.py
COPY worlds/copperline/timeline.yaml worlds/copperline/planted.yaml ./
COPY worlds/copperline/workspace/fixtures fixtures
COPY worlds/copperline/workspace/dbt/copperline_analytics/dbt_project.yml worlds/copperline/workspace/dbt/copperline_analytics/packages.yml depsproj/

RUN mkdir /opt/copperline \
    && cd depsproj \
    && /opt/dbt-venv/bin/dbt deps --profiles-dir . \
    && mv dbt_packages /opt/copperline/dbt_packages
RUN python -m gen_copperline --timeline timeline.yaml --planted planted.yaml \
    --db /opt/copperline/copperline.duckdb --landing /opt/copperline/landing --profile full \
    && python load_fixtures.py --fixtures fixtures --db /opt/copperline/copperline.duckdb \
       --landing /opt/copperline/landing \
    && printf '%s\n' "$BAKE_SHA" > /opt/copperline/BAKE_SHA

FROM copperline-runtime AS copperline

COPY --from=copperline-data /opt/copperline /opt/copperline
