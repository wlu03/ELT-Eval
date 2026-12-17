FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends bash git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    duckdb==1.4.3 dbt-duckdb==1.10.0 dbt-core==1.10.15 pandas==2.3.3 numpy==2.2.6 \
    PyYAML==6.0.3 tqdm==4.67.1 google-cloud-bigquery==3.38.0 regex==2025.11.3

WORKDIR /workspace
