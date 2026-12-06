FROM postgres:14.12

RUN apt-get update \
    && apt-get install -y --no-install-recommends git postgis postgresql-14-postgis-3 python3 python3-venv \
    && python3 -m venv /opt/bird \
    && /opt/bird/bin/pip install --no-cache-dir psycopg2-binary==2.9.9 \
    && rm -rf /var/lib/apt/lists/*

COPY --chmod=755 init-databases_postgresql.sh /docker-entrypoint-initdb.d/
ENV PATH="/opt/bird/bin:$PATH"
