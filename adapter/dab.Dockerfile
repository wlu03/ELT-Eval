FROM python:3.12-slim

RUN pip install --no-cache-dir \
    pandas==2.3.0 pyarrow==22.0.0 duckdb==1.3.1 \
    psycopg2-binary==2.9.9 SQLAlchemy==2.0.41 pymongo==4.13.2 \
    PyYAML==6.0.2 python-dotenv==1.1.1

WORKDIR /workspace
