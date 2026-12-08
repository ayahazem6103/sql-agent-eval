#!/bin/sh
set -eu

echo "Waiting for database..."

until python -c '
import os
import sys
from sqlalchemy import create_engine, text

host = os.getenv("PG_DB_HOST")
port = os.getenv("PG_DB_PORT", "5432")
name = os.getenv("PG_DB_NAME")
user = os.getenv("PG_DB_USER")
password = os.getenv("PG_DB_PASS")

if not all([host, name, user, password]):
    sys.exit(1)

url = f"postgresql+psycopg://{user}:{password}@{host}:{port}/{name}"
engine = create_engine(url, connect_args={"connect_timeout": 3})

try:
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
finally:
    engine.dispose()
' 2>/dev/null; do
    sleep 1
done

echo "Running migrations..."
alembic upgrade head

echo "Starting application..."
exec "$@"