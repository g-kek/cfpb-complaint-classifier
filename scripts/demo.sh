set -eu
cd "$(dirname "$0")/.."

observers="loki vector tempo collector metrics-collector prometheus grafana"

case "${1:-up}" in
    up)
        replicas=${2:-1}
        case "$replicas" in 1|2) ;; *) echo "Use 1 or 2 workers" >&2; exit 2 ;; esac
        docker compose --profile observability stop app worker $observers
        docker compose up -d --build --wait --wait-timeout 180 postgres rabbitmq mlflow
        docker compose build model-check app
        docker compose up --no-build --no-deps --force-recreate \
            --exit-code-from model-check model-check
        docker compose up -d --no-build --wait --wait-timeout 180 \
            --scale "worker=$replicas" app worker
        docker compose stop mlflow
        docker compose --profile observability up -d --no-deps \
            --wait --wait-timeout 180 $observers
        docker compose --profile observability ps -a
        ;;
    scale)
        replicas=${2:-2}
        case "$replicas" in 1|2) ;; *) echo "Use 1 or 2 workers" >&2; exit 2 ;; esac
        docker compose up -d --wait --wait-timeout 180 mlflow
        docker compose up -d --no-deps --wait --wait-timeout 180 \
            --scale "worker=$replicas" worker
        docker compose stop mlflow
        ;;
    mlflow)
        docker compose up -d --wait --wait-timeout 180 mlflow
        ;;
    load)
        python3 - <<'PY'
import csv
from pathlib import Path

source = Path("docs/experiments/2026-10-21-final/input.csv")
with source.open(newline="", encoding="utf-8") as stream:
    rows = list(csv.DictReader(stream))
with Path("data/demo-6000.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=["text"])
    writer.writeheader()
    writer.writerows({"text": rows[i % len(rows)]["text"]} for i in range(6000))
PY
        docker compose --profile batch run --rm --name demo-source source \
            /app/data/demo-6000.csv --batch-id "defense-$(date +%s)"
        ;;
    *)
        echo "Usage: sh scripts/demo.sh {up [1|2]|scale [1|2]|mlflow|load}" >&2
        exit 2
        ;;
esac
