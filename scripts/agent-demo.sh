set -eu
cd "$(dirname "$0")/.."

case "${1:-up}" in
    up)
        docker compose --profile observability stop \
            app worker loki vector prometheus metrics-collector grafana tempo collector
        docker compose build app
        docker compose up -d --build --wait --wait-timeout 180 postgres rabbitmq mlflow
        docker compose build model-check
        docker compose up --no-build --no-deps --force-recreate \
            --exit-code-from model-check model-check
        docker compose up -d --no-build --wait --wait-timeout 180 \
            --scale worker=1 app worker
        docker compose stop mlflow minio mlflow-db
        docker compose --profile observability up -d \
            --wait --wait-timeout 180 loki vector metrics-collector prometheus grafana
        echo "Agent: http://localhost:8080/agent"
        echo "Grafana: http://localhost:3000"
        ;;
    grafana)
        docker compose --profile observability up -d --no-deps \
            --wait --wait-timeout 180 grafana
        echo "Grafana: http://localhost:3000"
        ;;
    status)
        docker compose --profile observability ps -a
        docker stats --no-stream
        ;;
    *)
        echo "Usage: sh scripts/agent-demo.sh {up|grafana|status}" >&2
        exit 2
        ;;
esac
