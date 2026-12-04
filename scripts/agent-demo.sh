set -eu
cd "$(dirname "$0")/.."

case "${1:-up}" in
    up|up-ops)
        mode=${1:-up}
        if [ "$mode" = up-ops ]; then
            export AGENT_APP_BIND=127.0.0.1
            export AGENT_OPS_URL=http://agent-ops:8002
            docker compose --profile agent-ops build agent-ops
        else
            export AGENT_OPS_URL=
        fi

        docker compose build app model-check
        docker compose --profile observability --profile agent-ops stop \
            app worker agent-ops loki vector prometheus metrics-collector grafana tempo collector
        docker compose up -d --wait --wait-timeout 180 postgres rabbitmq mlflow
        docker compose run --rm --no-deps model-check
        docker compose up -d --no-build --wait --wait-timeout 180 \
            --scale worker=1 app worker

        if [ "$mode" = up-ops ]; then
            docker compose --profile agent-ops up -d --no-build --wait \
                --wait-timeout 90 agent-ops
        else
            docker compose stop mlflow minio mlflow-db
        fi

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
        docker compose --profile observability --profile agent-ops ps -a
        docker stats --no-stream
        ;;
    *)
        echo "Usage: sh scripts/agent-demo.sh {up|up-ops|grafana|status}" >&2
        exit 2
        ;;
esac
