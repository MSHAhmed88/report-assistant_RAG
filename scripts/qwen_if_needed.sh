# Starts Qwen if it isn't running, and stops it when the script that called this ends. Use it with: source
ready() { curl -sf http://127.0.0.1:8081/health > /dev/null; }

if ! ready; then
    bash scripts/start_qwen.sh > /tmp/report-assistant-qwen.log 2>&1 &
    qwen=$!
    trap 'kill "$qwen" 2> /dev/null; wait "$qwen" 2> /dev/null || true' EXIT
    echo "Starting Qwen..."
    for _ in $(seq 120); do
        ready && break
        kill -0 "$qwen" 2> /dev/null || { tail -5 /tmp/report-assistant-qwen.log; exit 1; }
        sleep 1
    done
    ready || { echo "Qwen took too long to start:"; tail -5 /tmp/report-assistant-qwen.log; exit 1; }
fi
