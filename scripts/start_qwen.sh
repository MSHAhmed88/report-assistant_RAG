#!/usr/bin/env bash
# Starts the Qwen server on port 8081. Local AI Studio uses the same server, so start only one.
#
#   -hf            the model; for one that isn't Qwen3.5, also check NO_THINKING in shared/llm_client.py
#   --offline      use the downloaded model; never contact the internet
#   -c 2048        context window in tokens; keep the same as CONTEXT in rag/answer.py
#   -t 3           threads; WSL is given 3 processors, and more threads than that slows it down
#   -np 1          one conversation at a time
#   --cache-ram 0  the default may keep up to 8 GB of old prompts in RAM; this PC has 8 GB in total
#   --no-repack    use the model file directly instead of building a second, CPU-friendly copy in RAM
#   -ub 128        read prompts in chunks of 128 tokens; needs a smaller working buffer than 512
#   --cors-origins localhost   stop other websites open in your browser from talking to Qwen
#   --reasoning off            answer directly, without a hidden "thinking" stage
set -euo pipefail

available=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
if (( available < 2300 )); then
    echo "Warning: ${available} MB of memory is free and Qwen wants about 2300 MB."
    echo "It may be very slow. Closing other programs in Ubuntu will help."
fi

exec "$HOME/llama.cpp/build/bin/llama-server" \
    --offline --no-mmproj -hf "unsloth/Qwen3.5-2B-GGUF:Q4_K_M" \
    --host 127.0.0.1 --port 8081 \
    -c 2048 -t 3 -np 1 --cache-ram 0 --no-repack -ub 128 \
    --cors-origins localhost --reasoning off
