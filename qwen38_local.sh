#!/usr/bin/env bash
# Run in scene-gen. Start one server per GPU with CUDA_VISIBLE_DEVICES=0 ./qwen38_local.sh serve
# ./qwen38_local.sh thinking --input images --output outputs/on --parallel 8
# ./qwen38_local.sh no-thinking --input images --output outputs/off --parallel 8
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
model=Qwen/Qwen3.8-27B
port=${PORT:-8000}
case "${1:-}" in
  serve)
    shift
    exec vllm serve "$model" --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --host 127.0.0.1 --port "$port" --dtype bfloat16 \
      --max-model-len 40960 --max-num-seqs 8 --reasoning-parser qwen3 --enforce-eager "$@" ;;
  thinking) flag=--vllm-thinking ;;
  no-thinking) flag=--no-vllm-thinking ;;
  *) echo "Usage: $0 serve|thinking|no-thinking [options]" >&2; exit 2 ;;
esac
shift
exec python batch_generate_scene.py --backend vllm --model "$model" \
  --vllm-url "http://127.0.0.1:$port/v1" "$flag" "$@"
