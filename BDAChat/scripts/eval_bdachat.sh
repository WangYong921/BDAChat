#!/usr/bin/env bash
set -euo pipefail
app="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$app${PYTHONPATH:+:$PYTHONPATH}"
if [ "$#" -lt 3 ]; then
  echo "Usage: bash eval_bdachat.sh olbda_qa MODEL_PATH EVAL_DIR [eval.py options]" >&2
  exit 2
fi
dataset=$1
model=$2
root=$3
shift 3
python "$app/videollava/eval/eval.py" --dataset_name "$dataset" \
    --model_path "$model" --local_data_dir "$root" --load_8bit \
    --prompt_strategy interleave --chronological_prefix "$@"
