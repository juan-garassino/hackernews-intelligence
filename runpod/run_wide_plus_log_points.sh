#!/usr/bin/env bash
# HackerNews fine-tuning rung: two-tower network (fine-tuned DistilBERT title + feature tower), data/wide.parquet.
set -euo pipefail
cd "$(dirname "$0")"
PIPS="keras-hub==0.33.0 keras==3.15.1 pandas pyarrow"
# ship the current code (pods unpack code/bundle.tgz): never a stale copy
tar czf /tmp/bundle.tgz --exclude=__pycache__ -C .. hnintel
gcloud storage cp /tmp/bundle.tgz gs://garassino-ml-artifacts/project-mvps/code/bundle.tgz >/dev/null 2>&1
rm -f /tmp/bundle.tgz
out=$(uv run --frozen launch.py start --job hnintel.gpu_wide --image pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime \
  --env KERAS_BACKEND=torch EPOCHS=2 TARGET=log_points \
  --data hn_wide_plus.tar --pip "$PIPS" --budget 2400 --disk 40 --gpu "NVIDIA GeForce RTX 4090" 2>/dev/null | tail -1)
echo "$out" | tee -a pods.log runs_next.log
pod=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['pod'])")
run=$(echo "$out" | python3 -c "import json,sys;print(json.load(sys.stdin)['run'])")
nohup uv run --frozen launch.py watch "$pod" --run "$run" --deadline 35 > "watch-$run.log" 2>&1 &
