#!/bin/bash
# 启动脚本：stage1_systematic_optimization_10
# 生成时间：2025-08-15 18:00:03

export CUDA_VISIBLE_DEVICES=1,3
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

echo "Starting experiment: stage1_systematic_optimization_10"
echo "GPU assignment: [1, 3]"
echo "Config: start_stage1_systematic_optimization_10.yaml"

python scripts/train_separated.py \
    --config configs/systematic/stage1_systematic_optimization_10.yaml \
    --gpu 1 \
    --output-dir ./outputs/stage1_systematic_optimization_10 \
    2>&1 | tee logs/stage1_systematic_optimization_10.log

echo "Experiment completed: stage1_systematic_optimization_10"
