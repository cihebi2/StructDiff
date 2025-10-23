#!/bin/bash
# 启动脚本：stage1_systematic_optimization_08
# 生成时间：2025-08-15 18:00:03

export CUDA_VISIBLE_DEVICES=4,5
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

echo "Starting experiment: stage1_systematic_optimization_08"
echo "GPU assignment: [4, 5]"
echo "Config: start_stage1_systematic_optimization_08.yaml"

python scripts/train_separated.py \
    --config configs/systematic/stage1_systematic_optimization_08.yaml \
    --gpu 4 \
    --output-dir ./outputs/stage1_systematic_optimization_08 \
    2>&1 | tee logs/stage1_systematic_optimization_08.log

echo "Experiment completed: stage1_systematic_optimization_08"
