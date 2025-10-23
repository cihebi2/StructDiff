#!/bin/bash
# 启动脚本：stage1_systematic_learning_rate_01
# 生成时间：2025-08-15 18:00:03

export CUDA_VISIBLE_DEVICES=2,3
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

echo "Starting experiment: stage1_systematic_learning_rate_01"
echo "GPU assignment: [2, 3]"
echo "Config: start_stage1_systematic_learning_rate_01.yaml"

python scripts/train_separated.py \
    --config configs/systematic/stage1_systematic_learning_rate_01.yaml \
    --gpu 2 \
    --output-dir ./outputs/stage1_systematic_learning_rate_01 \
    2>&1 | tee logs/stage1_systematic_learning_rate_01.log

echo "Experiment completed: stage1_systematic_learning_rate_01"
