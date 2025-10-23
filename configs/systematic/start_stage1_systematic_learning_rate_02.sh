#!/bin/bash
# 启动脚本：stage1_systematic_learning_rate_02
# 生成时间：2025-08-15 18:00:03

export CUDA_VISIBLE_DEVICES=4,5
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

echo "Starting experiment: stage1_systematic_learning_rate_02"
echo "GPU assignment: [4, 5]"
echo "Config: start_stage1_systematic_learning_rate_02.yaml"

python scripts/train_separated.py \
    --config configs/systematic/stage1_systematic_learning_rate_02.yaml \
    --gpu 4 \
    --output-dir ./outputs/stage1_systematic_learning_rate_02 \
    2>&1 | tee logs/stage1_systematic_learning_rate_02.log

echo "Experiment completed: stage1_systematic_learning_rate_02"
