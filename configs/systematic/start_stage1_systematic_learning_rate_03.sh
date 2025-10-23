#!/bin/bash
# 启动脚本：stage1_systematic_learning_rate_03
# 生成时间：2025-08-15 18:00:03

export CUDA_VISIBLE_DEVICES=0,2
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

echo "Starting experiment: stage1_systematic_learning_rate_03"
echo "GPU assignment: [0, 2]"
echo "Config: start_stage1_systematic_learning_rate_03.yaml"

python scripts/train_separated.py \
    --config configs/systematic/stage1_systematic_learning_rate_03.yaml \
    --gpu 0 \
    --output-dir ./outputs/stage1_systematic_learning_rate_03 \
    2>&1 | tee logs/stage1_systematic_learning_rate_03.log

echo "Experiment completed: stage1_systematic_learning_rate_03"
