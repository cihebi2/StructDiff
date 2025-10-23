#!/bin/bash
# 启动脚本：stage1_systematic_batch_size_06
# 生成时间：2025-08-15 18:00:03

export CUDA_VISIBLE_DEVICES=0,1
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

echo "Starting experiment: stage1_systematic_batch_size_06"
echo "GPU assignment: [0, 1]"
echo "Config: start_stage1_systematic_batch_size_06.yaml"

python scripts/train_separated.py \
    --config configs/systematic/stage1_systematic_batch_size_06.yaml \
    --gpu 0 \
    --output-dir ./outputs/stage1_systematic_batch_size_06 \
    2>&1 | tee logs/stage1_systematic_batch_size_06.log

echo "Experiment completed: stage1_systematic_batch_size_06"
