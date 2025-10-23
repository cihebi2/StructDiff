#!/bin/bash
# 批量启动所有系统化实验
# 生成时间：2025-08-15 18:00:03

echo "Starting 12 systematic experiments..."

# 创建日志目录
mkdir -p logs

# 并行启动所有实验
bash configs/systematic/start_stage1_systematic_learning_rate_00.sh &
bash configs/systematic/start_stage1_systematic_learning_rate_01.sh &
bash configs/systematic/start_stage1_systematic_learning_rate_02.sh &
bash configs/systematic/start_stage1_systematic_learning_rate_03.sh &
bash configs/systematic/start_stage1_systematic_batch_size_04.sh &
bash configs/systematic/start_stage1_systematic_batch_size_05.sh &
bash configs/systematic/start_stage1_systematic_batch_size_06.sh &
bash configs/systematic/start_stage1_systematic_batch_size_07.sh &
bash configs/systematic/start_stage1_systematic_optimization_08.sh &
bash configs/systematic/start_stage1_systematic_optimization_09.sh &
bash configs/systematic/start_stage1_systematic_optimization_10.sh &
bash configs/systematic/start_stage1_systematic_optimization_11.sh &

# 等待所有后台任务完成
wait

echo "All experiments completed!"

# 运行批量评估
python scripts/batch_evaluate_experiments.py \
    --experiments-dir ./outputs \
    --output ./systematic_evaluation_results

echo "Evaluation completed!"
