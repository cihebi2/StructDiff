#!/bin/bash
# Sequential Stage 1 Training Script for GPU 5
# Runs 12 experiments sequentially with automatic logging and monitoring

echo "==========================================="
echo "Sequential Stage 1 Training - 12 Experiments"
echo "GPU Assignment: GPU 5"
echo "Start Time: $(date)"
echo "==========================================="

# Set environment variables
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export OMP_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false

# GPU performance optimization
export CUDA_LAUNCH_BLOCKING=0
export CUDNN_BENCHMARK=1

# Create directories
mkdir -p logs/systematic_v2
mkdir -p outputs/systematic_v2

# Training log file
MASTER_LOG="logs/systematic_v2/master_training_$(date +%Y%m%d_%H%M%S).log"
SUMMARY_FILE="/home/qlyu/sequence/StructDiff-7.0.0/docs/第一阶段训练日志.md"

# Function to update summary document
update_summary() {
    local exp_name=$1
    local status=$2
    local loss=$3
    local duration=$4
    
    echo "" >> $SUMMARY_FILE
    echo "### $exp_name" >> $SUMMARY_FILE
    echo "- 状态: $status" >> $SUMMARY_FILE
    echo "- 最终损失: $loss" >> $SUMMARY_FILE
    echo "- 训练时长: $duration" >> $SUMMARY_FILE
    echo "- 完成时间: $(date)" >> $SUMMARY_FILE
}

# Initialize summary document
echo "" >> $SUMMARY_FILE
echo "## 系统化实验v2 - 12个配置批量训练" >> $SUMMARY_FILE
echo "开始时间: $(date)" >> $SUMMARY_FILE
echo "" >> $SUMMARY_FILE
echo "### 实验配置概览" >> $SUMMARY_FILE
echo "| 实验 | 重点参数 | 配置特点 |" >> $SUMMARY_FILE
echo "|------|----------|----------|" >> $SUMMARY_FILE
echo "| exp_01 | LR=1.5e-4 | 中间学习率测试 |" >> $SUMMARY_FILE
echo "| exp_02 | LR=2.5e-4 | 较高学习率测试 |" >> $SUMMARY_FILE
echo "| exp_03 | LR=3.5e-4 | 激进学习率测试 |" >> $SUMMARY_FILE
echo "| exp_04 | Batch=48 | 中等批大小 |" >> $SUMMARY_FILE
echo "| exp_05 | Batch=80 | 较大批大小 |" >> $SUMMARY_FILE
echo "| exp_06 | Batch=112 | 超大批大小 |" >> $SUMMARY_FILE
echo "| exp_07 | SGD+Momentum | 替代优化器 |" >> $SUMMARY_FILE
echo "| exp_08 | AdamW+AMSGrad | AMSGrad变体 |" >> $SUMMARY_FILE
echo "| exp_09 | RAdam | 修正Adam |" >> $SUMMARY_FILE
echo "| exp_10 | Dropout=0.05 | 低正则化 |" >> $SUMMARY_FILE
echo "| exp_11 | Dropout=0.2 | 高正则化 |" >> $SUMMARY_FILE
echo "| exp_12 | Warm Restarts | 余弦重启调度器 |" >> $SUMMARY_FILE
echo "" >> $SUMMARY_FILE
echo "## 训练进度" >> $SUMMARY_FILE

# Array of experiments
EXPERIMENTS=(
    "exp_01_lr_1.5e-4"
    "exp_02_lr_2.5e-4"
    "exp_03_lr_3.5e-4"
    "exp_04_batch_48"
    "exp_05_batch_80"
    "exp_06_batch_112"
    "exp_07_sgd_momentum"
    "exp_08_adamw_amsgrad"
    "exp_09_radam"
    "exp_10_dropout_0.05"
    "exp_11_dropout_0.2"
    "exp_12_warmup_restarts"
)

# Training function
run_experiment() {
    local exp_name=$1
    local exp_num=$2
    
    echo ""
    echo "==========================================="
    echo "Starting Experiment $exp_num/12: $exp_name"
    echo "Time: $(date)"
    echo "==========================================="
    
    # Record start time
    START_TIME=$(date +%s)
    
    # Update status
    echo "实验 $exp_num/12: $exp_name - 训练中..." >> $SUMMARY_FILE
    
    # Run training
    python scripts/train_separated.py \
        --config configs/systematic_v2/${exp_name}.yaml \
        --output-dir outputs/systematic_v2/${exp_name} \
        --stage1-epochs 100 \
        --stage 1 \
        --use-amp \
        --use-ema \
        2>&1 | tee logs/systematic_v2/${exp_name}_$(date +%Y%m%d_%H%M%S).log
    
    # Check if training succeeded
    if [ $? -eq 0 ]; then
        STATUS="✅ 成功"
        
        # Extract final loss from log (you may need to adjust this grep pattern)
        FINAL_LOSS=$(tail -100 logs/systematic_v2/${exp_name}_*.log | grep "Epoch 100 完成" | tail -1 | grep -oP "Loss: \K[0-9.]+")
        if [ -z "$FINAL_LOSS" ]; then
            FINAL_LOSS="N/A"
        fi
    else
        STATUS="❌ 失败"
        FINAL_LOSS="训练失败"
    fi
    
    # Calculate duration
    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    DURATION_MIN=$((DURATION / 60))
    
    # Update summary
    update_summary "$exp_name" "$STATUS" "$FINAL_LOSS" "${DURATION_MIN}分钟"
    
    echo "Experiment $exp_name completed with status: $STATUS"
    echo "Duration: ${DURATION_MIN} minutes"
    
    # Small delay between experiments
    sleep 10
}

# Main training loop
TOTAL_START=$(date +%s)

for i in "${!EXPERIMENTS[@]}"; do
    exp_name="${EXPERIMENTS[$i]}"
    exp_num=$((i + 1))
    
    run_experiment "$exp_name" "$exp_num"
    
    # Save checkpoint of progress
    echo "Progress: $exp_num/12 experiments completed" | tee -a $MASTER_LOG
done

# Calculate total duration
TOTAL_END=$(date +%s)
TOTAL_DURATION=$((TOTAL_END - TOTAL_START))
TOTAL_HOURS=$((TOTAL_DURATION / 3600))
TOTAL_MINUTES=$(((TOTAL_DURATION % 3600) / 60))

# Final summary
echo "" >> $SUMMARY_FILE
echo "## 训练完成总结" >> $SUMMARY_FILE
echo "- 总耗时: ${TOTAL_HOURS}小时${TOTAL_MINUTES}分钟" >> $SUMMARY_FILE
echo "- 完成时间: $(date)" >> $SUMMARY_FILE
echo "- 所有实验已完成" >> $SUMMARY_FILE

echo "==========================================="
echo "All 12 experiments completed!"
echo "Total duration: ${TOTAL_HOURS}h ${TOTAL_MINUTES}m"
echo "Results saved to: $SUMMARY_FILE"
echo "==========================================="