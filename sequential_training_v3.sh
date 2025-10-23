#!/bin/bash
# Sequential Stage 1 Training Script for Systematic V3
# Runs 20 experiments sequentially focusing on model architecture

echo "============================================"
echo "Systematic V3 Training - 20 Architecture Experiments"
echo "GPU Assignment: GPU 5"
echo "Start Time: $(date)"
echo "============================================"

# Set environment variables
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export OMP_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false

# GPU performance optimization
export CUDA_LAUNCH_BLOCKING=0
export CUDNN_BENCHMARK=1

# Create directories
mkdir -p logs/systematic_v3
mkdir -p outputs/systematic_v3

# Training log file
MASTER_LOG="logs/systematic_v3/master_training_$(date +%Y%m%d_%H%M%S).log"
SUMMARY_FILE="/home/qlyu/sequence/StructDiff-7.0.0/docs/第一阶段训练日志.md"

# Function to update summary document
update_summary() {
    local exp_name=$1
    local status=$2
    local loss=$3
    local duration=$4
    local description=$5
    
    echo "" >> $SUMMARY_FILE
    echo "### $exp_name" >> $SUMMARY_FILE
    echo "- 描述: $description" >> $SUMMARY_FILE
    echo "- 状态: $status" >> $SUMMARY_FILE
    echo "- 最终损失: $loss" >> $SUMMARY_FILE
    echo "- 训练时长: $duration" >> $SUMMARY_FILE
    echo "- 完成时间: $(date)" >> $SUMMARY_FILE
}

# Initialize summary document
echo "" >> $SUMMARY_FILE
echo "## 系统化实验v3 - 20个模型架构实验" >> $SUMMARY_FILE
echo "开始时间: $(date)" >> $SUMMARY_FILE
echo "" >> $SUMMARY_FILE
echo "### 实验设计说明" >> $SUMMARY_FILE
echo "基于v2最佳配置(Batch=80, LR=2.5e-4, Loss=0.0402)，系统探索模型架构改进" >> $SUMMARY_FILE
echo "" >> $SUMMARY_FILE
echo "### 实验分组" >> $SUMMARY_FILE
echo "| 组别 | 实验范围 | 重点探索 |" >> $SUMMARY_FILE
echo "|------|----------|----------|" >> $SUMMARY_FILE
echo "| 组1 | v3_01-05 | Denoiser架构变化 |" >> $SUMMARY_FILE
echo "| 组2 | v3_06-10 | Structure Encoder改进 |" >> $SUMMARY_FILE
echo "| 组3 | v3_11-15 | Cross-Attention优化 |" >> $SUMMARY_FILE
echo "| 组4 | v3_16-20 | 高级训练技术 |" >> $SUMMARY_FILE
echo "" >> $SUMMARY_FILE
echo "## 训练进度" >> $SUMMARY_FILE

# Array of experiments with descriptions
declare -A EXPERIMENTS
EXPERIMENTS["v3_01_denoiser_8layers"]="8层去噪器(原6层)"
EXPERIMENTS["v3_02_denoiser_4layers"]="4层去噪器(原6层)"
EXPERIMENTS["v3_03_denoiser_hidden_1024"]="去噪器隐藏维度1024(原768)"
EXPERIMENTS["v3_04_denoiser_heads_16"]="去噪器16个注意力头(原12)"
EXPERIMENTS["v3_05_denoiser_hidden_512"]="去噪器隐藏维度512(原768)"
EXPERIMENTS["v3_06_struct_hidden_768"]="结构编码器隐藏维度768(原512)"
EXPERIMENTS["v3_07_struct_layers_5"]="结构编码器5层(原3层)"
EXPERIMENTS["v3_08_struct_output_512"]="结构输出维度512(原320)"
EXPERIMENTS["v3_09_no_structure"]="禁用结构编码器(对照)"
EXPERIMENTS["v3_10_struct_full_stack"]="结构编码器全栈优化"
EXPERIMENTS["v3_11_cross_attn_4layers"]="交叉注意力4层(原2层)"
EXPERIMENTS["v3_12_cross_attn_hidden_512"]="交叉注意力隐藏维度512(原320)"
EXPERIMENTS["v3_13_cross_attn_heads_16"]="交叉注意力16头(原8头)"
EXPERIMENTS["v3_14_bidirectional_attn"]="双向交叉注意力"
EXPERIMENTS["v3_15_no_cross_attn"]="禁用交叉注意力(对照)"
EXPERIMENTS["v3_16_noise_linear"]="线性噪声调度(原cosine)"
EXPERIMENTS["v3_17_noise_sqrt"]="平方根噪声调度"
EXPERIMENTS["v3_18_label_smoothing"]="标签平滑(0.1)"
EXPERIMENTS["v3_19_mixup_training"]="Mixup数据增强"
EXPERIMENTS["v3_20_best_combined"]="组合最佳特性"

# Experiment order
EXP_ORDER=(
    "v3_01_denoiser_8layers"
    "v3_02_denoiser_4layers"
    "v3_03_denoiser_hidden_1024"
    "v3_04_denoiser_heads_16"
    "v3_05_denoiser_hidden_512"
    "v3_06_struct_hidden_768"
    "v3_07_struct_layers_5"
    "v3_08_struct_output_512"
    "v3_09_no_structure"
    "v3_10_struct_full_stack"
    "v3_11_cross_attn_4layers"
    "v3_12_cross_attn_hidden_512"
    "v3_13_cross_attn_heads_16"
    "v3_14_bidirectional_attn"
    "v3_15_no_cross_attn"
    "v3_16_noise_linear"
    "v3_17_noise_sqrt"
    "v3_18_label_smoothing"
    "v3_19_mixup_training"
    "v3_20_best_combined"
)

# Training function
run_experiment() {
    local exp_name=$1
    local exp_num=$2
    local description="${EXPERIMENTS[$exp_name]}"
    
    echo ""
    echo "============================================"
    echo "Starting Experiment $exp_num/20: $exp_name"
    echo "Description: $description"
    echo "Time: $(date)"
    echo "============================================"
    
    # Record start time
    START_TIME=$(date +%s)
    
    # Update status
    echo "实验 $exp_num/20: $exp_name - 训练中..." >> $SUMMARY_FILE
    
    # Run training
    python scripts/train_separated.py \
        --config configs/systematic_v3/${exp_name}.yaml \
        --output-dir outputs/systematic_v3/${exp_name} \
        --stage1-epochs 100 \
        --stage 1 \
        --use-amp \
        --use-ema \
        2>&1 | tee logs/systematic_v3/${exp_name}_$(date +%Y%m%d_%H%M%S).log
    
    # Check if training succeeded
    if [ $? -eq 0 ]; then
        STATUS="✅ 成功"
        
        # Extract final loss from log
        FINAL_LOSS=$(tail -100 logs/systematic_v3/${exp_name}_*.log | grep "Epoch 100 完成" | tail -1 | grep -oP "Loss: \K[0-9.]+")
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
    update_summary "$exp_name" "$STATUS" "$FINAL_LOSS" "${DURATION_MIN}分钟" "$description"
    
    echo "Experiment $exp_name completed with status: $STATUS"
    echo "Duration: ${DURATION_MIN} minutes"
    
    # Small delay between experiments
    sleep 10
}

# Main training loop
TOTAL_START=$(date +%s)

for i in "${!EXP_ORDER[@]}"; do
    exp_name="${EXP_ORDER[$i]}"
    exp_num=$((i + 1))
    
    run_experiment "$exp_name" "$exp_num"
    
    # Save checkpoint of progress
    echo "Progress: $exp_num/20 experiments completed" | tee -a $MASTER_LOG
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

echo "============================================"
echo "All 20 experiments completed!"
echo "Total duration: ${TOTAL_HOURS}h ${TOTAL_MINUTES}m"
echo "Results saved to: $SUMMARY_FILE"
echo "============================================"