#!/bin/bash
# Stage 1 训练启动脚本 - GPU 5 实验3
# 激进配置：批大小96，学习率3e-4，余弦重启调度器

echo "=========================================="
echo "Starting Stage 1 Training on GPU 5"
echo "Experiment 3: Aggressive Configuration"
echo "=========================================="

# 设置环境变量
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export OMP_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false

# GPU性能优化
export CUDA_LAUNCH_BLOCKING=0
export CUDNN_BENCHMARK=1

# 创建输出目录
OUTPUT_DIR="outputs/stage1_full_gpu5_exp3"
mkdir -p $OUTPUT_DIR
mkdir -p logs

# 记录训练信息
echo "Configuration:" | tee $OUTPUT_DIR/training_info.txt
echo "- GPU: 5" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Batch Size: 96" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Learning Rate: 3e-4" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Warmup Epochs: 3" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Total Epochs: 200" | tee -a $OUTPUT_DIR/training_info.txt
echo "- EMA Decay: 0.995" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Gradient Accumulation: 2 steps" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Effective Batch Size: 192" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Gradient Clip: 0.5" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Weight Decay: 0.05" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Scheduler: Cosine with Restarts" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Start Time: $(date)" | tee -a $OUTPUT_DIR/training_info.txt

# 启动训练
python scripts/train_separated.py \
    --config configs/stage1_gpu5_exp3.yaml \
    --output-dir $OUTPUT_DIR \
    --stage1-epochs 200 \
    --stage 1 \
    --use-amp \
    --use-ema \
    2>&1 | tee logs/stage1_gpu5_exp3_$(date +%Y%m%d_%H%M%S).log

# 记录结束时间
echo "End Time: $(date)" | tee -a $OUTPUT_DIR/training_info.txt

# 训练完成提示
echo "=========================================="
echo "Stage 1 Training on GPU 5 (Exp 3) Completed!"
echo "Output directory: $OUTPUT_DIR"
echo "=========================================="

# 生成对比报告
echo ""
echo "=== 实验对比 ===" | tee -a $OUTPUT_DIR/training_info.txt
echo "实验2 (已完成): 批大小64, LR=2e-4, 最终Loss=0.0391" | tee -a $OUTPUT_DIR/training_info.txt
echo "实验3 (当前): 批大小96, LR=3e-4, 测试更激进的配置" | tee -a $OUTPUT_DIR/training_info.txt