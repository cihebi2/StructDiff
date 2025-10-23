#!/bin/bash
# Stage 1 训练启动脚本 - GPU 5 实验2
# 探索配置：批大小64，学习率2e-4，梯度累积

echo "=========================================="
echo "Starting Stage 1 Training on GPU 5"
echo "Experiment 2: Exploration Configuration"
echo "=========================================="

# 设置环境变量
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

# GPU性能优化
export CUDA_LAUNCH_BLOCKING=0
export CUDNN_BENCHMARK=1

# 创建输出目录
OUTPUT_DIR="outputs/stage1_full_gpu5_exp2"
mkdir -p $OUTPUT_DIR
mkdir -p logs

# 记录训练信息
echo "Configuration:" | tee $OUTPUT_DIR/training_info.txt
echo "- GPU: 5" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Batch Size: 64" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Learning Rate: 2e-4" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Warmup Epochs: 5" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Total Epochs: 200" | tee -a $OUTPUT_DIR/training_info.txt
echo "- EMA Decay: 0.999" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Gradient Accumulation: 2 steps" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Effective Batch Size: 128" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Start Time: $(date)" | tee -a $OUTPUT_DIR/training_info.txt

# 启动训练
python scripts/train_separated.py \
    --config configs/stage1_gpu5_simple.yaml \
    --output-dir $OUTPUT_DIR \
    --stage1-epochs 200 \
    --stage 1 \
    --use-amp \
    --use-ema \
    2>&1 | tee logs/stage1_gpu5_exp2_$(date +%Y%m%d_%H%M%S).log

# 记录结束时间
echo "End Time: $(date)" | tee -a $OUTPUT_DIR/training_info.txt

# 训练完成提示
echo "=========================================="
echo "Stage 1 Training on GPU 5 Completed!"
echo "Output directory: $OUTPUT_DIR"
echo "=========================================="