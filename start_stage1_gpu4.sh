#!/bin/bash
# Stage 1 训练启动脚本 - GPU 4 实验1
# 标准配置：批大小32，学习率1e-4

echo "=========================================="
echo "Starting Stage 1 Training on GPU 4"
echo "Experiment 1: Standard Configuration"
echo "=========================================="

# 设置环境变量
export CUDA_VISIBLE_DEVICES=4
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

# GPU性能优化
export CUDA_LAUNCH_BLOCKING=0
export CUDNN_BENCHMARK=1

# 创建输出目录
OUTPUT_DIR="outputs/stage1_full_gpu4_exp1"
mkdir -p $OUTPUT_DIR
mkdir -p logs

# 记录训练信息
echo "Configuration:" | tee $OUTPUT_DIR/training_info.txt
echo "- GPU: 4" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Batch Size: 32" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Learning Rate: 1e-4" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Warmup Epochs: 10" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Total Epochs: 200" | tee -a $OUTPUT_DIR/training_info.txt
echo "- EMA Decay: 0.9999" | tee -a $OUTPUT_DIR/training_info.txt
echo "- Start Time: $(date)" | tee -a $OUTPUT_DIR/training_info.txt

# 启动训练
python scripts/train_separated.py \
    --config configs/stage1_gpu4_simple.yaml \
    --output-dir $OUTPUT_DIR \
    --stage1-epochs 200 \
    --stage 1 \
    --use-amp \
    --use-ema \
    2>&1 | tee logs/stage1_gpu4_exp1_$(date +%Y%m%d_%H%M%S).log

# 记录结束时间
echo "End Time: $(date)" | tee -a $OUTPUT_DIR/training_info.txt

# 训练完成提示
echo "=========================================="
echo "Stage 1 Training on GPU 4 Completed!"
echo "Output directory: $OUTPUT_DIR"
echo "=========================================="