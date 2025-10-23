#!/bin/bash

# StructDiff第二阶段训练重启脚本
# 使用GPU 2和3，conda环境cuda12.1

echo "========================================="
echo "StructDiff Stage 2 Training Restart"
echo "========================================="
echo "Start time: $(date)"
echo "Using GPUs: 2, 3"
echo "Conda environment: cuda12.1"
echo "========================================="

# 检查conda环境
if [[ "$CONDA_DEFAULT_ENV" != "cuda12.1" ]] && [[ "$CONDA_DEFAULT_ENV" != "cuda121" ]]; then
    echo "Activating conda environment cuda12.1..."
    source ~/anaconda3/etc/profile.d/conda.sh
    conda activate cuda12.1 || conda activate cuda121
else
    echo "Already in conda environment: $CONDA_DEFAULT_ENV"
fi

# 设置项目路径
PROJECT_DIR="/home/qlyu/sequence/StructDiff-7.0.0"
cd "$PROJECT_DIR" || exit 1

# 设置Python路径
export PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH}"

# 设置GPU
export CUDA_VISIBLE_DEVICES=2,3
echo "CUDA_VISIBLE_DEVICES set to: $CUDA_VISIBLE_DEVICES"

# 检查GPU可用性
echo ""
echo "Checking GPU availability..."
nvidia-smi --id=2,3 --query-gpu=index,name,memory.free --format=csv
echo ""

# 创建输出目录
OUTPUT_DIR="${PROJECT_DIR}/outputs/separated_stage2_restart"
mkdir -p "${OUTPUT_DIR}/logs"
mkdir -p "${OUTPUT_DIR}/checkpoints"
mkdir -p "${OUTPUT_DIR}/results"
mkdir -p "${OUTPUT_DIR}/evaluations"
echo "Output directory created: ${OUTPUT_DIR}"

# 设置日志文件
LOG_FILE="${OUTPUT_DIR}/logs/training_$(date +%Y%m%d_%H%M%S).log"
echo "Log file: ${LOG_FILE}"

# 检查第一阶段检查点
STAGE1_CHECKPOINT="${PROJECT_DIR}/outputs/separated_production_v2_no_esmfold/checkpoints/checkpoint_epoch_200.pth"
if [ ! -f "$STAGE1_CHECKPOINT" ]; then
    echo "Warning: Stage 1 checkpoint not found at expected location."
    echo "Looking for alternative checkpoint..."
    
    # 尝试其他可能的位置
    ALT_CHECKPOINT="${PROJECT_DIR}/outputs/separated_production_v2_no_esmfold/checkpoints/latest.pth"
    if [ -f "$ALT_CHECKPOINT" ]; then
        STAGE1_CHECKPOINT="$ALT_CHECKPOINT"
        echo "Using alternative checkpoint: $STAGE1_CHECKPOINT"
    else
        echo "Error: No suitable stage 1 checkpoint found!"
        echo "Please specify the correct checkpoint path."
        exit 1
    fi
else
    echo "Stage 1 checkpoint found: $STAGE1_CHECKPOINT"
fi

# 检查数据文件
echo ""
echo "Checking data files..."
if [ ! -f "${PROJECT_DIR}/data/processed/train.csv" ]; then
    echo "Error: Training data not found!"
    exit 1
fi
if [ ! -f "${PROJECT_DIR}/data/processed/val.csv" ]; then
    echo "Error: Validation data not found!"
    exit 1
fi
echo "Data files verified."

# 检查缓存目录
echo ""
echo "Checking structure cache..."
CACHE_DIR="${PROJECT_DIR}/cache"
if [ -d "$CACHE_DIR" ]; then
    CACHE_COUNT=$(find "$CACHE_DIR" -name "*.pkl" | wc -l)
    echo "Found $CACHE_COUNT cached structure files."
else
    echo "Warning: Cache directory not found. Structure features may need to be computed."
fi

# 启动训练
echo ""
echo "========================================="
echo "Starting Stage 2 Training..."
echo "========================================="

# 运行训练脚本
python scripts/train_separated.py \
    --config configs/separated_training_stage2_restart.yaml \
    --stage 2 \
    --stage1-checkpoint "$STAGE1_CHECKPOINT" \
    --output-dir "$OUTPUT_DIR" \
    --data-dir "${PROJECT_DIR}/data/processed" \
    --batch-size 16 \
    --stage2-epochs 30 \
    --stage2-lr 5e-5 \
    --use-amp \
    --use-ema \
    --use-length-control \
    --use-cfg \
    2>&1 | tee "$LOG_FILE"

# 检查训练结果
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================="
    echo "Training completed successfully!"
    echo "End time: $(date)"
    echo "========================================="
    echo ""
    echo "Results saved to: ${OUTPUT_DIR}"
    echo "Log file: ${LOG_FILE}"
    echo ""
    echo "To monitor training progress:"
    echo "  tail -f ${LOG_FILE}"
    echo ""
    echo "To view TensorBoard:"
    echo "  tensorboard --logdir=${OUTPUT_DIR}/tensorboard"
else
    echo ""
    echo "========================================="
    echo "Training failed! Check the log file for details."
    echo "Log file: ${LOG_FILE}"
    echo "========================================="
    exit 1
fi