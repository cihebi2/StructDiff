#!/bin/bash

# StructDiff 阶段1训练启动脚本
# 使用GPU 4和5进行训练

echo "=========================================="
echo "StructDiff 阶段1训练 - GPU 4/5"
echo "开始时间: $(date)"
echo "=========================================="

# 设置环境变量
export CUDA_VISIBLE_DEVICES=4,5
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export OMP_NUM_THREADS=8

# 显示GPU信息
echo "配置的GPU设备: $CUDA_VISIBLE_DEVICES"
nvidia-smi --id=4,5 --query-gpu=index,name,memory.total,memory.free --format=csv

# 确保使用正确的conda环境
echo "当前conda环境: $CONDA_DEFAULT_ENV"
echo "Python路径: $(which python)"
echo "PyTorch版本:"
python -c "import torch; print(f'  PyTorch: {torch.__version__}'); print(f'  CUDA可用: {torch.cuda.is_available()}'); print(f'  GPU数量: {torch.cuda.device_count()}')"

# 创建日志文件
LOG_FILE="outputs/stage1_gpu45_training/training_$(date +%Y%m%d_%H%M%S).log"

echo ""
echo "开始训练..."
echo "日志文件: $LOG_FILE"
echo ""

# 启动训练
python scripts/train_separated.py \
    --config configs/separated_training_stage1_gpu45.yaml \
    --stage 1 \
    --output-dir outputs/stage1_gpu45_training \
    --use-amp \
    --use-length-control \
    --use-cfg \
    --stage1-epochs 200 \
    --batch-size 6 \
    --stage1-lr 1e-4 \
    2>&1 | tee "$LOG_FILE"

# 检查训练结果
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "训练成功完成！"
    echo "结束时间: $(date)"
    echo "检查点保存在: outputs/stage1_gpu45_training/checkpoints/"
    echo "=========================================="
else
    echo ""
    echo "=========================================="
    echo "训练失败！请检查日志文件: $LOG_FILE"
    echo "结束时间: $(date)"
    echo "=========================================="
    exit 1
fi