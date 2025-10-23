#!/bin/bash

# ====================================
# 多GPU并行训练启动脚本
# ====================================

echo "🚀 启动多GPU并行训练实验"
echo "📅 时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# 激活conda环境
eval "$(conda shell.bash hook)"
conda activate cuda12.1

# 创建日志目录
LOG_DIR="logs/multi_gpu_$(date +%Y%m%d_%H%M%S)"
mkdir -p $LOG_DIR

# ====================================
# 任务1: 大批次训练 (GPU 0,1)
# ====================================
echo "📊 任务1: 大批次训练 (GPU 0,1)"
echo "   - 批次大小: 16"
echo "   - 学习率: 4e-4"
echo "   - 输出: outputs/stage1_large_batch"

export CUDA_VISIBLE_DEVICES=0,1
nohup python scripts/train_separated.py \
    --config configs/stage1_large_batch.yaml \
    --stage 1 \
    --output-dir outputs/stage1_large_batch \
    --use-amp \
    --use-length-control \
    --use-cfg \
    --stage1-epochs 200 \
    --batch-size 16 \
    --stage1-lr 4e-4 \
    > ${LOG_DIR}/large_batch.log 2>&1 &

LARGE_BATCH_PID=$!
echo "   ✅ PID: $LARGE_BATCH_PID"
sleep 5

# ====================================
# 任务2: 低学习率训练 (GPU 2)
# ====================================
echo ""
echo "📊 任务2: 低学习率训练 (GPU 2)"
echo "   - 批次大小: 8"
echo "   - 学习率: 5e-5"
echo "   - 输出: outputs/stage1_low_lr"

export CUDA_VISIBLE_DEVICES=2
nohup python scripts/train_separated.py \
    --config configs/stage1_low_lr.yaml \
    --stage 1 \
    --output-dir outputs/stage1_low_lr \
    --use-amp \
    --use-length-control \
    --use-cfg \
    --stage1-epochs 200 \
    --batch-size 8 \
    --stage1-lr 5e-5 \
    > ${LOG_DIR}/low_lr.log 2>&1 &

LOW_LR_PID=$!
echo "   ✅ PID: $LOW_LR_PID"
sleep 5

# ====================================
# 任务3: 三卡并行训练 (GPU 0,1,2)
# ====================================
echo ""
echo "📊 任务3: 三卡并行训练 (GPU 0,1,2)"
echo "   - 批次大小: 24"
echo "   - 学习率: 2e-4"
echo "   - 模型: 大容量版本"
echo "   - 输出: outputs/stage1_three_gpu"

export CUDA_VISIBLE_DEVICES=0,1,2
nohup python scripts/train_separated.py \
    --config configs/stage1_three_gpu.yaml \
    --stage 1 \
    --output-dir outputs/stage1_three_gpu \
    --use-amp \
    --use-length-control \
    --use-cfg \
    --stage1-epochs 200 \
    --batch-size 24 \
    --stage1-lr 2e-4 \
    > ${LOG_DIR}/three_gpu.log 2>&1 &

THREE_GPU_PID=$!
echo "   ✅ PID: $THREE_GPU_PID"

# ====================================
# 保存进程信息
# ====================================
echo ""
echo "💾 保存进程信息..."
cat > ${LOG_DIR}/processes.txt << EOF
大批次训练 PID: $LARGE_BATCH_PID
低学习率训练 PID: $LOW_LR_PID
三卡并行训练 PID: $THREE_GPU_PID
启动时间: $(date '+%Y-%m-%d %H:%M:%S')
日志目录: $LOG_DIR
EOF

echo "✅ 所有训练任务已启动！"
echo ""
echo "📁 日志目录: $LOG_DIR"
echo "🔍 查看进程: ps aux | grep train_separated.py"
echo "📊 查看GPU使用: nvidia-smi"
echo "📜 查看日志: tail -f ${LOG_DIR}/*.log"
echo ""
echo "⚠️  注意: 任务将在后台运行"
echo "🛑 停止任务: kill <PID>"