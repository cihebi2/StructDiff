#!/bin/bash
##########################################
# GPU 4、5测试启动脚本 - 只启动2个实验验证
##########################################

echo "=========================================="
echo "StructDiff Stage 1 GPU 4、5 测试启动"
echo "时间: $(date)"
echo "=========================================="

# 检查环境
echo "检查环境..."
nvidia-smi -i 4,5

echo ""
echo "启动测试实验..."

# 创建必要的目录
mkdir -p logs
mkdir -p outputs

# 测试实验1: GPU 4上的小批次实验
echo "启动测试实验1: batch_size_04 (GPU: 4, BS: 16)"
nohup env CUDA_VISIBLE_DEVICES=4 python scripts/train_separated.py \
    --config configs/systematic/stage1_systematic_batch_size_04.yaml \
    --output-dir "./outputs/stage1_systematic_batch_size_04" \
    > logs/stage1_systematic_batch_size_04.log 2>&1 &

pid1=$!
echo "  PID: $pid1"

sleep 10

# 测试实验2: GPU 5上的小批次实验  
echo "启动测试实验2: optimization_08 (GPU: 5, BS: 2)"
nohup env CUDA_VISIBLE_DEVICES=5 python scripts/train_separated.py \
    --config configs/systematic/stage1_systematic_optimization_08.yaml \
    --output-dir "./outputs/stage1_systematic_optimization_08" \
    > logs/stage1_systematic_optimization_08.log 2>&1 &

pid2=$!
echo "  PID: $pid2"

echo ""
echo "测试实验已启动，PID: $pid1, $pid2"

# 等待30秒后检查状态
echo "等待30秒后检查启动状态..."
sleep 30

echo ""
echo "========== 启动状态检查 =========="
echo "=== 进程状态 ==="
ps -f -p $pid1 $pid2

echo ""
echo "=== GPU状态 ==="
nvidia-smi -i 4,5

echo ""
echo "=== 日志片段检查 ==="
echo "--- batch_size_04 日志 ---"
if [ -f "logs/stage1_systematic_batch_size_04.log" ]; then
    tail -5 logs/stage1_systematic_batch_size_04.log
else
    echo "日志文件未创建"
fi

echo ""
echo "--- optimization_08 日志 ---"
if [ -f "logs/stage1_systematic_optimization_08.log" ]; then
    tail -5 logs/stage1_systematic_optimization_08.log
else
    echo "日志文件未创建"
fi

echo ""
echo "=========================================="
echo "测试完成！"
echo "如果看到训练日志输出，说明配置正确"
echo "可以运行 './start_gpu45_training.sh' 启动全部实验"
echo "=========================================="