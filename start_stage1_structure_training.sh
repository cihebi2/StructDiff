#!/bin/bash

# ====================================
# StructDiff阶段1训练启动脚本 - 启用结构特征
# 使用预计算的结构缓存进行训练
# ====================================

echo "🚀 启动StructDiff阶段1训练（启用结构特征）"
echo "⚙️  配置："
echo "   - GPU设备: 4, 5"
echo "   - Conda环境: cuda12.1"
echo "   - 结构特征: 启用（使用缓存）"
echo "   - 批次大小: 4"
echo "   - 训练轮数: 200"
echo ""

# 设置GPU设备
export CUDA_VISIBLE_DEVICES=4,5
echo "✅ 设置CUDA_VISIBLE_DEVICES=4,5"

# 激活conda环境
# 尝试不同的conda初始化方式
eval "$(conda shell.bash hook)"
conda activate cuda12.1
echo "✅ 激活conda环境: cuda12.1"

# 显示Python和PyTorch版本
echo ""
echo "📦 环境信息："
python --version
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU数量: {torch.cuda.device_count()}')"

# 创建输出目录
OUTPUT_DIR="outputs/stage1_structure_enabled"
mkdir -p $OUTPUT_DIR
echo "✅ 创建输出目录: $OUTPUT_DIR"

# 验证结构缓存
echo ""
echo "🔍 验证结构缓存..."
if [ -d "structure_cache_gpu45" ]; then
    CACHE_COUNT=$(find structure_cache_gpu45 -name "*.pkl" | wc -l)
    echo "✅ 找到 $CACHE_COUNT 个缓存文件"
else
    echo "❌ 错误：结构缓存目录不存在！"
    echo "   请先运行 precompute_structure_features.py"
    exit 1
fi

# 启动训练
echo ""
echo "🎯 开始训练..."
echo "=================================="

python scripts/train_separated.py \
    --config configs/separated_training_structure_enabled.yaml \
    --stage 1 \
    --output-dir $OUTPUT_DIR \
    --use-amp \
    --use-length-control \
    --use-cfg \
    --stage1-epochs 200 \
    --batch-size 4 \
    --stage1-lr 1e-4 \
    2>&1 | tee ${OUTPUT_DIR}/training_log_$(date +%Y%m%d_%H%M%S).txt

# 检查训练是否成功
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ 训练成功完成！"
    echo "📁 输出目录: $OUTPUT_DIR"
    echo "📊 检查点保存在: ${OUTPUT_DIR}/checkpoints/"
else
    echo ""
    echo "❌ 训练失败，请检查日志文件"
    exit 1
fi