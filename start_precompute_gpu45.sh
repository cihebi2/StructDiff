#!/bin/bash

# ====================================
# ESMFold结构特征预计算脚本 - GPU 4/5版本
# ====================================

echo "🚀 启动ESMFold结构特征预计算（GPU 4/5版本）"
echo "⚙️  配置："
echo "   - GPU设备: 4, 5"
echo "   - 缓存目录: structure_cache_gpu45"
echo "   - Conda环境: cuda12.1"
echo ""

# 设置GPU设备
export CUDA_VISIBLE_DEVICES=4,5
echo "✅ 设置CUDA_VISIBLE_DEVICES=4,5"

# 激活conda环境
eval "$(conda shell.bash hook)"
conda activate cuda12.1
echo "✅ 激活conda环境: cuda12.1"

# 显示环境信息
echo ""
echo "📦 环境信息："
python --version
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU数量: {torch.cuda.device_count()}')"
if [ "$?" -ne 0 ]; then
    echo "❌ 环境检查失败"
    exit 1
fi

# 创建日志目录
LOG_DIR="logs/precompute_gpu45"
mkdir -p $LOG_DIR
echo "✅ 创建日志目录: $LOG_DIR"

# 设置日志文件
LOG_FILE="${LOG_DIR}/precompute_$(date +%Y%m%d_%H%M%S).log"

echo ""
echo "🎯 开始预计算..."
echo "=================================="
echo "日志保存到: $LOG_FILE"
echo ""

# 运行预计算脚本
python precompute_structure_features_gpu45.py 2>&1 | tee $LOG_FILE

# 检查是否成功
if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo ""
    echo "✅ 预计算成功完成！"
    echo "📁 缓存目录: structure_cache_gpu45/"
    
    # 显示缓存统计
    echo ""
    echo "📊 缓存统计："
    CACHE_COUNT=$(find structure_cache_gpu45 -name "*.pkl" 2>/dev/null | wc -l)
    CACHE_SIZE=$(du -sh structure_cache_gpu45 2>/dev/null | cut -f1)
    echo "   - 缓存文件数: $CACHE_COUNT"
    echo "   - 总大小: $CACHE_SIZE"
else
    echo ""
    echo "❌ 预计算失败，请检查日志文件: $LOG_FILE"
    exit 1
fi