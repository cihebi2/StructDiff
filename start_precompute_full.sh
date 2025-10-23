#!/bin/bash

# 启动完整数据集的结构特征预计算
# 支持断点续传，可以中断后继续

echo "=========================================="
echo "开始预计算完整数据集的结构特征"
echo "数据集: mulit_peptide_train.csv + mulit_peptide_val.csv"
echo "预计序列数: ~23,465"
echo "=========================================="

# 设置GPU环境
export CUDA_VISIBLE_DEVICES=4,5
echo "使用GPU: $CUDA_VISIBLE_DEVICES"

# 创建日志目录
mkdir -p logs/precompute_full
LOG_FILE="logs/precompute_full/precompute_$(date +%Y%m%d_%H%M%S).log"

# 备份旧缓存（如果存在）
if [ -d "structure_cache" ] && [ ! -d "structure_cache_old_backup" ]; then
    echo "备份旧缓存目录..."
    mv structure_cache structure_cache_old_backup
fi

# 创建新缓存目录
mkdir -p structure_cache_full
mkdir -p cache_checkpoints

# 运行预计算
echo "开始预计算..."
echo "日志文件: $LOG_FILE"
echo ""

python precompute_structure_features_full.py \
    --train_data data/processed/mulit_peptide_train.csv \
    --val_data data/processed/mulit_peptide_val.csv \
    --cache_dir ./structure_cache_full \
    --batch_size 100 \
    --checkpoint_every 500 2>&1 | tee $LOG_FILE

echo ""
echo "=========================================="
echo "预计算完成！"
echo "缓存目录: structure_cache_full"
echo "日志文件: $LOG_FILE"
echo "=========================================="