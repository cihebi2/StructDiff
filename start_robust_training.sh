#!/bin/bash
# ====================================
# 健壮的训练启动脚本
# 支持自动恢复和防中断
# ====================================

set -e  # 遇到错误立即退出

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}🚀 StructDiff 健壮训练启动器${NC}"
echo -e "${GREEN}========================================${NC}"
echo -e "📅 启动时间: $(date '+%Y-%m-%d %H:%M:%S')"

# 参数设置
CONFIG_FILE="${1:-configs/separated_training_structure_enabled.yaml}"
GPU_DEVICES="${2:-4,5}"
OUTPUT_DIR="${3:-outputs/stage1_structure_enabled}"
CONDA_ENV="${4:-cuda12.1}"

echo -e "\n${YELLOW}📋 训练参数:${NC}"
echo "   配置文件: $CONFIG_FILE"
echo "   GPU设备: $GPU_DEVICES"
echo "   输出目录: $OUTPUT_DIR"
echo "   Conda环境: $CONDA_ENV"

# 创建必要的目录
mkdir -p "$OUTPUT_DIR/checkpoints"
mkdir -p "$OUTPUT_DIR/logs"
mkdir -p "logs/robust_training"

# 设置环境变量
export CUDA_VISIBLE_DEVICES=$GPU_DEVICES
export PYTHONUNBUFFERED=1  # 实时输出
export OMP_NUM_THREADS=4   # 限制CPU线程数

# 激活conda环境
echo -e "\n${YELLOW}🔧 激活Conda环境...${NC}"
eval "$(conda shell.bash hook)"
conda activate $CONDA_ENV

# 检查是否有检查点可以恢复
CHECKPOINT_DIR="$OUTPUT_DIR/checkpoints"
LATEST_CHECKPOINT=""
if [ -d "$CHECKPOINT_DIR" ] && [ "$(ls -A $CHECKPOINT_DIR/*.pth 2>/dev/null)" ]; then
    LATEST_CHECKPOINT=$(ls -t $CHECKPOINT_DIR/*.pth | head -1)
    echo -e "${GREEN}✅ 找到检查点: $LATEST_CHECKPOINT${NC}"
    RESUME_FLAG="--resume $LATEST_CHECKPOINT"
else
    echo -e "${YELLOW}⚠️  没有找到检查点，从头开始训练${NC}"
    RESUME_FLAG=""
fi

# 生成唯一的日志文件名
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$OUTPUT_DIR/logs/training_${TIMESTAMP}.log"
NOHUP_LOG="logs/robust_training/nohup_${TIMESTAMP}.out"

echo -e "\n${YELLOW}📝 日志文件:${NC}"
echo "   训练日志: $LOG_FILE"
echo "   系统日志: $NOHUP_LOG"

# 构建训练命令
TRAIN_CMD="python scripts/train_separated.py \
    --config $CONFIG_FILE \
    --stage 1 \
    --output-dir $OUTPUT_DIR \
    --use-amp \
    --use-length-control \
    --use-cfg \
    --stage1-epochs 200 \
    --batch-size 4 \
    --stage1-lr 1e-4 \
    $RESUME_FLAG \
    2>&1 | tee $LOG_FILE"

echo -e "\n${YELLOW}🎯 训练命令:${NC}"
echo "$TRAIN_CMD"

# 使用nohup启动训练，防止SSH断开影响
echo -e "\n${GREEN}🚀 启动训练...${NC}"
nohup bash -c "$TRAIN_CMD" > "$NOHUP_LOG" 2>&1 &
TRAIN_PID=$!

echo -e "${GREEN}✅ 训练已启动！PID: $TRAIN_PID${NC}"

# 保存进程信息
echo "$TRAIN_PID" > "$OUTPUT_DIR/training.pid"
echo "PID: $TRAIN_PID" > "$OUTPUT_DIR/training_info.txt"
echo "开始时间: $(date)" >> "$OUTPUT_DIR/training_info.txt"
echo "配置: $CONFIG_FILE" >> "$OUTPUT_DIR/training_info.txt"
echo "GPU: $GPU_DEVICES" >> "$OUTPUT_DIR/training_info.txt"
echo "日志: $LOG_FILE" >> "$OUTPUT_DIR/training_info.txt"

# 显示监控命令
echo -e "\n${YELLOW}📊 监控命令:${NC}"
echo "   查看进程: ps -p $TRAIN_PID"
echo "   查看日志: tail -f $LOG_FILE"
echo "   查看GPU: watch -n 1 nvidia-smi"
echo "   停止训练: kill $TRAIN_PID"

# 等待几秒确认启动成功
sleep 5
if ps -p $TRAIN_PID > /dev/null; then
    echo -e "\n${GREEN}✅ 训练正在运行中！${NC}"
    
    # 显示前几行日志
    echo -e "\n${YELLOW}📜 最新日志:${NC}"
    tail -n 10 "$LOG_FILE" 2>/dev/null || echo "等待日志生成..."
else
    echo -e "\n${RED}❌ 训练启动失败！请检查日志：${NC}"
    echo "   $NOHUP_LOG"
    tail -n 20 "$NOHUP_LOG"
    exit 1
fi

echo -e "\n${GREEN}========================================${NC}"
echo -e "${GREEN}✨ 训练已成功启动！${NC}"
echo -e "${GREEN}========================================${NC}"