#!/bin/bash
# 监控Stage 1并行训练进度

echo "=========================================="
echo "Stage 1 Training Monitor"
echo "Monitoring GPU 4 and GPU 5 experiments"
echo "=========================================="

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

while true; do
    clear
    echo "=========================================="
    echo "Stage 1 Training Status - $(date)"
    echo "=========================================="
    echo ""
    
    # GPU 4状态
    echo -e "${BLUE}=== GPU 4 Experiment 1 ===${NC}"
    OUTPUT_DIR_GPU4="outputs/stage1_full_gpu4_exp1"
    
    if [ -d "$OUTPUT_DIR_GPU4" ]; then
        # 检查最新的训练日志
        if [ -f "$OUTPUT_DIR_GPU4/training.log" ]; then
            echo -e "${GREEN}Training Status:${NC}"
            tail -n 5 "$OUTPUT_DIR_GPU4/training.log" | grep -E "Epoch|Loss|Val" | tail -n 3
        fi
        
        # 检查最佳模型
        if [ -f "$OUTPUT_DIR_GPU4/best_model.json" ]; then
            echo -e "${GREEN}Best Model Info:${NC}"
            python -c "import json; data=json.load(open('$OUTPUT_DIR_GPU4/best_model.json')); print(f'  Best Epoch: {data.get(\"epoch\", \"N/A\")}, Best Val Loss: {data.get(\"val_loss\", \"N/A\"):.4f}')" 2>/dev/null || echo "  No best model info"
        fi
    else
        echo -e "${YELLOW}Not started yet${NC}"
    fi
    
    echo ""
    
    # GPU 5状态
    echo -e "${BLUE}=== GPU 5 Experiment 2 ===${NC}"
    OUTPUT_DIR_GPU5="outputs/stage1_full_gpu5_exp2"
    
    if [ -d "$OUTPUT_DIR_GPU5" ]; then
        # 检查最新的训练日志
        if [ -f "$OUTPUT_DIR_GPU5/training.log" ]; then
            echo -e "${GREEN}Training Status:${NC}"
            tail -n 5 "$OUTPUT_DIR_GPU5/training.log" | grep -E "Epoch|Loss|Val" | tail -n 3
        fi
        
        # 检查最佳模型
        if [ -f "$OUTPUT_DIR_GPU5/best_model.json" ]; then
            echo -e "${GREEN}Best Model Info:${NC}"
            python -c "import json; data=json.load(open('$OUTPUT_DIR_GPU5/best_model.json')); print(f'  Best Epoch: {data.get(\"epoch\", \"N/A\")}, Best Val Loss: {data.get(\"val_loss\", \"N/A\"):.4f}')" 2>/dev/null || echo "  No best model info"
        fi
    else
        echo -e "${YELLOW}Not started yet${NC}"
    fi
    
    echo ""
    echo "=========================================="
    echo -e "${BLUE}GPU Utilization:${NC}"
    
    # GPU 4利用率
    GPU4_UTIL=$(nvidia-smi -i 4 --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null)
    if [ $? -eq 0 ]; then
        echo "GPU 4: $GPU4_UTIL"
    else
        echo "GPU 4: N/A"
    fi
    
    # GPU 5利用率
    GPU5_UTIL=$(nvidia-smi -i 5 --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null)
    if [ $? -eq 0 ]; then
        echo "GPU 5: $GPU5_UTIL"
    else
        echo "GPU 5: N/A"
    fi
    
    echo ""
    echo "=========================================="
    echo -e "${BLUE}Process Status:${NC}"
    
    # 检查训练进程
    GPU4_PID=$(ps aux | grep "train_separated.py" | grep "gpu4_exp1" | grep -v grep | awk '{print $2}')
    GPU5_PID=$(ps aux | grep "train_separated.py" | grep "gpu5_exp2" | grep -v grep | awk '{print $2}')
    
    if [ -n "$GPU4_PID" ]; then
        echo -e "GPU 4 Process: ${GREEN}Running (PID: $GPU4_PID)${NC}"
    else
        echo -e "GPU 4 Process: ${RED}Not Running${NC}"
    fi
    
    if [ -n "$GPU5_PID" ]; then
        echo -e "GPU 5 Process: ${GREEN}Running (PID: $GPU5_PID)${NC}"
    else
        echo -e "GPU 5 Process: ${RED}Not Running${NC}"
    fi
    
    echo ""
    echo "=========================================="
    echo "Press Ctrl+C to exit monitoring"
    echo "Refreshing in 30 seconds..."
    
    sleep 30
done