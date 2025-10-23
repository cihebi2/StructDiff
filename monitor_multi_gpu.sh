#!/bin/bash

# ====================================
# 多GPU训练监控脚本
# ====================================

echo "🔍 多GPU训练监控面板"
echo "📅 监控时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=" | sed ':a;s/^.\{79\}$/&/;ta;s/^/&=/;ta'

# 检查所有训练进程
echo -e "\n📊 训练进程状态:"
echo "-----------------"

# 主训练 (GPU 4,5)
MAIN_PID=$(ps aux | grep "train_separated.py" | grep "stage1_structure_enabled" | grep -v grep | awk '{print $2}')
if [ ! -z "$MAIN_PID" ]; then
    echo "✅ 主训练 (GPU 4,5): PID=$MAIN_PID [运行中]"
else
    echo "❌ 主训练 (GPU 4,5): [未运行]"
fi

# 大批次训练 (GPU 0,1)
LARGE_BATCH_PID=$(ps aux | grep "train_separated.py" | grep "stage1_large_batch" | grep -v grep | awk '{print $2}')
if [ ! -z "$LARGE_BATCH_PID" ]; then
    echo "✅ 大批次训练 (GPU 0,1): PID=$LARGE_BATCH_PID [运行中]"
else
    echo "❌ 大批次训练 (GPU 0,1): [未运行]"
fi

# 低学习率训练 (GPU 2)
LOW_LR_PID=$(ps aux | grep "train_separated.py" | grep "stage1_low_lr" | grep -v grep | awk '{print $2}')
if [ ! -z "$LOW_LR_PID" ]; then
    echo "✅ 低学习率训练 (GPU 2): PID=$LOW_LR_PID [运行中]"
else
    echo "❌ 低学习率训练 (GPU 2): [未运行]"
fi

# 三卡训练 (GPU 0,1,2)
THREE_GPU_PID=$(ps aux | grep "train_separated.py" | grep "stage1_three_gpu" | grep -v grep | awk '{print $2}')
if [ ! -z "$THREE_GPU_PID" ]; then
    echo "✅ 三卡训练 (GPU 0,1,2): PID=$THREE_GPU_PID [运行中]"
else
    echo "❌ 三卡训练 (GPU 0,1,2): [未运行]"
fi

# GPU使用情况
echo -e "\n🖥️  GPU使用情况:"
echo "-----------------"
nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | while IFS=, read -r idx name temp util mem_used mem_total; do
    mem_percent=$((mem_used * 100 / mem_total))
    echo "GPU $idx ($name): 温度=${temp}°C, 使用率=${util}%, 显存=${mem_used}/${mem_total}MB (${mem_percent}%)"
done

# 最新日志
echo -e "\n📝 最新训练日志:"
echo "-----------------"

# 主训练日志
if [ -f "outputs/stage1_structure_enabled/train.log" ]; then
    echo "主训练 (最新5行):"
    tail -n 5 outputs/stage1_structure_enabled/train.log 2>/dev/null | sed 's/^/  /'
fi

# 检查多GPU日志目录
LATEST_LOG_DIR=$(ls -td logs/multi_gpu_* 2>/dev/null | head -1)
if [ ! -z "$LATEST_LOG_DIR" ]; then
    echo -e "\n多GPU训练日志 ($LATEST_LOG_DIR):"
    
    if [ -f "$LATEST_LOG_DIR/large_batch.log" ]; then
        echo "  大批次训练:"
        tail -n 3 "$LATEST_LOG_DIR/large_batch.log" 2>/dev/null | sed 's/^/    /'
    fi
    
    if [ -f "$LATEST_LOG_DIR/low_lr.log" ]; then
        echo "  低学习率训练:"
        tail -n 3 "$LATEST_LOG_DIR/low_lr.log" 2>/dev/null | sed 's/^/    /'
    fi
    
    if [ -f "$LATEST_LOG_DIR/three_gpu.log" ]; then
        echo "  三卡训练:"
        tail -n 3 "$LATEST_LOG_DIR/three_gpu.log" 2>/dev/null | sed 's/^/    /'
    fi
fi

# 检查点统计
echo -e "\n💾 检查点统计:"
echo "-----------------"
for dir in outputs/stage1_structure_enabled outputs/stage1_large_batch outputs/stage1_low_lr outputs/stage1_three_gpu; do
    if [ -d "$dir/checkpoints" ]; then
        count=$(ls -1 "$dir/checkpoints"/*.pth 2>/dev/null | wc -l)
        if [ $count -gt 0 ]; then
            latest=$(ls -t "$dir/checkpoints"/*.pth 2>/dev/null | head -1 | xargs basename)
            echo "$(basename $dir): $count 个检查点 (最新: $latest)"
        fi
    fi
done

echo -e "\n" 
echo "=" | sed ':a;s/^.\{79\}$/&/;ta;s/^/&=/;ta'
echo "🔄 使用 'watch -n 10 ./monitor_multi_gpu.sh' 自动刷新"