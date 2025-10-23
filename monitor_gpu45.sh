#!/bin/bash
echo "========== GPU 4、5 实验监控 =========="
echo "时间: $(date)"

# 检查所有进程状态
echo ""
echo "=== 进程状态 ==="
pids=($(ps aux | grep "train_separated.py" | grep -v grep | awk '{print $2}'))
if [ ${#pids[@]} -eq 0 ]; then
    echo "❌ 没有发现运行中的训练进程"
else
    echo "✅ 发现 ${#pids[@]} 个运行中的训练进程"
    for pid in "${pids[@]}"; do
        ps -p $pid -o pid,ppid,etime,cmd --no-headers
    done
fi

echo ""
echo "=== GPU 4、5 状态 ==="
nvidia-smi -i 4,5 --format=csv --query-gpu=index,name,utilization.gpu,memory.used,memory.total

echo ""
echo "=== 最新日志片段 ==="
for log in logs/stage1_systematic_*.log; do
    if [ -f "$log" ]; then
        name=$(basename "$log" .log)
        echo "--- $name ---"
        tail -2 "$log" | grep -E "Epoch|Loss|完成|Error" | tail -1
    fi
done

echo ""
echo "下次检查: $(date -d '+5 minutes')"
echo "=========================================="
