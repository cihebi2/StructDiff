#!/bin/bash
# 监控训练进度脚本

pids=(36338 36422 36501 36576 36870 37043 37233 37264 37545 37832 38086 38429)
check_interval=300  # 5分钟检查一次

echo "开始监控 ${#pids[@]} 个训练进程..."
echo "检查间隔: ${check_interval}秒"
echo ""

while true; do
    echo "========== $(date) =========="
    
    running_count=0
    completed_count=0
    
    for pid in "${pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            running_count=$((running_count + 1))
            echo "PID $pid: 运行中"
        else
            completed_count=$((completed_count + 1))
            echo "PID $pid: 已完成"
        fi
    done
    
    echo "状态汇总: 运行中=$running_count, 已完成=$completed_count"
    
    # 显示GPU使用情况
    echo ""
    echo "GPU状态:"
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits
    
    echo ""
    echo "最新日志片段:"
    for log_file in logs/stage1_systematic_*.log; do
        if [ -f "$log_file" ]; then
            echo "--- $(basename "$log_file") (最后5行关键信息) ---"
            tail -n 5 "$log_file" | grep -E "(Epoch|Loss|Error)" || echo "无关键信息"
        fi
    done
    
    # 检查是否所有进程都完成
    if [ $running_count -eq 0 ]; then
        echo ""
        echo "所有训练进程已完成!"
        break
    fi
    
    echo ""
    echo "下次检查: $(date -d "+${check_interval} seconds")"
    echo "========================================"
    echo ""
    
    sleep $check_interval
done

echo "监控结束"
