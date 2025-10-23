#!/bin/bash

# GPU利用率实时监控脚本

echo "=========================================="
echo "StructDiff GPU利用率监控"
echo "开始时间: $(date)"
echo "=========================================="

# 检查是否有训练进程在运行
check_training_processes() {
    local count=$(ps aux | grep -E "train_separated" | grep -v grep | wc -l)
    echo "当前训练进程数: $count"
    
    if [ $count -eq 0 ]; then
        echo "❌ 未发现训练进程"
        return 1
    else
        echo "✅ 发现 $count 个训练进程"
        return 0
    fi
}

# 显示GPU状态
show_gpu_status() {
    echo ""
    echo "==================== GPU状态 ===================="
    nvidia-smi --query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits | \
    while IFS=',' read -r gpu_id name gpu_util mem_util mem_used mem_total temp; do
        # 去除空格
        gpu_id=$(echo $gpu_id | tr -d ' ')
        name=$(echo $name | tr -d ' ')
        gpu_util=$(echo $gpu_util | tr -d ' ')
        mem_util=$(echo $mem_util | tr -d ' ')
        mem_used=$(echo $mem_used | tr -d ' ')
        mem_total=$(echo $mem_total | tr -d ' ')
        temp=$(echo $temp | tr -d ' ')
        
        # 计算内存使用率
        mem_percent=$((mem_used * 100 / mem_total))
        
        # 状态指示器
        if [ $gpu_util -gt 70 ]; then
            status="🔥 高负载"
        elif [ $gpu_util -gt 30 ]; then
            status="⚡ 中负载"
        elif [ $gpu_util -gt 5 ]; then
            status="🟡 低负载"
        else
            status="⚪ 空闲"
        fi
        
        printf "GPU %s: %s | GPU: %3s%% | 内存: %5s/%5s MB (%2s%%) | 温度: %2s°C | %s\n" \
               "$gpu_id" "$name" "$gpu_util" "$mem_used" "$mem_total" "$mem_percent" "$temp" "$status"
    done
}

# 显示训练进程详情
show_training_processes() {
    echo ""
    echo "==================== 训练进程 ===================="
    ps aux | grep -E "train_separated" | grep -v grep | while read line; do
        pid=$(echo $line | awk '{print $2}')
        cpu=$(echo $line | awk '{print $3}')
        mem=$(echo $line | awk '{print $4}')
        cmd=$(echo $line | awk '{for(i=11;i<=NF;i++) printf "%s ", $i; print ""}')
        
        # 提取配置文件名
        config=$(echo $cmd | grep -o "configs/[^[:space:]]*\.yaml" | head -1)
        if [ -z "$config" ]; then
            config="未知配置"
        fi
        
        printf "PID %5s | CPU: %5s%% | 内存: %5s%% | 配置: %s\n" "$pid" "$cpu" "$mem" "$config"
    done
}

# 显示训练进度
show_training_progress() {
    echo ""
    echo "==================== 训练进度 ===================="
    
    # 检查各个训练任务的最新日志
    for output_dir in outputs/stage1_*; do
        if [ -d "$output_dir/logs" ]; then
            log_dir="$output_dir/logs"
            latest_log=$(ls -t $log_dir/training_*.log 2>/dev/null | head -1)
            
            if [ -n "$latest_log" ]; then
                task_name=$(basename $output_dir)
                # 获取最新的训练进度
                progress=$(tail -10 "$latest_log" | grep -E "Epoch [0-9]+/[0-9]+" | tail -1 | grep -o "Epoch [0-9]*/[0-9]*" || echo "启动中...")
                loss=$(tail -10 "$latest_log" | grep -E "loss=[0-9]+\.[0-9]+" | tail -1 | grep -o "loss=[0-9]*\.[0-9]*" || echo "loss=N/A")
                
                printf "%-30s: %s, %s\n" "$task_name" "$progress" "$loss"
            fi
        fi
    done
}

# 计算平均GPU利用率
calculate_avg_utilization() {
    echo ""
    echo "==================== 利用率统计 ===================="
    
    local total_util=0
    local total_mem=0
    local gpu_count=0
    
    while IFS=',' read -r gpu_id name gpu_util mem_util mem_used mem_total temp; do
        gpu_util=$(echo $gpu_util | tr -d ' ')
        mem_used=$(echo $mem_used | tr -d ' ')
        mem_total=$(echo $mem_total | tr -d ' ')
        
        if [[ $gpu_util =~ ^[0-9]+$ ]] && [[ $mem_used =~ ^[0-9]+$ ]] && [[ $mem_total =~ ^[0-9]+$ ]]; then
            total_util=$((total_util + gpu_util))
            mem_percent=$((mem_used * 100 / mem_total))
            total_mem=$((total_mem + mem_percent))
            gpu_count=$((gpu_count + 1))
        fi
    done < <(nvidia-smi --query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits)
    
    if [ $gpu_count -gt 0 ]; then
        avg_gpu=$((total_util / gpu_count))
        avg_mem=$((total_mem / gpu_count))
        
        echo "平均GPU利用率: ${avg_gpu}%"
        echo "平均内存利用率: ${avg_mem}%"
        echo "活跃GPU数量: ${gpu_count}/6"
        
        # 利用率评估
        if [ $avg_gpu -gt 80 ]; then
            echo "状态: 🔥 优秀 - GPU利用率很高"
        elif [ $avg_gpu -gt 60 ]; then
            echo "状态: ⚡ 良好 - GPU利用率较高"
        elif [ $avg_gpu -gt 30 ]; then
            echo "状态: 🟡 一般 - GPU利用率中等"
        else
            echo "状态: ⚪ 较低 - GPU利用率偏低"
        fi
    fi
}

# 主监控循环
main() {
    local refresh_interval=${1:-5}  # 默认5秒刷新
    
    echo "监控间隔: ${refresh_interval}秒"
    echo "按 Ctrl+C 退出监控"
    echo ""
    
    while true; do
        clear
        echo "=========================================="
        echo "StructDiff GPU利用率监控 - $(date)"
        echo "=========================================="
        
        # 检查训练进程
        if ! check_training_processes; then
            echo ""
            echo "建议运行: ./start_all_optimized_training.sh"
            sleep $refresh_interval
            continue
        fi
        
        # 显示各种状态
        show_gpu_status
        show_training_processes
        show_training_progress
        calculate_avg_utilization
        
        echo ""
        echo "=========================================="
        echo "下次刷新: $(date -d "+${refresh_interval} seconds")"
        echo "=========================================="
        
        sleep $refresh_interval
    done
}

# 参数处理
if [ "$1" == "--help" ] || [ "$1" == "-h" ]; then
    echo "用法: $0 [刷新间隔秒数]"
    echo "示例: $0 10    # 每10秒刷新一次"
    echo "默认: $0       # 每5秒刷新一次"
    exit 0
fi

# 启动监控
main "$1"