#!/bin/bash
##########################################
# 顺序批次训练监控脚本
# 实时监控当前批次的训练进度
##########################################

echo "=========================================="
echo "StructDiff 顺序批次训练监控"
echo "时间: $(date)"
echo "=========================================="

# 检查状态文件
status_file="checkpoints/sequential/training_status.txt"
if [ -f "$status_file" ]; then
    echo ""
    echo "=== 训练历史 ==="
    cat "$status_file"
fi

echo ""
echo "=== 当前运行的训练进程 ==="
pids=($(ps aux | grep "train_separated.py" | grep -v grep | awk '{print $2}'))
if [ ${#pids[@]} -eq 0 ]; then
    echo "❌ 没有发现运行中的训练进程"
else
    echo "✅ 发现 ${#pids[@]} 个运行中的训练进程"
    for pid in "${pids[@]}"; do
        # 获取进程详情
        if ps -p $pid > /dev/null; then
            cmd=$(ps -p $pid -o cmd --no-headers)
            etime=$(ps -p $pid -o etime --no-headers)
            
            # 提取实验名称
            if [[ $cmd =~ outputs/([^ ]+) ]]; then
                exp_name="${BASH_REMATCH[1]}"
            else
                exp_name="未知"
            fi
            
            echo "  PID: $pid | 实验: $exp_name | 运行时间: $etime"
        fi
    done
fi

echo ""
echo "=== GPU 4、5 使用情况 ==="
nvidia-smi -i 4,5 --format=csv --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu | column -t -s,

echo ""
echo "=== 当前批次训练进度 ==="

# 查找正在运行的实验日志
running_logs=()
for pid in "${pids[@]}"; do
    if ps -p $pid > /dev/null; then
        cmd=$(ps -p $pid -o cmd --no-headers)
        if [[ $cmd =~ stage1_systematic_([^ ]+) ]]; then
            exp_name="stage1_systematic_${BASH_REMATCH[1]}"
            log_file="logs/${exp_name}.log"
            if [ -f "$log_file" ]; then
                running_logs+=("$log_file")
            fi
        fi
    fi
done

if [ ${#running_logs[@]} -eq 0 ]; then
    echo "没有找到活跃的训练日志"
else
    for log in "${running_logs[@]}"; do
        name=$(basename "$log" .log)
        echo ""
        echo "--- $name ---"
        
        # 获取最新的epoch信息
        epoch_info=$(tail -100 "$log" | grep -E "Epoch [0-9]+/" | tail -1)
        if [ -n "$epoch_info" ]; then
            echo "进度: $epoch_info"
        fi
        
        # 获取最新的loss信息
        loss_info=$(tail -50 "$log" | grep -E "Loss = [0-9]" | tail -1)
        if [ -n "$loss_info" ]; then
            echo "最新: $loss_info"
        fi
        
        # 检查是否有错误
        error_count=$(tail -1000 "$log" | grep -c "Error\|ERROR\|错误")
        if [ $error_count -gt 0 ]; then
            echo "⚠️ 发现 $error_count 个错误信息"
        fi
    done
fi

echo ""
echo "=== 已完成的实验 ==="
completed_count=0
for exp in learning_rate_{00..03} batch_size_{04..07} optimization_{08..11}; do
    full_name="stage1_systematic_${exp}"
    output_dir="outputs/${full_name}"
    
    # 检查是否有checkpoint
    if [ -d "$output_dir/checkpoints" ] && [ "$(ls -A $output_dir/checkpoints 2>/dev/null)" ]; then
        latest_ckpt=$(ls -t "$output_dir/checkpoints" 2>/dev/null | head -1)
        echo "✅ $exp - 最新checkpoint: $latest_ckpt"
        ((completed_count++))
    fi
done
echo "总计完成: $completed_count/12"

echo ""
echo "=== 磁盘空间 ==="
df -h . | tail -1 | awk '{print "使用: "$3" / "$2" ("$5")"}'

echo ""
echo "=== 下次检查时间 ==="
echo "$(date -d '+2 minutes')"
echo ""
echo "提示: 使用 'watch -n 60 ./monitor_sequential.sh' 持续监控"
echo "=========================================="