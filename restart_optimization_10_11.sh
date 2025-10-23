#!/bin/bash
# 重启 optimization_10 和 optimization_11 实验训练脚本
# 这两个实验在批次6中未能执行，需要单独完成

echo "========================================"
echo "重启 Optimization 10 & 11 训练"
echo "开始时间: $(date)"
echo "使用 GPU: 4, 5"
echo "========================================"

# 设置基础路径
BASE_DIR="/home/qlyu/sequence/StructDiff-7.0.0"
cd "$BASE_DIR"

# 创建状态文件
STATUS_FILE="$BASE_DIR/checkpoints/restart_optimization_status.txt"
echo "重启训练开始: $(date)" > "$STATUS_FILE"

# 定义实验配置
declare -A experiments=(
    ["optimization_10"]="stage1_systematic_optimization_10"
    ["optimization_11"]="stage1_systematic_optimization_11"
)

# 定义GPU分配
declare -A gpu_assignment=(
    ["optimization_10"]="4"
    ["optimization_11"]="5"
)

# 清理GPU内存函数
cleanup_gpu() {
    echo "清理GPU内存..."
    nvidia-smi --gpu-reset -i 4,5 2>/dev/null || true
    sleep 5
}

# 检查并终止残留进程
cleanup_processes() {
    echo "检查并清理残留进程..."
    pids=$(ps aux | grep "train_separated.py" | grep -E "(optimization_10|optimization_11)" | grep -v grep | awk '{print $2}')
    if [ ! -z "$pids" ]; then
        echo "发现残留进程: $pids"
        for pid in $pids; do
            kill -9 $pid 2>/dev/null || true
        done
        sleep 3
    fi
}

# 监控训练进度
monitor_training() {
    local exp_name=$1
    local log_file=$2
    local pid=$3
    
    while kill -0 $pid 2>/dev/null; do
        if [ -f "$log_file" ]; then
            # 获取最新进度
            last_epoch=$(grep -o "Epoch [0-9]*" "$log_file" | tail -1 | awk '{print $2}')
            last_loss=$(grep "Loss =" "$log_file" | tail -1 | grep -o "Loss = [0-9.]*" | awk '{print $3}')
            
            if [ ! -z "$last_epoch" ]; then
                echo "[$(date '+%H:%M:%S')] $exp_name - Epoch: $last_epoch, Loss: $last_loss"
            fi
        fi
        sleep 300  # 每5分钟检查一次
    done
}

# 主训练函数
run_training() {
    local exp_name=$1
    local full_name=${experiments[$exp_name]}
    local gpu_id=${gpu_assignment[$exp_name]}
    local config_file="$BASE_DIR/configs/${exp_name}_restart.yaml"
    local output_dir="$BASE_DIR/outputs/${full_name}"
    local log_file="$BASE_DIR/logs/${full_name}_restart.log"
    
    echo ""
    echo "----------------------------------------"
    echo "启动实验: $exp_name"
    echo "GPU: $gpu_id"
    echo "配置文件: $config_file"
    echo "输出目录: $output_dir"
    echo "日志文件: $log_file"
    echo "----------------------------------------"
    
    # 检查checkpoint是否存在
    checkpoint_dir="$output_dir/checkpoints"
    if [ -d "$checkpoint_dir" ] && [ "$(ls -A $checkpoint_dir)" ]; then
        echo "发现checkpoint，将从断点恢复训练"
        latest_checkpoint=$(ls -t "$checkpoint_dir"/checkpoint_epoch_*.pth 2>/dev/null | head -1)
        if [ ! -z "$latest_checkpoint" ]; then
            echo "使用checkpoint: $latest_checkpoint"
        fi
    else
        echo "警告：未找到checkpoint，将从头开始训练"
    fi
    
    # 启动训练
    echo "启动训练进程..."
    nohup env CUDA_VISIBLE_DEVICES=$gpu_id python scripts/train_separated.py \
        --config "$config_file" \
        --output-dir "$output_dir" \
        > "$log_file" 2>&1 &
    
    local pid=$!
    echo "$exp_name PID: $pid"
    
    # 记录到状态文件
    echo "$exp_name 启动: $(date) - PID: $pid" >> "$STATUS_FILE"
    
    return $pid
}

# 清理环境
echo "步骤1: 清理环境"
cleanup_processes
cleanup_gpu

# 并行启动两个实验
echo ""
echo "步骤2: 启动训练任务"

# 启动 optimization_10
run_training "optimization_10"
pid_10=$!

sleep 10

# 启动 optimization_11
run_training "optimization_11"
pid_11=$!

echo ""
echo "========================================"
echo "两个训练任务已启动"
echo "optimization_10 PID: $pid_10"
echo "optimization_11 PID: $pid_11"
echo "========================================"

# 后台监控进程
{
    # 监控两个训练进程
    monitor_training "optimization_10" "$BASE_DIR/logs/stage1_systematic_optimization_10_restart.log" $pid_10 &
    monitor_10_pid=$!
    
    monitor_training "optimization_11" "$BASE_DIR/logs/stage1_systematic_optimization_11_restart.log" $pid_11 &
    monitor_11_pid=$!
    
    # 等待两个训练完成
    wait $pid_10
    status_10=$?
    echo "optimization_10 完成，退出码: $status_10" >> "$STATUS_FILE"
    
    wait $pid_11
    status_11=$?
    echo "optimization_11 完成，退出码: $status_11" >> "$STATUS_FILE"
    
    # 终止监控进程
    kill $monitor_10_pid 2>/dev/null || true
    kill $monitor_11_pid 2>/dev/null || true
    
    # 生成最终报告
    echo ""
    echo "========================================"
    echo "训练完成报告"
    echo "完成时间: $(date)"
    echo "========================================"
    
    # 检查训练结果
    for exp_name in "optimization_10" "optimization_11"; do
        full_name=${experiments[$exp_name]}
        summary_file="$BASE_DIR/outputs/${full_name}/training_summary.json"
        
        echo ""
        echo "$exp_name 结果:"
        if [ -f "$summary_file" ]; then
            python3 -c "
import json
with open('$summary_file', 'r') as f:
    data = json.load(f)
    stage2 = data.get('stage2', {})
    print(f'  Stage 2 Final Loss: {stage2.get(\"final_loss\", \"N/A\")}')
    print(f'  Stage 2 Best Val Loss: {stage2.get(\"best_val_loss\", \"N/A\")}')
    print(f'  Stage 2 Epochs: {stage2.get(\"total_epochs\", 0)}')
"
        else
            echo "  未找到训练摘要文件"
        fi
    done
    
    echo ""
    echo "详细状态记录: $STATUS_FILE"
    echo "========================================"
    echo "所有任务完成！"
    echo "========================================"
} &

echo ""
echo "训练已在后台启动，使用以下命令监控："
echo "  查看GPU状态: nvidia-smi -i 4,5"
echo "  查看进程: ps aux | grep optimization_1[01]"
echo "  查看日志: tail -f logs/stage1_systematic_optimization_10_restart.log"
echo "  查看状态: cat $STATUS_FILE"