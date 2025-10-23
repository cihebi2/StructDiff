#!/bin/bash

# StructDiff 第一阶段系统化训练和评估流程
# 启动12个并行实验，自动监控，完成后运行全面评估

set -e  # 出现错误时立即退出

echo "=========================================="
echo "StructDiff Stage 1 系统化训练启动"
echo "时间: $(date)"
echo "=========================================="

# 检查必要的目录和文件
echo "检查环境..."

# 检查数据目录
if [ ! -d "./data/processed" ]; then
    echo "错误: 数据目录 ./data/processed 不存在"
    exit 1
fi

# 检查结构缓存
if [ ! -d "./structure_cache_gpu45" ]; then
    echo "警告: 结构缓存目录 ./structure_cache_gpu45 不存在，将在训练时创建"
fi

# 检查训练脚本
if [ ! -f "./scripts/train_separated.py" ]; then
    echo "错误: 训练脚本 ./scripts/train_separated.py 不存在"
    exit 1
fi

# 创建必要的目录
echo "创建必要的目录..."
mkdir -p logs
mkdir -p outputs
mkdir -p systematic_evaluation_results

# 检查GPU可用性
echo "检查GPU状态..."
if ! command -v nvidia-smi &> /dev/null; then
    echo "错误: nvidia-smi 命令不可用，请检查NVIDIA驱动"
    exit 1
fi

echo "可用GPU:"
nvidia-smi --list-gpus

# 启动系统化实验
echo ""
echo "=========================================="
echo "启动12个系统化实验..."
echo "=========================================="

# 记录启动时间
start_time=$(date +%s)

# 实验配置
experiments=(
    "learning_rate_00:0,1:5e-5:32"
    "learning_rate_01:2,3:1e-4:32"
    "learning_rate_02:4,5:2e-4:32"
    "learning_rate_03:0,2:5e-4:32"
    "batch_size_04:1,3:1e-4:16"
    "batch_size_05:4,5:1e-4:16"
    "batch_size_06:0,1:1e-4:24"
    "batch_size_07:2,3:1e-4:24"
    "optimization_08:4,5:1e-4:2"
    "optimization_09:0,2:1e-4:2"
    "optimization_10:1,3:1e-4:2"
    "optimization_11:4,5:1e-4:2"
)

# 启动所有实验
pids=()
for exp_config in "${experiments[@]}"; do
    IFS=":" read -r exp_name gpu_list lr batch_size <<< "$exp_config"
    
    full_name="stage1_systematic_${exp_name}"
    config_file="configs/systematic/${full_name}.yaml"
    log_file="logs/${full_name}.log"
    
    echo "启动实验: $full_name (GPU: $gpu_list, LR: $lr, BS: $batch_size)"
    
    # 设置GPU环境变量并启动训练
    CUDA_VISIBLE_DEVICES="$gpu_list" python scripts/train_separated.py \
        --config "$config_file" \
        --output-dir "./outputs/${full_name}" \
        > "$log_file" 2>&1 &
    
    pid=$!
    pids+=($pid)
    echo "  PID: $pid"
    
    # 短暂等待避免同时启动过多进程
    sleep 2
done

echo ""
echo "所有实验已启动，PID列表: ${pids[*]}"
echo "使用以下命令监控进程状态:"
echo "  ps -f -p ${pids[*]// /,}"

# 创建监控脚本
cat > monitor_training.sh << 'EOF'
#!/bin/bash
# 监控训练进度脚本

pids=(PIDS_PLACEHOLDER)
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
EOF

# 替换PID占位符
sed -i "s/PIDS_PLACEHOLDER/${pids[*]}/g" monitor_training.sh
chmod +x monitor_training.sh

echo ""
echo "=========================================="
echo "监控和等待训练完成..."
echo "=========================================="

# 可选：启动后台监控
echo "启动后台监控脚本..."
./monitor_training.sh &
monitor_pid=$!

echo "监控脚本PID: $monitor_pid"
echo "可以随时使用 'kill $monitor_pid' 停止监控"

# 等待所有训练进程完成
echo "等待所有训练进程完成..."
for pid in "${pids[@]}"; do
    wait "$pid"
    exit_code=$?
    echo "进程 $pid 完成，退出码: $exit_code"
done

# 停止监控
kill $monitor_pid 2>/dev/null || true

# 计算总耗时
end_time=$(date +%s)
total_time=$((end_time - start_time))
hours=$((total_time / 3600))
minutes=$(((total_time % 3600) / 60))

echo ""
echo "=========================================="
echo "所有训练完成!"
echo "总耗时: ${hours}小时 ${minutes}分钟"
echo "=========================================="

# 生成训练摘要报告
echo "生成训练摘要..."
cat > training_summary.md << EOF
# StructDiff Stage 1 系统化训练摘要

## 训练概况
- 开始时间: $(date -d "@$start_time")
- 结束时间: $(date -d "@$end_time")
- 总耗时: ${hours}小时 ${minutes}分钟
- 实验数量: ${#experiments[@]}

## 实验列表
EOF

for exp_config in "${experiments[@]}"; do
    IFS=":" read -r exp_name gpu_list lr batch_size <<< "$exp_config"
    full_name="stage1_systematic_${exp_name}"
    log_file="logs/${full_name}.log"
    
    echo "### $full_name" >> training_summary.md
    echo "- GPU: $gpu_list" >> training_summary.md
    echo "- 学习率: $lr" >> training_summary.md
    echo "- 批次大小: $batch_size" >> training_summary.md
    
    if [ -f "$log_file" ]; then
        # 提取最终损失
        final_loss=$(tail -n 50 "$log_file" | grep -E "Final.*loss|Epoch.*200" | tail -n 1 || echo "未找到")
        echo "- 最终状态: $final_loss" >> training_summary.md
        
        # 检查是否有错误
        error_count=$(grep -c -i "error\|exception\|failed" "$log_file" 2>/dev/null || echo "0")
        echo "- 错误数量: $error_count" >> training_summary.md
    else
        echo "- 状态: 日志文件不存在" >> training_summary.md
    fi
    
    echo "" >> training_summary.md
done

echo "训练摘要保存到: training_summary.md"

# 启动全面评估
echo ""
echo "=========================================="
echo "启动全面评估..."
echo "=========================================="

echo "运行批量评估脚本..."
python scripts/batch_evaluate_experiments.py \
    --experiments-dir ./outputs \
    --output ./systematic_evaluation_results \
    2>&1 | tee evaluation.log

echo ""
echo "=========================================="
echo "系统化训练和评估完成!"
echo "=========================================="

echo "结果目录:"
echo "  - 训练输出: ./outputs/"
echo "  - 评估结果: ./systematic_evaluation_results/"
echo "  - 训练日志: ./logs/"
echo "  - 训练摘要: ./training_summary.md"
echo "  - 评估日志: ./evaluation.log"

echo ""
echo "查看结果:"
echo "  cat training_summary.md"
echo "  ls -la ./systematic_evaluation_results/"
echo "  cat evaluation.log"

echo ""
echo "任务完成! 🎉"