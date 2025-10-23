#!/bin/bash
##########################################
# GPU 4、5专用并行训练启动脚本
# 每块GPU运行6个实验，总计12个实验
##########################################

echo "=========================================="
echo "StructDiff Stage 1 GPU 4、5 训练启动"
echo "时间: $(date)"
echo "=========================================="

# 检查环境
echo "检查环境..."
if ! command -v nvidia-smi &> /dev/null; then
    echo "错误: nvidia-smi 未找到"
    exit 1
fi

# 创建必要的目录
mkdir -p logs
mkdir -p outputs

echo "检查GPU状态..."
nvidia-smi -i 4,5

echo ""
echo "=========================================="
echo "启动GPU 4、5上的12个系统化实验..."
echo "=========================================="

# 记录启动时间
start_time=$(date +%s)

# GPU 4上的实验配置（6个）
gpu4_experiments=(
    "learning_rate_00:5e-5:32"
    "learning_rate_01:1e-4:32" 
    "learning_rate_02:2e-4:32"
    "learning_rate_03:5e-4:32"
    "batch_size_04:1e-4:16"
    "batch_size_05:1e-4:16"
)

# GPU 5上的实验配置（6个）
gpu5_experiments=(
    "batch_size_06:1e-4:24"
    "batch_size_07:1e-4:24"
    "optimization_08:1e-4:2"
    "optimization_09:1e-4:2"
    "optimization_10:1e-4:2"
    "optimization_11:1e-4:2"
)

# 启动所有实验
pids=()

echo "启动GPU 4上的实验..."
for exp_config in "${gpu4_experiments[@]}"; do
    IFS=":" read -r exp_name lr batch_size <<< "$exp_config"
    
    full_name="stage1_systematic_${exp_name}"
    config_file="configs/systematic/${full_name}.yaml"
    log_file="logs/${full_name}.log"
    
    echo "启动实验: $full_name (GPU: 4, LR: $lr, BS: $batch_size)"
    
    # 设置GPU环境变量并启动训练
    nohup env CUDA_VISIBLE_DEVICES=4 python scripts/train_separated.py \
        --config "$config_file" \
        --output-dir "./outputs/${full_name}" \
        > "$log_file" 2>&1 &
    
    pid=$!
    pids+=($pid)
    echo "  PID: $pid"
    
    # 短暂等待避免同时启动过多进程
    sleep 3
done

echo ""
echo "启动GPU 5上的实验..."
for exp_config in "${gpu5_experiments[@]}"; do
    IFS=":" read -r exp_name lr batch_size <<< "$exp_config"
    
    full_name="stage1_systematic_${exp_name}"
    config_file="configs/systematic/${full_name}.yaml"
    log_file="logs/${full_name}.log"
    
    echo "启动实验: $full_name (GPU: 5, LR: $lr, BS: $batch_size)"
    
    # 设置GPU环境变量并启动训练
    nohup env CUDA_VISIBLE_DEVICES=5 python scripts/train_separated.py \
        --config "$config_file" \
        --output-dir "./outputs/${full_name}" \
        > "$log_file" 2>&1 &
    
    pid=$!
    pids+=($pid)
    echo "  PID: $pid"
    
    # 短暂等待避免同时启动过多进程  
    sleep 3
done

echo ""
echo "所有实验已启动，PID列表: ${pids[@]}"
echo "使用以下命令监控进程状态:"
echo "  ps -f -p ${pids[@]}"
echo ""
echo "使用以下命令监控GPU状态:"
echo "  watch -n 10 'nvidia-smi -i 4,5'"
echo ""

# 创建监控脚本
cat > monitor_gpu45.sh << 'EOF'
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
EOF

chmod +x monitor_gpu45.sh

echo "监控脚本已创建: monitor_gpu45.sh"
echo "运行 './monitor_gpu45.sh' 查看训练状态"
echo ""

# 等待30秒后显示初始状态
echo "等待30秒后显示初始状态..."
sleep 30
./monitor_gpu45.sh

echo ""
echo "=========================================="
echo "训练已开始！"
echo "✅ 12个实验在GPU 4、5上并行运行"
echo "⏱️  预计训练时间: 8-12小时"
echo "📊 运行 './monitor_gpu45.sh' 监控进度"
echo "=========================================="