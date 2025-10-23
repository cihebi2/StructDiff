#!/bin/bash
##########################################
# GPU 4、5 顺序批次训练脚本
# 每批运行2个实验，共6批完成12个实验
# 避免系统过载，确保稳定训练
##########################################

echo "=========================================="
echo "StructDiff Stage 1 顺序批次训练"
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
mkdir -p checkpoints/sequential

# 定义所有实验批次
declare -a batch_names=(
    "批次1: 学习率对比 5e-5 vs 1e-4"
    "批次2: 学习率对比 2e-4 vs 5e-4"
    "批次3: 批次大小对比 16 (两组)"
    "批次4: 批次大小对比 24 (两组)"
    "批次5: 优化策略对比 (前两组)"
    "批次6: 优化策略对比 (后两组)"
)

# 定义每批的实验配置 [GPU4实验:GPU5实验]
declare -a batch_configs=(
    "learning_rate_00:learning_rate_01"
    "learning_rate_02:learning_rate_03"
    "batch_size_04:batch_size_05"
    "batch_size_06:batch_size_07"
    "optimization_08:optimization_09"
    "optimization_10:optimization_11"
)

# 训练状态文件
status_file="checkpoints/sequential/training_status.txt"
echo "训练开始时间: $(date)" > "$status_file"

# 函数：清理GPU内存
cleanup_gpu() {
    echo "清理GPU内存..."
    # 杀死残留的Python进程
    pkill -f "train_separated.py" 2>/dev/null
    sleep 5
    # 显示GPU状态
    nvidia-smi -i 4,5
}

# 函数：等待训练完成
wait_for_training() {
    local pid1=$1
    local pid2=$2
    local batch_name=$3
    local max_wait_hours=8
    local max_wait_seconds=$((max_wait_hours * 3600))
    local start_time=$(date +%s)
    
    echo "等待 $batch_name 完成..."
    echo "PID: $pid1 (GPU 4), $pid2 (GPU 5)"
    echo "最大等待时间: ${max_wait_hours}小时"
    
    while true; do
        current_time=$(date +%s)
        elapsed=$((current_time - start_time))
        
        # 检查是否超时
        if [ $elapsed -gt $max_wait_seconds ]; then
            echo "⚠️ 训练超时，强制终止"
            kill -9 $pid1 $pid2 2>/dev/null
            return 1
        fi
        
        # 检查进程是否还在运行
        if ! kill -0 $pid1 2>/dev/null && ! kill -0 $pid2 2>/dev/null; then
            echo "✅ $batch_name 已完成"
            return 0
        fi
        
        # 每5分钟输出一次状态
        if [ $((elapsed % 300)) -eq 0 ]; then
            hours=$((elapsed / 3600))
            minutes=$(((elapsed % 3600) / 60))
            echo "  运行时间: ${hours}小时${minutes}分钟"
            
            # 显示GPU使用情况
            echo "  GPU状态:"
            nvidia-smi -i 4,5 --format=csv,noheader --query-gpu=index,utilization.gpu,memory.used
        fi
        
        sleep 30
    done
}

# 函数：运行单个批次
run_batch() {
    local batch_idx=$1
    local batch_name="${batch_names[$batch_idx]}"
    local batch_config="${batch_configs[$batch_idx]}"
    
    IFS=":" read -r exp1 exp2 <<< "$batch_config"
    
    echo ""
    echo "=========================================="
    echo "开始 $batch_name"
    echo "实验1: $exp1 (GPU 4)"
    echo "实验2: $exp2 (GPU 5)"
    echo "时间: $(date)"
    echo "=========================================="
    
    # 记录批次开始
    echo "批次$((batch_idx+1))开始: $(date) - $batch_name" >> "$status_file"
    
    # 清理GPU
    cleanup_gpu
    
    # 启动GPU 4上的实验
    full_name1="stage1_systematic_${exp1}"
    config_file1="configs/systematic/${full_name1}.yaml"
    log_file1="logs/${full_name1}.log"
    
    echo "启动: $full_name1 (GPU 4)"
    nohup env CUDA_VISIBLE_DEVICES=4 python scripts/train_separated.py \
        --config "$config_file1" \
        --output-dir "./outputs/${full_name1}" \
        > "$log_file1" 2>&1 &
    pid1=$!
    
    # 等待一下避免同时启动
    sleep 10
    
    # 启动GPU 5上的实验
    full_name2="stage1_systematic_${exp2}"
    config_file2="configs/systematic/${full_name2}.yaml"
    log_file2="logs/${full_name2}.log"
    
    echo "启动: $full_name2 (GPU 5)"
    nohup env CUDA_VISIBLE_DEVICES=5 python scripts/train_separated.py \
        --config "$config_file2" \
        --output-dir "./outputs/${full_name2}" \
        > "$log_file2" 2>&1 &
    pid2=$!
    
    # 等待训练完成
    if wait_for_training $pid1 $pid2 "$batch_name"; then
        echo "✅ $batch_name 成功完成"
        echo "批次$((batch_idx+1))完成: $(date) - $batch_name [成功]" >> "$status_file"
        
        # 检查日志末尾
        echo "--- $full_name1 最终状态 ---"
        tail -5 "$log_file1" | grep -E "完成|Loss|Error" || echo "无特殊信息"
        echo "--- $full_name2 最终状态 ---"
        tail -5 "$log_file2" | grep -E "完成|Loss|Error" || echo "无特殊信息"
        
        return 0
    else
        echo "❌ $batch_name 训练失败或超时"
        echo "批次$((batch_idx+1))失败: $(date) - $batch_name [失败/超时]" >> "$status_file"
        return 1
    fi
}

# 主训练循环
echo ""
echo "=========================================="
echo "开始顺序批次训练"
echo "总批次数: 6"
echo "每批2个实验，预计每批8小时"
echo "=========================================="

total_start_time=$(date +%s)
successful_batches=0
failed_batches=0

for i in {0..5}; do
    if run_batch $i; then
        ((successful_batches++))
    else
        ((failed_batches++))
        echo "⚠️ 批次$((i+1))失败，继续下一批..."
    fi
    
    # 批次间休息
    if [ $i -lt 5 ]; then
        echo "批次间休息60秒..."
        sleep 60
    fi
done

# 训练总结
total_end_time=$(date +%s)
total_elapsed=$((total_end_time - total_start_time))
total_hours=$((total_elapsed / 3600))
total_minutes=$(((total_elapsed % 3600) / 60))

echo ""
echo "=========================================="
echo "训练完成总结"
echo "=========================================="
echo "总用时: ${total_hours}小时${total_minutes}分钟"
echo "成功批次: $successful_batches/6"
echo "失败批次: $failed_batches/6"
echo ""
echo "训练状态记录: $status_file"
echo ""

# 生成最终报告
report_file="checkpoints/sequential/training_report_$(date +%Y%m%d_%H%M%S).txt"
{
    echo "StructDiff Stage 1 顺序批次训练报告"
    echo "生成时间: $(date)"
    echo ""
    echo "训练统计:"
    echo "- 总批次: 6"
    echo "- 成功: $successful_batches"
    echo "- 失败: $failed_batches"
    echo "- 总用时: ${total_hours}小时${total_minutes}分钟"
    echo ""
    echo "批次详情:"
    cat "$status_file"
    echo ""
    echo "实验输出目录:"
    ls -la outputs/stage1_systematic_* 2>/dev/null || echo "无输出文件"
} > "$report_file"

echo "详细报告已保存: $report_file"
echo ""
echo "=========================================="
echo "全部训练任务完成！"
echo "=========================================="