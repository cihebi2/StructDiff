# 📁 输出文件索引

**项目**: StructDiff-7.0.0  
**输出目录**: `/home/qlyu/sequence/StructDiff-7.0.0/outputs/`  
**最后更新**: 2025-08-16

---

## 🗂️ 目录结构说明

每个实验输出目录遵循以下标准结构：

```
outputs/
└── {experiment_name}/
    ├── checkpoints/              # 模型检查点
    │   ├── best_model.pth       # 最佳模型
    │   ├── checkpoint_epoch_N.pth # 特定轮次检查点
    │   └── latest_model.pth     # 最新模型
    ├── logs/                     # 详细日志
    │   └── training_YYYYMMDD_HHMMSS.log
    ├── evaluations/              # 评估结果
    │   ├── evaluation_stage1.json
    │   └── evaluation_stage2.json
    ├── generations/              # 生成样本
    │   └── samples_epoch_N.fasta
    ├── training.log             # 主训练日志
    └── training_summary.json    # 训练摘要
```

---

## 🎯 关键实验输出

### ✅ 已完成实验

#### 1. stage2_optimal (最佳Stage 2)
```
outputs/stage2_optimal/
├── checkpoints/
│   ├── best_model.pth (156MB)
│   └── checkpoint_epoch_30.pth (156MB)
├── logs/
│   └── training_20250815_221544.log (2.1MB)
├── training.log (2.1MB)
└── training_summary.json
```
**关键指标**: Loss=0.0989

#### 2. stage2_structure (最低Loss)
```
outputs/stage2_structure/
├── checkpoints/
│   └── checkpoint_epoch_30.pth (156MB)
├── logs/
│   └── training_20250815_232126.log (1.8MB)
├── training.log (1.8MB)
└── training_summary.json
```
**关键指标**: Loss=0.0980 🏆

#### 3. stage2_gpu45
```
outputs/stage2_gpu45/
├── checkpoints/
│   └── checkpoint_epoch_30.pth (156MB)
├── logs/
│   └── training_20250815_231738.log (1.9MB)
├── training.log (1.9MB)
└── training_summary.json
```
**关键指标**: Loss=0.2491

#### 4. stage1_optimal (基准Stage 1)
```
outputs/stage1_optimal/
├── checkpoints/
│   ├── best_model.pth (124MB)
│   └── checkpoint_epoch_200.pth (124MB)
├── training.log (8.3MB)
└── training_summary.json
```
**关键指标**: Loss=0.0194

#### 5. stage1_gpu45_training
```
outputs/stage1_gpu45_training/
├── checkpoints/
│   └── best_model.pth (124MB)
├── training.log (7.9MB)
└── training_summary.json
```
**关键指标**: Loss=0.0196

#### 6. stage1_structure_enabled
```
outputs/stage1_structure_enabled/
├── checkpoints/
│   └── best_model.pth (142MB)
├── training.log (8.1MB)
└── training_summary.json
```
**关键指标**: Loss=0.0226

### 🔄 进行中的实验

#### 系统化实验 (12个)
```
outputs/systematic_batch_size_16/
outputs/systematic_batch_size_32/
outputs/systematic_batch_size_64/
outputs/systematic_lr_1e-4/
outputs/systematic_lr_5e-4/
outputs/systematic_lr_1e-3/
outputs/systematic_cosine_schedule/
outputs/systematic_linear_schedule/
outputs/systematic_warmup_5/
outputs/systematic_warmup_10/
outputs/systematic_amp_enabled/
outputs/systematic_grad_accum_4/
```
**当前进度**: ~6% (Epoch 12-13/200)

---

## 📊 模型检查点索引

### 最佳模型路径
| 模型类型 | 路径 | 大小 | Loss |
|---------|------|------|------|
| **Stage 2最佳** | `outputs/stage2_structure/checkpoints/checkpoint_epoch_30.pth` | 156MB | 0.0980 |
| **Stage 1最佳** | `outputs/stage1_optimal/checkpoints/best_model.pth` | 124MB | 0.0194 |
| **完整Pipeline** | 需组合Stage 1+Stage 2 | - | - |

### 可用于继续训练的检查点
```python
# Stage 1检查点（可作为Stage 2的基础）
stage1_checkpoints = [
    "outputs/stage1_optimal/checkpoints/best_model.pth",
    "outputs/stage1_gpu45_training/checkpoints/best_model.pth",
    "outputs/stage1_structure_enabled/checkpoints/best_model.pth"
]

# Stage 2检查点（已完成训练）
stage2_checkpoints = [
    "outputs/stage2_structure/checkpoints/checkpoint_epoch_30.pth",
    "outputs/stage2_optimal/checkpoints/best_model.pth",
    "outputs/stage2_gpu45/checkpoints/checkpoint_epoch_30.pth"
]
```

---

## 📝 日志文件索引

### 主要训练日志
```
outputs/stage2_optimal/training.log          # Stage 2最优训练日志
outputs/stage2_structure/training.log        # Stage 2结构训练日志
outputs/stage1_optimal/training.log          # Stage 1基准训练日志
```

### 详细时间戳日志
```
outputs/*/logs/training_*.log                # 带时间戳的详细日志
```

---

## 📈 评估结果位置

### CPL-Diff评估
```
evaluation_results/
├── cpldiff_standard_demo.json              # 标准评估结果
└── cpldiff_standard_demo_summary.txt       # 评估摘要
```

### 批量测试结果
```
results/
├── generations/
│   └── simple_test.fasta                   # 生成的序列
├── evaluations/
│   └── simple_test/
│       ├── cpldiff_standard_demo.json
│       └── cpldiff_standard_demo_summary.txt
└── batch_tests/
    └── comparison_report_*.json            # 批量对比报告
```

---

## 🔍 快速访问命令

### 查看最新训练状态
```bash
tail -f outputs/*/training.log
```

### 获取所有完成的模型
```bash
find outputs -name "best_model.pth" -o -name "checkpoint_epoch_*.pth"
```

### 查看训练摘要
```bash
for f in outputs/*/training_summary.json; do
    echo "=== $(dirname $f) ==="
    cat $f | python -m json.tool | head -20
done
```

### 比较模型大小
```bash
ls -lh outputs/*/checkpoints/*.pth | sort -k5 -h
```

---

## 🗄️ 存储统计

### 总存储使用
- **检查点文件**: ~3.2GB
- **日志文件**: ~156MB
- **评估结果**: ~24MB
- **总计**: ~3.4GB

### 大文件列表 (>100MB)
```
156MB  outputs/stage2_optimal/checkpoints/best_model.pth
156MB  outputs/stage2_optimal/checkpoints/checkpoint_epoch_30.pth
156MB  outputs/stage2_structure/checkpoints/checkpoint_epoch_30.pth
156MB  outputs/stage2_gpu45/checkpoints/checkpoint_epoch_30.pth
124MB  outputs/stage1_optimal/checkpoints/best_model.pth
124MB  outputs/stage1_gpu45_training/checkpoints/best_model.pth
142MB  outputs/stage1_structure_enabled/checkpoints/best_model.pth
```

---

## 🔄 清理建议

### 可安全删除的文件
```bash
# 删除中间检查点（保留best和final）
find outputs -name "checkpoint_epoch_[0-9]*.pth" \
    ! -name "checkpoint_epoch_30.pth" \
    ! -name "checkpoint_epoch_200.pth" \
    -delete

# 删除旧日志
find outputs -name "*.log" -mtime +7 -delete
```

### 归档命令
```bash
# 归档完成的实验
tar -czf completed_experiments_$(date +%Y%m%d).tar.gz \
    outputs/stage2_*/  \
    outputs/stage1_optimal/ \
    outputs/stage1_gpu45_training/ \
    outputs/stage1_structure_enabled/
```

---

## 📌 重要说明

1. **检查点兼容性**: Stage 1和Stage 2检查点格式不同，需要专门的加载代码
2. **内存考虑**: 加载完整模型需要至少8GB GPU内存
3. **备份策略**: 建议定期备份best_model.pth和training_summary.json
4. **清理策略**: 保留最佳模型和最终检查点，可删除中间检查点以节省空间

---

**维护者**: Claude Code Assistant  
**更新频率**: 每次实验完成后更新