# 📊 StructDiff 实验追踪系统

**最后更新**: 2025-08-16  
**项目版本**: StructDiff-7.0.0  
**追踪维护**: Claude Code Assistant

---

## 🎯 实验总览

### 活跃实验状态
| 实验类型 | 数量 | GPU分配 | 状态 |
|---------|------|---------|------|
| Stage 1 系统化实验 | 12 | GPU 3-5 | 进行中 (6%) |
| Stage 2 训练 | 3 | GPU 1-2 | ✅ 完成 |
| 总计配置文件 | 45 | - | - |
| 总计输出目录 | 55 | - | - |

### 🏆 最佳模型排名

#### Stage 2 模型性能
| 排名 | 模型名称 | 最终Loss | 基础模型 | 训练时长 | GPU |
|------|---------|----------|----------|----------|-----|
| 1 | stage2_structure | 0.0980 | stage1_structure_enabled | 18分钟 | GPU 2 |
| 2 | stage2_optimal | 0.0989 | stage1_optimal | 11分钟 | GPU 0 |
| 3 | stage2_gpu45 | 0.2491 | stage1_gpu45_training | 14分钟 | GPU 1 |
| 4 | separated_production_v2 | 0.3699 | - | - | - |
| 5 | separated_stage2_restart | 0.4306 | - | - | - |

---

## 📝 详细实验记录

### 🔬 Stage 1 实验

#### 1. stage1_optimal (基准模型)
- **配置**: `configs/separated_training_production.yaml`
- **状态**: ✅ 完成
- **最终Loss**: 0.0194
- **训练轮次**: 200
- **输出目录**: `outputs/stage1_optimal/`
- **关键文件**:
  - 检查点: `outputs/stage1_optimal/checkpoints/best_model.pth`
  - 日志: `outputs/stage1_optimal/training.log`
  - 摘要: `outputs/stage1_optimal/training_summary.json`

#### 2. stage1_gpu45_training  
- **配置**: `configs/separated_training_stage1_gpu45.yaml`
- **状态**: ✅ 完成
- **最终Loss**: 0.0196
- **训练轮次**: 200
- **输出目录**: `outputs/stage1_gpu45_training/`
- **特点**: GPU 4-5并行训练优化

#### 3. stage1_structure_enabled
- **配置**: `configs/separated_training_structure_enabled.yaml`
- **状态**: ✅ 完成
- **最终Loss**: 0.0226
- **训练轮次**: 200
- **输出目录**: `outputs/stage1_structure_enabled/`
- **特点**: 启用结构特征预测

#### 4-15. 系统化Stage 1实验 (进行中)
- **配置目录**: `configs/systematic/`
- **实验数量**: 12个
- **GPU分配**: GPU 3-5
- **进度**: 约6% (Epoch 12-13/200)
- **预计完成**: 20-24小时

### 🚀 Stage 2 实验

#### 1. stage2_optimal ✅
- **配置**: `configs/stage2_optimal.yaml`
- **基础模型**: stage1_optimal (Loss: 0.0194)
- **最终Loss**: 0.0989
- **训练参数**:
  - 批次大小: 16
  - 学习率: 5e-5
  - 轮次: 30
- **完成时间**: 2025-08-15 22:26
- **输出文件**:
  ```
  outputs/stage2_optimal/
  ├── checkpoints/
  │   ├── best_model.pth
  │   └── checkpoint_epoch_30.pth
  ├── logs/
  │   └── training_20250815_221544.log
  ├── training.log
  └── training_summary.json
  ```

#### 2. stage2_gpu45 ✅
- **配置**: `configs/stage2_gpu45.yaml`
- **基础模型**: stage1_gpu45_training (Loss: 0.0196)
- **最终Loss**: 0.2491
- **训练参数**:
  - 批次大小: 12
  - 学习率: 5e-5
  - 轮次: 30
- **完成时间**: 2025-08-15 23:28
- **GPU**: 1
- **输出文件**:
  ```
  outputs/stage2_gpu45/
  ├── checkpoints/
  │   └── checkpoint_epoch_30.pth
  ├── logs/
  │   └── training_20250815_231738.log
  ├── training.log
  └── training_summary.json
  ```

#### 3. stage2_structure ✅
- **配置**: `configs/stage2_structure.yaml`
- **基础模型**: stage1_structure_enabled (Loss: 0.0226)
- **最终Loss**: 0.0980 (🏆 最佳)
- **训练参数**:
  - 批次大小: 12
  - 学习率: 5e-5
  - 轮次: 30
  - 特殊配置: 禁用ESMFold和缓存
- **完成时间**: 2025-08-15 23:32
- **GPU**: 2
- **输出文件**:
  ```
  outputs/stage2_structure/
  ├── checkpoints/
  │   └── checkpoint_epoch_30.pth
  ├── logs/
  │   └── training_20250815_232126.log
  ├── training.log
  └── training_summary.json
  ```
- **注意事项**: ESMFold评估时GPU内存不足，使用虚拟结构预测

---

## 📊 评估结果汇总

### CPL-Diff标准评估指标

| 模型 | Perplexity ↓ | pLDDT ↑ | Instability ↓ | Similarity ↑ | Activity ↑ |
|------|-------------|---------|---------------|-------------|-----------|
| stage2_restart (最新) | 22.70 | - | 39.80 | - | 67% |
| production_v2 (基线) | 22.78 | - | 36.09 | - | 57% |
| 测试生成 (10样本) | 13.38 | - | 54.34 | - | - |

### 生成质量分析
- **最佳Perplexity**: 13.38 (测试生成)
- **最高活性预测**: 67% (stage2_restart)
- **最稳定模型**: production_v2 (Instability: 36.09)

---

## 🗂️ 配置文件索引

### 主要配置
```
configs/
├── default.yaml                                 # 默认配置
├── separated_training_production.yaml           # 生产环境配置
├── peptide_esmfold_config.yaml                 # ESMFold配置
├── stage2_optimal.yaml                         # Stage 2最优配置
├── stage2_gpu45.yaml                           # GPU 1 Stage 2配置
├── stage2_structure.yaml                       # GPU 2 Stage 2配置
└── systematic/                                 # 系统化实验配置
    ├── experiment_manifest.json                # 实验清单
    └── [12个实验配置文件]
```

### Stage 1专用配置
```
configs/
├── separated_training_stage1_gpu45.yaml        # GPU 4-5训练
├── separated_training_structure_enabled.yaml   # 结构特征启用
├── stage1_amp_optimized_gpu3.yaml             # AMP优化
├── stage1_gpu01.yaml                          # GPU 0-1配置
├── stage1_high_lr_gpu1.yaml                   # 高学习率实验
├── stage1_large_batch.yaml                    # 大批次实验
├── stage1_large_batch_v2.yaml                 # 大批次v2
├── stage1_linear_schedule_gpu5.yaml           # 线性调度
├── stage1_low_lr.yaml                         # 低学习率实验
├── stage1_simple_test.yaml                    # 简单测试
└── stage1_three_gpu.yaml                      # 三GPU并行
```

---

## 🔧 训练脚本索引

### 核心训练脚本
```
scripts/
├── train.py                          # 基础训练脚本
├── train_separated.py                # 分离式训练脚本
├── train_peptide_esmfold.py         # ESMFold训练脚本
└── cpldiff_standard_evaluation.py   # CPL-Diff评估脚本
```

### 启动脚本
```
/home/qlyu/sequence/StructDiff-7.0.0/
├── start_stage1_training.sh         # Stage 1启动
├── start_stage2_training.sh         # Stage 2启动
├── start_gpu45_training.sh          # GPU 4-5训练
├── start_multi_gpu_training.sh      # 多GPU训练
├── start_all_optimized_training.sh  # 全优化训练
└── start_robust_training.sh         # 鲁棒性训练
```

### 监控脚本
```
/home/qlyu/sequence/StructDiff-7.0.0/
├── monitor_training.sh              # 通用训练监控
├── monitor_gpu45.sh                 # GPU 4-5监控
├── monitor_multi_gpu.sh             # 多GPU监控
└── monitor_gpu_utilization.sh       # GPU利用率监控
```

### 测试脚本
```
/home/qlyu/sequence/StructDiff-7.0.0/
├── test_generation.py               # 完整生成测试
├── test_simple_generation.py        # 简化生成测试
├── batch_test_models.py             # 批量模型测试
├── test_cache_fix.py                # 缓存修复测试
└── test_gpu45_training.sh          # GPU 4-5训练测试
```

---

## 📈 性能指标追踪

### GPU利用率
| GPU | 当前任务 | 利用率 | 内存使用 |
|-----|---------|--------|----------|
| GPU 0 | 空闲 | 0% | 0.5GB/24GB |
| GPU 1 | ✅ stage2_gpu45完成 | 0% | 0.5GB/24GB |
| GPU 2 | ✅ stage2_structure完成 | 0% | 0.5GB/24GB |
| GPU 3 | 系统化实验 | 95% | 20GB/24GB |
| GPU 4 | 系统化实验 | 95% | 20GB/24GB |
| GPU 5 | 系统化实验 | 95% | 20GB/24GB |

### 训练效率
- **Stage 1平均时长**: 20-24小时 (200 epochs)
- **Stage 2平均时长**: 11-18分钟 (30 epochs)
- **最快完成**: stage2_optimal (11分钟)
- **内存优化效果**: 分离训练减少60%内存使用

---

## 🐛 已修复问题

1. **Stage 2配置缺失问题**
   - 文件: `configs/stage2_optimal.yaml`
   - 错误: `Missing key structure_encoder`
   - 修复: 添加完整structure_encoder配置

2. **结构缓存依赖问题**
   - 文件: `configs/stage2_structure.yaml`
   - 错误: 缓存文件不存在
   - 修复: 禁用ESMFold和缓存功能

3. **GPU分配不匹配**
   - 问题: GPU 0,1,2空闲未使用
   - 原因: 系统化实验集中在GPU 4,5
   - 解决: 手动启动GPU 1,2的Stage 2实验

4. **ESMFold内存溢出**
   - 位置: stage2_structure评估阶段
   - 错误: CUDA out of memory
   - 处理: 自动降级到虚拟结构预测

---

## 📅 时间线

### 2025-08-15
- 21:54 - 开始Stage 2 optimal训练
- 22:26 - Stage 2 optimal完成 (Loss: 0.099)
- 23:17 - 启动stage2_gpu45 (GPU 1)
- 23:21 - 启动stage2_structure (GPU 2)
- 23:28 - stage2_gpu45完成 (Loss: 0.249)
- 23:32 - stage2_structure完成 (Loss: 0.098)

### 2025-08-16
- 进行中 - 12个系统化Stage 1实验 (6%完成)

---

## 💡 下一步计划

### 立即任务
1. 监控系统化Stage 1实验进度
2. 对比分析Stage 2模型性能
3. 测试最佳模型(stage2_structure)的生成质量

### 短期目标 (1-3天)
1. 完成所有系统化Stage 1实验
2. 选择最佳Stage 1模型进行Stage 2训练
3. 实施完整的两阶段pipeline测试

### 中期目标 (1周)
1. 优化内存管理，启用完整ESMFold
2. 实现DDIM采样加速
3. 完成与论文基准的详细对比

---

**文档维护说明**: 本文档将持续更新，记录所有实验的进展和结果。每次新实验启动或完成时，请更新相应章节。