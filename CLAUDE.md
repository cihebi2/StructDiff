# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

StructDiff 是一个基于扩散模型的肽段生成框架，整合序列和结构信息来生成高质量的功能性肽段。项目采用 PyTorch 实现，支持多种生成策略和评估方法。

## 常用命令

### 安装和环境设置
```bash
# 安装项目（开发模式）
pip install -e .

# 安装依赖
pip install -r requirements.txt

# 验证安装
python test_imports.py
```

### 训练命令
```bash
# 基础训练
python scripts/train.py --config configs/default.yaml

# 分离式训练（推荐用于大规模训练）
python scripts/train_separated.py --config configs/separated_training_production.yaml

# 带结构特征的训练
python scripts/train_peptide_esmfold.py --config configs/peptide_esmfold_config.yaml

# GPU优化训练
bash start_gpu_optimized_training.sh
```

### 生成命令
```bash
# 基础生成
python scripts/generate.py --checkpoint checkpoints/best_model.pth --num_samples 100

# 条件生成（指定肽段类型）
python scripts/generate.py --checkpoint checkpoints/best_model.pth --peptide_type antimicrobial --num_samples 100

# CFG引导生成
python scripts/generate.py --checkpoint checkpoints/best_model.pth --guidance_scale 2.0 --num_samples 100
```

### 评估命令
```bash
# 标准评估
python scripts/evaluate.py --generated results/generated.fasta --reference data/test.csv

# CPL-Diff标准评估
python scripts/cpldiff_standard_evaluation.py --config configs/default.yaml
```

### 测试命令
```bash
# 运行所有测试
pytest tests/

# 运行特定测试
python test_imports.py
python test_training_fix.py
```

## 核心架构

### 项目结构
```
structdiff/
├── models/           # 模型架构
│   ├── structdiff.py              # 主模型类
│   ├── denoise.py                 # 去噪模块
│   ├── structure_encoder.py       # 结构编码器
│   ├── cross_attention.py         # 交叉注意力
│   └── esmfold_wrapper.py         # ESMFold集成
├── diffusion/        # 扩散过程
│   ├── gaussian_diffusion.py      # 高斯扩散
│   ├── noise_schedule.py          # 噪声调度
│   └── sampling.py                # 采样策略
├── data/            # 数据处理
│   ├── dataset.py                 # 数据集类
│   └── collator.py                # 数据整理器
├── training/        # 训练逻辑
│   ├── separated_training.py      # 分离式训练
│   └── length_controller.py       # 长度控制
└── metrics/         # 评估指标
    ├── sequence_metrics.py        # 序列评估
    └── structure_metrics.py       # 结构评估
```

### 关键设计模式

1. **双流架构**：序列和结构信息通过独立编码器处理，然后通过交叉注意力融合
2. **分离式训练**：结构特征可预计算并缓存，大幅提升训练效率
3. **条件生成**：支持通过类别标签、长度约束等条件控制生成
4. **多尺度编码**：结构编码器在多个尺度上提取特征

### 配置系统

项目使用 YAML 配置文件，主要配置在 `configs/` 目录：
- `default.yaml`: 基础配置
- `separated_training_production.yaml`: 生产环境分离训练配置
- `peptide_esmfold_config.yaml`: ESMFold结构预测配置

配置优先级：命令行参数 > 配置文件 > 默认值

### 数据格式

支持的输入格式：
- FASTA: 带有标签的序列文件
- CSV: 包含 id, sequence, peptide_type 列
- 预处理的 .pkl 文件（缓存的结构特征）

### GPU内存优化

项目包含多个内存优化策略：
- 梯度累积
- 混合精度训练 (AMP)
- 结构特征预计算和缓存
- 批次大小动态调整

### 关键依赖

- PyTorch >= 2.0.0
- transformers >= 4.30.0 (ESM模型)
- fair-esm >= 2.0.0 (ESMFold)
- biopython >= 1.79 (序列处理)

## 注意事项

1. 训练前确保数据在 `data/processed/` 目录下
2. ESMFold需要较大GPU内存，建议使用至少8GB显存
3. 分离式训练可显著减少内存使用，适合大规模数据集
4. 使用 `structure_cache/` 目录缓存预计算的结构特征
5. 日志文件保存在 `logs/` 目录
6. 检查点保存在 `checkpoints/` 或 `outputs/*/checkpoints/`