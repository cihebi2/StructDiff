#!/usr/bin/env python3
"""
完整数据集的结构特征预计算脚本
处理mulit_peptide_train.csv和mulit_peptide_val.csv中的所有序列
支持断点续传和进度保存
"""

import os
import sys
import torch
import pandas as pd
import numpy as np
import pickle
import hashlib
from tqdm import tqdm
import logging
from pathlib import Path
import gc
import time
import json
from datetime import datetime, timedelta
import argparse

# 设置环境变量
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True,max_split_size_mb:128'

# 添加项目路径
sys.path.append('/home/qlyu/sequence/StructDiff-7.0.0')

from structdiff.models.esmfold_wrapper import ESMFoldWrapper

# 配置日志
log_file = f'structure_precompute_full_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class FullDatasetStructureCache:
    """完整数据集的结构特征缓存管理器"""
    
    def __init__(self, cache_dir="./structure_cache_full", checkpoint_dir="./cache_checkpoints"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.disk_cache_index = {}
        self.processed_sequences = set()
        self.failed_sequences = []
        self.stats = {
            'total_processed': 0,
            'successful': 0,
            'failed': 0,
            'skipped': 0,
            'start_time': time.time()
        }
        
        # 加载检查点（如果存在）
        self.load_checkpoint()
    
    def get_sequence_hash(self, sequence):
        """获取序列的哈希值作为缓存键"""
        return hashlib.md5(sequence.encode()).hexdigest()
    
    def get_cache_file_path(self, seq_hash):
        """获取缓存文件路径"""
        subdir = seq_hash[:2]
        cache_subdir = self.cache_dir / subdir
        cache_subdir.mkdir(exist_ok=True)
        return cache_subdir / f"{seq_hash}.pkl"
    
    def save_checkpoint(self):
        """保存当前进度到检查点"""
        checkpoint_file = self.checkpoint_dir / "progress.json"
        checkpoint_data = {
            'processed_sequences': list(self.processed_sequences),
            'failed_sequences': self.failed_sequences,
            'stats': self.stats,
            'disk_cache_index': self.disk_cache_index
        }
        with open(checkpoint_file, 'w') as f:
            json.dump(checkpoint_data, f, indent=2)
        logger.info(f"进度已保存到检查点: {checkpoint_file}")
    
    def load_checkpoint(self):
        """加载检查点恢复进度"""
        checkpoint_file = self.checkpoint_dir / "progress.json"
        if checkpoint_file.exists():
            with open(checkpoint_file, 'r') as f:
                checkpoint_data = json.load(f)
            self.processed_sequences = set(checkpoint_data['processed_sequences'])
            self.failed_sequences = checkpoint_data['failed_sequences']
            self.stats = checkpoint_data['stats']
            self.disk_cache_index = checkpoint_data['disk_cache_index']
            logger.info(f"从检查点恢复进度: 已处理 {len(self.processed_sequences)} 个序列")
            return True
        return False
    
    def save_disk_index(self):
        """保存磁盘缓存索引"""
        index_file = self.cache_dir / "cache_index.json"
        with open(index_file, 'w') as f:
            json.dump(self.disk_cache_index, f, indent=2)
        logger.info(f"缓存索引已保存: {len(self.disk_cache_index)} 个条目")
    
    def save_cached_structure(self, sequence, structure_features):
        """保存结构特征到缓存"""
        seq_hash = self.get_sequence_hash(sequence)
        cache_file = self.get_cache_file_path(seq_hash)
        
        # 确保所有张量都在CPU上
        cpu_features = {}
        for key, value in structure_features.items():
            if isinstance(value, torch.Tensor):
                cpu_features[key] = value.cpu()
            else:
                cpu_features[key] = value
        
        # 保存到磁盘
        with open(cache_file, 'wb') as f:
            pickle.dump(cpu_features, f)
        
        # 更新索引
        self.disk_cache_index[seq_hash] = str(cache_file)
        self.processed_sequences.add(sequence)
        self.stats['successful'] += 1
    
    def is_processed(self, sequence):
        """检查序列是否已处理"""
        return sequence in self.processed_sequences or \
               self.get_sequence_hash(sequence) in self.disk_cache_index

def precompute_structures(train_file, val_file, cache_manager, batch_size=100, checkpoint_every=500):
    """预计算所有序列的结构特征"""
    
    # 加载数据
    logger.info(f"加载训练数据: {train_file}")
    train_df = pd.read_csv(train_file)
    logger.info(f"训练集大小: {len(train_df)} 个序列")
    
    logger.info(f"加载验证数据: {val_file}")
    val_df = pd.read_csv(val_file)
    logger.info(f"验证集大小: {len(val_df)} 个序列")
    
    # 合并所有序列
    all_sequences = list(train_df['sequence'].unique()) + list(val_df['sequence'].unique())
    all_sequences = list(set(all_sequences))  # 去重
    total_sequences = len(all_sequences)
    logger.info(f"总共需要处理 {total_sequences} 个唯一序列")
    
    # 过滤已处理的序列
    sequences_to_process = [seq for seq in all_sequences if not cache_manager.is_processed(seq)]
    logger.info(f"跳过 {total_sequences - len(sequences_to_process)} 个已处理序列")
    logger.info(f"需要处理 {len(sequences_to_process)} 个新序列")
    
    if not sequences_to_process:
        logger.info("所有序列已处理完成！")
        return
    
    # 初始化ESMFold
    logger.info("初始化ESMFold模型...")
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    esmfold = ESMFoldWrapper(device=device)
    
    if not esmfold.available:
        logger.error("ESMFold模型不可用！")
        return
    
    # 处理序列
    start_time = time.time()
    processed_count = len(cache_manager.processed_sequences)
    
    with tqdm(total=len(sequences_to_process), desc="预计算结构特征") as pbar:
        for i in range(0, len(sequences_to_process), batch_size):
            batch_sequences = sequences_to_process[i:i+batch_size]
            batch_start = time.time()
            
            # 处理批次
            for seq_idx, sequence in enumerate(batch_sequences):
                try:
                    # 预测结构
                    structure_features = esmfold.predict_structure(sequence)
                    
                    if structure_features is not None:
                        # 保存到缓存
                        cache_manager.save_cached_structure(sequence, structure_features)
                        processed_count += 1
                    else:
                        logger.warning(f"序列预测失败: {sequence[:30]}...")
                        cache_manager.failed_sequences.append(sequence)
                        cache_manager.stats['failed'] += 1
                    
                except Exception as e:
                    logger.error(f"处理序列时出错: {str(e)}")
                    cache_manager.failed_sequences.append(sequence)
                    cache_manager.stats['failed'] += 1
                
                pbar.update(1)
                
                # 更新统计和估计剩余时间
                if processed_count > 0 and processed_count % 10 == 0:
                    elapsed = time.time() - start_time
                    rate = processed_count / elapsed
                    remaining = (len(sequences_to_process) - processed_count) / rate
                    eta = datetime.now() + timedelta(seconds=remaining)
                    pbar.set_postfix({
                        '成功': cache_manager.stats['successful'],
                        '失败': cache_manager.stats['failed'],
                        'ETA': eta.strftime('%H:%M:%S')
                    })
            
            # 定期保存检查点
            if processed_count % checkpoint_every == 0:
                cache_manager.save_checkpoint()
                cache_manager.save_disk_index()
                logger.info(f"检查点保存: 已处理 {processed_count}/{len(sequences_to_process)} 个序列")
            
            # 清理GPU内存
            if i % (batch_size * 10) == 0:
                gc.collect()
                torch.cuda.empty_cache()
            
            batch_time = time.time() - batch_start
            logger.debug(f"批次 {i//batch_size + 1} 处理时间: {batch_time:.2f}秒")
    
    # 最终保存
    cache_manager.save_disk_index()
    cache_manager.save_checkpoint()
    
    # 统计报告
    total_time = time.time() - start_time
    logger.info("="*60)
    logger.info("预计算完成！")
    logger.info(f"总处理时间: {total_time/3600:.2f} 小时")
    logger.info(f"成功处理: {cache_manager.stats['successful']} 个序列")
    logger.info(f"失败: {cache_manager.stats['failed']} 个序列")
    logger.info(f"跳过(已存在): {cache_manager.stats['skipped']} 个序列")
    logger.info(f"平均处理速度: {processed_count/total_time:.2f} 序列/秒")
    logger.info("="*60)
    
    # 保存失败序列列表
    if cache_manager.failed_sequences:
        failed_file = cache_manager.cache_dir / "failed_sequences.txt"
        with open(failed_file, 'w') as f:
            for seq in cache_manager.failed_sequences:
                f.write(f"{seq}\n")
        logger.info(f"失败序列列表已保存到: {failed_file}")

def main():
    parser = argparse.ArgumentParser(description='预计算完整数据集的结构特征')
    parser.add_argument('--train_data', type=str, 
                       default='data/processed/mulit_peptide_train.csv',
                       help='训练数据文件路径')
    parser.add_argument('--val_data', type=str,
                       default='data/processed/mulit_peptide_val.csv',
                       help='验证数据文件路径')
    parser.add_argument('--cache_dir', type=str,
                       default='./structure_cache_full',
                       help='缓存目录')
    parser.add_argument('--batch_size', type=int, default=100,
                       help='批次大小')
    parser.add_argument('--checkpoint_every', type=int, default=500,
                       help='多少个序列后保存检查点')
    
    args = parser.parse_args()
    
    # 创建缓存管理器
    cache_manager = FullDatasetStructureCache(cache_dir=args.cache_dir)
    
    # 开始预计算
    precompute_structures(
        args.train_data,
        args.val_data,
        cache_manager,
        batch_size=args.batch_size,
        checkpoint_every=args.checkpoint_every
    )

if __name__ == "__main__":
    main()