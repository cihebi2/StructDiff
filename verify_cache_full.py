#!/usr/bin/env python3
"""验证完整数据集结构缓存的完整性"""

import json
import os
from pathlib import Path
import pandas as pd

def verify_cache():
    # 加载数据集
    train_df = pd.read_csv('data/processed/mulit_peptide_train.csv')
    val_df = pd.read_csv('data/processed/mulit_peptide_val.csv')
    
    # 合并所有序列
    all_sequences = set(train_df['sequence'].unique()) | set(val_df['sequence'].unique())
    total_sequences = len(all_sequences)
    
    print(f"总共需要缓存 {total_sequences} 个唯一序列")
    
    # 检查缓存目录
    cache_dir = Path('structure_cache_full')
    if not cache_dir.exists():
        print(f"❌ 缓存目录不存在: {cache_dir}")
        return False
    
    # 加载索引文件
    index_file = cache_dir / 'cache_index.json'
    if not index_file.exists():
        print(f"❌ 索引文件不存在: {index_file}")
        return False
    
    with open(index_file, 'r') as f:
        cache_index = json.load(f)
    
    print(f"索引文件包含 {len(cache_index)} 个条目")
    
    # 验证每个序列都有缓存
    import hashlib
    missing_sequences = []
    corrupted_files = []
    
    for seq in all_sequences:
        # 计算序列的MD5哈希
        seq_hash = hashlib.md5(seq.encode()).hexdigest()
        
        if seq_hash not in cache_index:
            missing_sequences.append(seq)
            continue
        
        # 检查文件是否存在
        cache_path = Path(cache_index[seq_hash])
        if not cache_path.exists():
            corrupted_files.append((seq, cache_index[seq_hash]))
    
    # 报告结果
    print("\n=== 验证结果 ===")
    print(f"✅ 已缓存序列数: {len(cache_index)}")
    print(f"❌ 缺失序列数: {len(missing_sequences)}")
    print(f"❌ 损坏文件数: {len(corrupted_files)}")
    
    if missing_sequences:
        print(f"\n缺失的序列 (前10个):")
        for seq in missing_sequences[:10]:
            print(f"  - {seq[:30]}...")
    
    if corrupted_files:
        print(f"\n损坏的文件 (前10个):")
        for seq, path in corrupted_files[:10]:
            print(f"  - {path}: {seq[:30]}...")
    
    # 统计缓存文件总大小
    total_size = 0
    pkl_files = list(cache_dir.glob('**/*.pkl'))
    for pkl_file in pkl_files:
        total_size += pkl_file.stat().st_size
    
    print(f"\n缓存统计:")
    print(f"  - 缓存文件数: {len(pkl_files)}")
    print(f"  - 总大小: {total_size / (1024**3):.2f} GB")
    print(f"  - 平均文件大小: {total_size / len(pkl_files) / (1024**2):.2f} MB")
    
    # 判断是否完整
    is_complete = len(missing_sequences) == 0 and len(corrupted_files) == 0
    if is_complete:
        print("\n✅ 缓存验证通过！所有序列都已正确缓存。")
    else:
        print(f"\n⚠️ 缓存不完整，缺失 {len(missing_sequences)} 个序列")
    
    return is_complete

if __name__ == "__main__":
    verify_cache()