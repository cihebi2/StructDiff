#!/usr/bin/env python3
"""
测试缓存加载修复
"""

import os
import sys
import torch
from omegaconf import OmegaConf

# 添加项目路径
sys.path.insert(0, '/home/qlyu/sequence/StructDiff-7.0.0')

from structdiff.data.dataset import PeptideStructureDataset

def test_cache_loading():
    """测试修复后的缓存加载"""
    
    # 创建测试配置
    config = OmegaConf.create({
        'data': {
            'max_length': 50,
            'min_length': 8,
            'use_predicted_structures': True,
            'structure_cache_dir': './structure_cache_gpu45'
        },
        'model': {
            'sequence_encoder': {
                'pretrained_model': 'facebook/esm2_t6_8M_UR50D'
            }
        }
    })
    
    # 测试数据路径
    data_path = '/home/qlyu/sequence/StructDiff-7.0.0/data/processed/train.csv'
    
    print("🔍 测试缓存加载修复...")
    print("=" * 50)
    
    try:
        # 创建数据集
        dataset = PeptideStructureDataset(
            data_path=data_path,
            config=config,
            is_training=False
        )
        
        print(f"✅ 数据集创建成功，包含 {len(dataset)} 个样本")
        
        # 测试加载几个样本
        test_count = min(5, len(dataset))
        success_count = 0
        
        for i in range(test_count):
            try:
                item = dataset[i]
                
                if 'structures' in item and item['structures'] is not None:
                    structures = item['structures']
                    
                    if isinstance(structures, dict):
                        print(f"\n样本 {i}: ✅ 成功加载结构特征")
                        print(f"  序列长度: {len(item['sequence'])}")
                        print(f"  结构特征键: {list(structures.keys())}")
                        
                        # 检查特征形状
                        for key, value in structures.items():
                            if isinstance(value, torch.Tensor):
                                print(f"  {key}: shape={value.shape}, device={value.device}")
                        
                        success_count += 1
                    elif isinstance(structures, torch.Tensor):
                        print(f"\n样本 {i}: ⚠️ 使用了默认空特征 (shape={structures.shape})")
                    else:
                        print(f"\n样本 {i}: ❌ 未知的结构特征格式")
                else:
                    print(f"\n样本 {i}: ❌ 没有结构特征")
                    
            except Exception as e:
                print(f"\n样本 {i}: ❌ 加载失败 - {e}")
        
        print("\n" + "=" * 50)
        print(f"📊 结果: {success_count}/{test_count} 成功加载真实结构特征")
        
        if success_count == test_count:
            print("✅ 缓存加载修复成功！")
            return True
        else:
            print("⚠️ 部分样本仍使用默认特征")
            return False
            
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_cache_loading()
    sys.exit(0 if success else 1)