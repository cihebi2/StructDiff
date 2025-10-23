#!/usr/bin/env python3
"""
验证GPU 4/5缓存的完整性和兼容性
"""

import torch
import pickle
import os
from pathlib import Path

def test_cache_loading():
    """测试缓存文件的加载"""
    cache_dir = Path("./structure_cache_gpu45")
    
    if not cache_dir.exists():
        print(f"❌ 缓存目录不存在: {cache_dir}")
        return False
    
    # 找到一些测试文件
    cache_files = list(cache_dir.rglob("*.pkl"))[:5]
    
    if not cache_files:
        print("❌ 没有找到缓存文件")
        return False
    
    print(f"🔍 测试加载 {len(cache_files)} 个缓存文件...")
    
    success_count = 0
    for cache_file in cache_files:
        try:
            # 测试在当前GPU环境下加载
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            
            # 验证数据结构
            if isinstance(data, dict):
                print(f"✅ {cache_file.name}: 成功加载")
                print(f"   Keys: {list(data.keys())}")
                
                # 检查所有张量是否在CPU上
                all_cpu = True
                for key, value in data.items():
                    if isinstance(value, torch.Tensor):
                        if value.device.type != 'cpu':
                            print(f"   ⚠️ {key} 不在CPU上: {value.device}")
                            all_cpu = False
                        else:
                            print(f"   ✓ {key}: shape={value.shape}, device=cpu")
                
                if all_cpu:
                    success_count += 1
            else:
                print(f"⚠️ {cache_file.name}: 数据格式异常")
                
        except Exception as e:
            print(f"❌ {cache_file.name}: 加载失败 - {e}")
    
    print(f"\n📊 结果: {success_count}/{len(cache_files)} 成功")
    return success_count == len(cache_files)

def check_cache_stats():
    """检查缓存统计"""
    cache_dir = Path("./structure_cache_gpu45")
    
    if not cache_dir.exists():
        print(f"❌ 缓存目录不存在")
        return
    
    cache_files = list(cache_dir.rglob("*.pkl"))
    total_size = sum(f.stat().st_size for f in cache_files) / 1e6
    
    print(f"\n📊 缓存统计:")
    print(f"   文件数量: {len(cache_files)}")
    print(f"   总大小: {total_size:.1f} MB")
    print(f"   平均文件大小: {total_size/len(cache_files):.2f} MB" if cache_files else "N/A")
    
    # 检查索引文件
    index_file = cache_dir / "cache_index.json"
    if index_file.exists():
        import json
        with open(index_file, 'r') as f:
            index = json.load(f)
        print(f"   索引条目: {len(index)}")

if __name__ == "__main__":
    print("🔍 验证GPU 4/5缓存...")
    print("=" * 50)
    
    # 测试缓存加载
    if test_cache_loading():
        print("\n✅ 缓存加载测试通过！")
    else:
        print("\n❌ 缓存加载测试失败！")
    
    # 显示缓存统计
    check_cache_stats()
    
    print("\n验证完成！")