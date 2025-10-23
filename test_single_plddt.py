#!/usr/bin/env python3
"""
测试单个序列的pLDDT计算
"""

import torch
import numpy as np
from structdiff.models.esmfold_wrapper import ESMFoldWrapper

# 清理GPU内存
torch.cuda.empty_cache()

# 测试序列（从stage2_structure的第一条）
test_seq = "MRLFEVTNSAGVFLSVQCEFHTPWWWVWFWYY"

print(f"测试序列: {test_seq}")
print(f"序列长度: {len(test_seq)}")

# 初始化ESMFold
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

try:
    esmfold = ESMFoldWrapper(device=device)
    
    if esmfold.available:
        print("✓ ESMFold模型加载成功")
        
        # 预测结构
        print("预测结构中...")
        result = esmfold.predict_structure(test_seq)
        
        if result and 'plddt' in result:
            plddt = result['plddt']
            
            # 转换为numpy
            if hasattr(plddt, 'cpu'):
                plddt_values = plddt.cpu().numpy()
            else:
                plddt_values = plddt
            
            print(f"\n结果:")
            print(f"  pLDDT形状: {plddt_values.shape}")
            print(f"  pLDDT范围: [{plddt_values.min():.2f}, {plddt_values.max():.2f}]")
            print(f"  平均pLDDT: {plddt_values.mean():.2f}")
            print(f"  前5个残基的pLDDT: {plddt_values[:5]}")
            
            # 检查值的合理性
            if plddt_values.min() >= 0 and plddt_values.max() <= 100:
                print("✓ pLDDT值在合理范围内 [0, 100]")
            else:
                print("⚠️ pLDDT值超出预期范围")
        else:
            print("❌ 未返回pLDDT")
            print(f"返回的键: {result.keys() if result else 'None'}")
    else:
        print("❌ ESMFold模型不可用")
        
except Exception as e:
    print(f"❌ 错误: {e}")
    import traceback
    traceback.print_exc()
finally:
    # 清理内存
    if 'esmfold' in locals():
        del esmfold
    torch.cuda.empty_cache()
    print("\n内存已清理")