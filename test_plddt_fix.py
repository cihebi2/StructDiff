#!/usr/bin/env python3
"""
测试pLDDT计算修复
"""

import torch
import numpy as np
from structdiff.models.esmfold_wrapper import ESMFoldWrapper

def test_plddt_calculation():
    """测试pLDDT计算是否正常工作"""
    print("=== 测试pLDDT计算修复 ===\n")
    
    # 测试序列
    test_sequences = [
        "MKFLALLCFF",  # 短序列
        "MKTIIALSYIFCLVFADYKDDDDK",  # 中等长度
        "MRLFEVTNSAGVFLSVQCEFHTPWWWVWFWYY",  # 长序列
    ]
    
    # 初始化ESMFoldWrapper
    print("1. 初始化ESMFold模型...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   使用设备: {device}")
    
    try:
        esmfold = ESMFoldWrapper(device=device)
        if not esmfold.available:
            print("❌ ESMFold模型不可用")
            return False
        print("✓ ESMFold模型初始化成功\n")
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return False
    
    # 测试每个序列
    print("2. 测试pLDDT计算...")
    all_success = True
    
    for i, seq in enumerate(test_sequences, 1):
        print(f"\n   测试序列 {i}: {seq[:20]}... (长度: {len(seq)})")
        
        try:
            # 预测结构
            result = esmfold.predict_structure(seq)
            
            if result and 'plddt' in result:
                plddt = result['plddt']
                
                # 转换为numpy进行分析
                if hasattr(plddt, 'cpu'):
                    plddt_values = plddt.cpu().numpy()
                else:
                    plddt_values = plddt
                
                # 检查维度和值
                print(f"   - pLDDT形状: {plddt_values.shape}")
                print(f"   - pLDDT范围: [{plddt_values.min():.2f}, {plddt_values.max():.2f}]")
                print(f"   - 平均pLDDT: {plddt_values.mean():.2f}")
                
                # 验证
                if len(plddt_values) != len(seq):
                    print(f"   ⚠️ 警告: pLDDT长度({len(plddt_values)})与序列长度({len(seq)})不匹配")
                    all_success = False
                elif plddt_values.min() < 0 or plddt_values.max() > 100:
                    print(f"   ⚠️ 警告: pLDDT值超出[0, 100]范围")
                    all_success = False
                else:
                    print(f"   ✓ pLDDT计算成功")
            else:
                print(f"   ❌ 未返回pLDDT")
                all_success = False
                
        except Exception as e:
            print(f"   ❌ 错误: {e}")
            import traceback
            traceback.print_exc()
            all_success = False
    
    # 清理第一个模型的内存
    del esmfold
    torch.cuda.empty_cache()
    
    # 测试CPL-Diff评估器
    print("\n3. 测试CPL-Diff评估器的pLDDT计算...")
    try:
        from scripts.cpldiff_evaluation import CPLDiffEvaluator
        
        # 使用CPU来避免内存问题
        evaluator = CPLDiffEvaluator(device=torch.device('cpu'))
        
        # 计算pLDDT
        plddt_result = evaluator.calculate_plddt(test_sequences, sample_size=3)
        
        if 'error' not in plddt_result:
            print(f"   ✓ CPL-Diff评估器pLDDT计算成功")
            print(f"   - 平均pLDDT: {plddt_result['mean']:.2f}")
            print(f"   - 标准差: {plddt_result['std']:.2f}")
            print(f"   - 范围: [{plddt_result['min']:.2f}, {plddt_result['max']:.2f}]")
        else:
            print(f"   ❌ CPL-Diff评估器错误: {plddt_result['error']}")
            all_success = False
            
    except Exception as e:
        print(f"   ❌ CPL-Diff评估器测试失败: {e}")
        import traceback
        traceback.print_exc()
        all_success = False
    
    # 总结
    print("\n" + "="*50)
    if all_success:
        print("🎉 所有pLDDT测试通过！")
        return True
    else:
        print("⚠️ 部分测试失败，请检查错误信息")
        return False

if __name__ == "__main__":
    success = test_plddt_calculation()
    exit(0 if success else 1)