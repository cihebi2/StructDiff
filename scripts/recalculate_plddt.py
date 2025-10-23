#!/usr/bin/env python3
"""
重新计算Stage 2模型的pLDDT分数
使用修复后的ESMFold代码
"""

import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from structdiff.models.esmfold_wrapper import ESMFoldWrapper

def calculate_plddt_for_sequences(sequences, model_name, device='cpu', sample_size=20):
    """为序列计算pLDDT分数"""
    
    print(f"\n🔬 计算 {model_name} 的pLDDT分数...")
    print(f"   序列数量: {len(sequences)}")
    print(f"   采样数量: {min(sample_size, len(sequences))}")
    print(f"   使用设备: {device}")
    
    # 初始化ESMFold
    esmfold = ESMFoldWrapper(device=torch.device(device))
    if not esmfold.available:
        print("❌ ESMFold模型不可用")
        return {"error": "ESMFold not available"}
    
    # 采样序列
    sampled_sequences = sequences[:sample_size] if len(sequences) > sample_size else sequences
    plddt_scores = []
    
    for seq in tqdm(sampled_sequences, desc="Calculating pLDDT"):
        try:
            result = esmfold.predict_structure(seq)
            if result and 'plddt' in result:
                plddt_tensor = result['plddt']
                if hasattr(plddt_tensor, 'cpu'):
                    plddt_values = plddt_tensor.cpu().numpy()
                else:
                    plddt_values = plddt_tensor
                
                avg_plddt = float(np.mean(plddt_values))
                if 0 < avg_plddt <= 100:
                    plddt_scores.append(avg_plddt)
        except Exception as e:
            print(f"⚠️ 序列 {seq[:10]}... 失败: {e}")
            continue
    
    # 清理内存
    del esmfold
    torch.cuda.empty_cache()
    
    if plddt_scores:
        return {
            "mean": float(np.mean(plddt_scores)),
            "std": float(np.std(plddt_scores)),
            "min": float(np.min(plddt_scores)),
            "max": float(np.max(plddt_scores)),
            "sample_size": len(plddt_scores)
        }
    else:
        return {"error": "No valid pLDDT scores calculated"}

def main():
    """主函数"""
    
    # 模型列表
    models = [
        ("stage2_optimal", "Stage2_Optimal"),
        ("stage2_gpu45", "Stage2_GPU45"),
        ("stage2_structure", "Stage2_Structure")
    ]
    
    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 清理GPU内存
    if device == 'cuda':
        torch.cuda.empty_cache()
    
    results = {}
    
    for model_file, model_name in models:
        # 读取生成的序列
        seq_file = f"results/{model_file}_samples_v2.txt"
        if not Path(seq_file).exists():
            print(f"⚠️ 文件不存在: {seq_file}")
            continue
        
        with open(seq_file, 'r') as f:
            sequences = [line.strip() for line in f if line.strip()]
        
        # 计算pLDDT
        plddt_result = calculate_plddt_for_sequences(
            sequences, 
            model_name, 
            device=device,
            sample_size=10  # 减少采样数量以加快速度
        )
        
        results[model_name] = plddt_result
        
        # 保存结果
        output_file = f"results/plddt_{model_file}.json"
        with open(output_file, 'w') as f:
            json.dump(plddt_result, f, indent=2)
        
        print(f"✅ {model_name} pLDDT结果已保存到: {output_file}")
        
        # 打印结果
        if 'error' not in plddt_result:
            print(f"   平均pLDDT: {plddt_result['mean']:.2f}")
            print(f"   标准差: {plddt_result['std']:.2f}")
            print(f"   范围: [{plddt_result['min']:.2f}, {plddt_result['max']:.2f}]")
            print(f"   样本数: {plddt_result['sample_size']}")
        else:
            print(f"   错误: {plddt_result['error']}")
    
    # 保存综合结果
    with open("results/plddt_all_models.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*50)
    print("📊 pLDDT计算完成！")
    print("\n比较结果:")
    print(f"{'模型':<20} {'平均pLDDT':>12} {'标准差':>10}")
    print("-" * 45)
    
    for model_name in results:
        if 'error' not in results[model_name]:
            r = results[model_name]
            print(f"{model_name:<20} {r['mean']:>12.2f} {r['std']:>10.2f}")
        else:
            print(f"{model_name:<20} {'ERROR':>12}")
    
    # 与CPL-Diff比较（论文中的值）
    print("\n参考值:")
    print(f"{'CPL-Diff':<20} {70.0:>12.2f} {'N/A':>10}")
    print("(注: CPL-Diff论文报告的平均pLDDT约为70)")

if __name__ == "__main__":
    main()