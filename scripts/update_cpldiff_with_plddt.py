#!/usr/bin/env python3
"""
更新CPL-Diff评估结果，添加pLDDT分数
"""

import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from structdiff.models.esmfold_wrapper import ESMFoldWrapper

def update_evaluation_with_plddt():
    """更新已有的评估结果，添加pLDDT分数"""
    
    models = [
        ("stage2_optimal", "Stage2_Optimal"),
        ("stage2_gpu45", "Stage2_GPU45"),
        ("stage2_structure", "Stage2_Structure")
    ]
    
    # 初始化ESMFold
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 清理GPU内存
    if device == 'cuda':
        torch.cuda.empty_cache()
    
    print("初始化ESMFold模型...")
    esmfold = ESMFoldWrapper(device=device)
    
    if not esmfold.available:
        print("❌ ESMFold模型不可用")
        return
    
    print("✓ ESMFold模型初始化成功\n")
    
    # 处理每个模型
    for model_file, model_name in models:
        print(f"\n{'='*50}")
        print(f"处理 {model_name}")
        
        # 读取序列
        seq_file = f"results/{model_file}_samples_v2.txt"
        if not Path(seq_file).exists():
            print(f"⚠️ 序列文件不存在: {seq_file}")
            continue
        
        with open(seq_file, 'r') as f:
            sequences = [line.strip() for line in f if line.strip()]
        
        print(f"序列数量: {len(sequences)}")
        
        # 采样5条序列计算pLDDT（为了速度）
        sample_size = 5
        sampled_sequences = sequences[:sample_size]
        plddt_scores = []
        
        print(f"计算pLDDT (采样{sample_size}条序列)...")
        for seq in tqdm(sampled_sequences, desc="pLDDT"):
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
                print(f"⚠️ 错误: {e}")
                continue
        
        # 计算统计
        if plddt_scores:
            plddt_result = {
                "mean": float(np.mean(plddt_scores)),
                "std": float(np.std(plddt_scores)),
                "min": float(np.min(plddt_scores)),
                "max": float(np.max(plddt_scores)),
                "sample_size": len(plddt_scores)
            }
            
            print(f"✓ pLDDT计算完成:")
            print(f"  平均值: {plddt_result['mean']:.2f}")
            print(f"  标准差: {plddt_result['std']:.2f}")
            print(f"  范围: [{plddt_result['min']:.2f}, {plddt_result['max']:.2f}]")
        else:
            plddt_result = {"error": "No valid pLDDT scores"}
            print("❌ 无法计算pLDDT")
        
        # 读取并更新现有的评估结果
        eval_file = f"results/cpldiff_eval_{model_file.replace('stage2_', '')}.json"
        if Path(eval_file).exists():
            with open(eval_file, 'r') as f:
                eval_data = json.load(f)
            
            # 更新pLDDT
            eval_data['plddt'] = plddt_result
            
            # 保存更新后的结果
            with open(eval_file, 'w') as f:
                json.dump(eval_data, f, indent=2)
            
            print(f"✓ 已更新: {eval_file}")
    
    # 清理内存
    del esmfold
    torch.cuda.empty_cache()
    
    # 生成汇总报告
    print(f"\n{'='*50}")
    print("📊 pLDDT评估汇总\n")
    
    print(f"{'模型':<20} {'平均pLDDT':>12} {'样本数':>10}")
    print("-" * 45)
    
    for model_file, model_name in models:
        eval_file = f"results/cpldiff_eval_{model_file.replace('stage2_', '')}.json"
        if Path(eval_file).exists():
            with open(eval_file, 'r') as f:
                data = json.load(f)
            
            if 'plddt' in data and 'error' not in data['plddt']:
                plddt = data['plddt']
                print(f"{model_name:<20} {plddt['mean']:>12.2f} {plddt['sample_size']:>10}")
            else:
                print(f"{model_name:<20} {'N/A':>12} {'N/A':>10}")
    
    print("\n参考值 (来自CPL-Diff论文):")
    print(f"{'CPL-Diff':<20} {'~70':>12} {'N/A':>10}")
    print("\n注: pLDDT (Predicted Local-Distance Difference Test)")
    print("范围0-100，值越高表示结构质量越好")
    print("  >90: 非常高的置信度")
    print("  70-90: 高置信度")  
    print("  50-70: 中等置信度")
    print("  <50: 低置信度")

if __name__ == "__main__":
    update_evaluation_with_plddt()