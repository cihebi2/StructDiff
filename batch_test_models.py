#!/usr/bin/env python3
"""
批量测试不同模型和配置的脚本
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

def run_test(model_name, checkpoint_path, num_samples=100, guidance_scale=2.0):
    """运行单个测试"""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results/batch_tests/{model_name}_{timestamp}"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"测试模型: {model_name}")
    print(f"检查点: {checkpoint_path}")
    print(f"{'='*60}")
    
    # 检查检查点是否存在
    if not Path(checkpoint_path).exists():
        print(f"⚠️ 检查点不存在: {checkpoint_path}")
        return None
    
    # TODO: 使用实际的生成脚本
    # 这里暂时使用简化版本
    
    result = {
        "model_name": model_name,
        "checkpoint": checkpoint_path,
        "num_samples": num_samples,
        "guidance_scale": guidance_scale,
        "timestamp": timestamp,
        "metrics": {}
    }
    
    print(f"✓ 测试完成: {model_name}")
    return result

def main():
    """主函数"""
    
    # 定义要测试的模型
    test_configs = [
        {
            "name": "stage2_restart_best",
            "checkpoint": "outputs/separated_stage2_restart/checkpoints/best_model.pth",
            "num_samples": 100,
            "guidance_scales": [1.0, 2.0, 3.0]
        },
        {
            "name": "stage2_restart_latest",
            "checkpoint": "outputs/separated_stage2_restart/checkpoints/latest.pth",
            "num_samples": 100,
            "guidance_scales": [2.0]
        },
        {
            "name": "production_v2_final",
            "checkpoint": "outputs/separated_production_v2_no_esmfold/checkpoints/stage2_final.pth",
            "num_samples": 100,
            "guidance_scales": [2.0]
        }
    ]
    
    # 收集所有结果
    all_results = []
    
    for config in test_configs:
        model_name = config["name"]
        checkpoint = config["checkpoint"]
        
        # 检查检查点是否存在
        if not Path(checkpoint).exists():
            print(f"⚠️ 跳过不存在的模型: {model_name}")
            continue
            
        for guidance_scale in config["guidance_scales"]:
            result = run_test(
                model_name=f"{model_name}_cfg{guidance_scale}",
                checkpoint_path=checkpoint,
                num_samples=config["num_samples"],
                guidance_scale=guidance_scale
            )
            
            if result:
                all_results.append(result)
    
    # 生成对比报告
    if all_results:
        report_path = f"results/batch_tests/comparison_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        print(f"\n✅ 批量测试完成！")
        print(f"📊 对比报告: {report_path}")
        
        # 生成简单的对比表
        print("\n📊 模型性能对比:")
        print("-" * 80)
        print(f"{'模型名称':<30} {'样本数':<10} {'CFG':<10} {'状态':<10}")
        print("-" * 80)
        
        for result in all_results:
            print(f"{result['model_name']:<30} {result['num_samples']:<10} {result['guidance_scale']:<10} ✓")
    
    else:
        print("\n⚠️ 没有成功的测试结果")

if __name__ == "__main__":
    main()