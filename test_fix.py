#!/usr/bin/env python3
"""
测试修复的评估生成逻辑
"""

import sys
import os
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import torch
from structdiff.models.structdiff import StructDiff
from structdiff.diffusion.gaussian_diffusion import GaussianDiffusion
from structdiff.training.separated_training import SeparatedTrainingManager, SeparatedTrainingConfig
from transformers import AutoTokenizer

def test_evaluation_generation():
    """测试评估生成功能"""
    print("🧪 开始测试评估生成功能...")
    
    try:
        # 创建简化配置
        config = SeparatedTrainingConfig(
            min_length=5,
            max_length=50,
            device="cpu"  # 使用CPU测试
        )
        
        # 创建模型
        model_config = {
            "type": "StructDiff",
            "sequence_encoder": {
                "pretrained_model": "facebook/esm2_t6_8M_UR50D"
            },
            "denoiser": {
                "hidden_dim": 320,
                "num_layers": 4,
                "num_heads": 8
            },
            "sequence_decoder": {
                "hidden_dim": 320,
                "vocab_size": 33
            }
        }
        
        model = StructDiff(model_config)
        diffusion = GaussianDiffusion(num_timesteps=1000)
        
        # 创建tokenizer
        tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
        
        # 创建训练管理器
        trainer = SeparatedTrainingManager(
            config=config,
            model=model,
            diffusion=diffusion,
            device="cpu",
            tokenizer=tokenizer
        )
        
        # 测试生成样本
        print("🎯 测试生成10个样本...")
        sequences = trainer._generate_evaluation_samples(model, num_samples=10)
        
        if sequences:
            print(f"✅ 成功生成 {len(sequences)} 个序列:")
            for i, seq in enumerate(sequences):
                print(f"  {i+1}: {seq} (长度: {len(seq)})")
            return True
        else:
            print("❌ 生成失败")
            return False
            
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_evaluation_generation()
    if success:
        print("🎉 修复验证成功！可以继续训练。")
    else:
        print("⚠️  修复验证失败，需要进一步调试。")