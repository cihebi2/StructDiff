#!/usr/bin/env python3
"""
简单的生成测试脚本
"""

import torch
import sys
from pathlib import Path
import json
from omegaconf import OmegaConf

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from structdiff.models.structdiff import StructDiff
from structdiff.diffusion.gaussian_diffusion import GaussianDiffusion
from structdiff.utils.config import load_config

def test_generation():
    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 加载检查点
    checkpoint_path = "outputs/separated_stage2_restart/checkpoints/best_model.pth"
    print(f"加载检查点: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    print(f"检查点键: {checkpoint.keys()}")
    
    # 检查配置
    if 'config' in checkpoint:
        config = checkpoint['config']
        print(f"配置类型: {type(config)}")
        if isinstance(config, dict):
            print(f"配置键: {config.keys()}")
            # 转换为OmegaConf对象
            config = OmegaConf.create(config)
    else:
        # 使用默认配置
        config = load_config("configs/separated_training_stage2_restart.yaml")
    
    # 创建模型
    try:
        model = StructDiff(config.model)
        print("✓ 模型创建成功")
        
        # 加载权重
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            print("✓ 模型权重加载成功")
        elif 'decoder_state_dict' in checkpoint:
            # 可能是Stage 2的检查点
            model.decoder.load_state_dict(checkpoint['decoder_state_dict'], strict=False)
            print("✓ 解码器权重加载成功")
        
        model = model.to(device)
        model.eval()
        
        # 创建扩散模型
        diffusion = GaussianDiffusion(
            num_timesteps=config.diffusion.num_timesteps,
            noise_schedule=config.diffusion.noise_schedule,
            beta_start=config.diffusion.beta_start,
            beta_end=config.diffusion.beta_end
        )
        
        print("\n✅ 模型加载完成，可以进行生成")
        
        # 简单生成测试
        with torch.no_grad():
            batch_size = 4
            seq_len = 20
            
            # 创建随机噪声
            x_T = torch.randn(batch_size, seq_len, model.config.hidden_dim, device=device)
            
            # 生成条件（可选）
            conditions = {
                'peptide_type': torch.tensor([0] * batch_size, device=device),  # antimicrobial
                'lengths': torch.tensor([seq_len] * batch_size, device=device)
            }
            
            print(f"\n开始生成 {batch_size} 个长度为 {seq_len} 的肽段...")
            
            # 采样
            samples = diffusion.sample(
                model,
                x_T.shape,
                device=device,
                conditions=conditions,
                guidance_scale=2.0
            )
            
            print(f"生成完成！样本形状: {samples.shape}")
            
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_generation()