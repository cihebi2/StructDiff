#!/usr/bin/env python3
"""
生成序列样本脚本 - 从训练好的模型生成肽段序列
"""

import os
import sys
import torch
import argparse
import yaml
from pathlib import Path
from typing import List, Optional
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from structdiff.models.structdiff import StructDiff
from structdiff.diffusion.gaussian_diffusion import GaussianDiffusion

class SequenceGenerator:
    """序列生成器"""
    
    def __init__(self, config_path: str, checkpoint_path: str, device: str = None):
        """
        初始化生成器
        
        Args:
            config_path: 配置文件路径
            checkpoint_path: 模型检查点路径
            device: 设备
        """
        # 加载配置
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔧 使用设备: {self.device}")
        
        # 初始化模型
        # 确保配置格式正确
        if 'model' in self.config and isinstance(self.config['model'], dict):
            model_config = self.config['model']
        else:
            model_config = self.config
            
        self.model = StructDiff(model_config).to(self.device)
        
        # 初始化扩散过程
        diffusion_config = self.config.get('diffusion', {})
        self.diffusion = GaussianDiffusion(
            timesteps=diffusion_config.get('timesteps', 1000),
            beta_schedule=diffusion_config.get('beta_schedule', 'linear')
        )
        
        # 加载检查点
        self._load_checkpoint(checkpoint_path)
        
        # 氨基酸字母表
        self.AA_VOCAB = 'ACDEFGHIKLMNPQRSTVWY'
        
    def _load_checkpoint(self, checkpoint_path: str):
        """加载模型检查点"""
        print(f"📂 加载检查点: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 处理不同格式的检查点
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        elif 'decoder_state_dict' in checkpoint:
            # 分离式训练的检查点
            if hasattr(self.model, 'decoder'):
                self.model.decoder.load_state_dict(checkpoint['decoder_state_dict'])
            if 'denoiser_state_dict' in checkpoint and hasattr(self.model, 'denoiser'):
                self.model.denoiser.load_state_dict(checkpoint['denoiser_state_dict'])
        else:
            # 直接的state dict
            self.model.load_state_dict(checkpoint)
        
        self.model.eval()
        print("✅ 模型加载成功")
    
    def generate(self, 
                num_samples: int = 100,
                min_length: int = 15,
                max_length: int = 50,
                batch_size: int = 50,
                temperature: float = 1.0,
                guidance_scale: Optional[float] = None) -> List[str]:
        """
        生成序列
        
        Args:
            num_samples: 生成样本数
            min_length: 最小长度
            max_length: 最大长度  
            batch_size: 批次大小
            temperature: 采样温度
            guidance_scale: CFG引导强度
            
        Returns:
            生成的序列列表
        """
        generated_sequences = []
        num_batches = (num_samples + batch_size - 1) // batch_size
        
        print(f"🔄 生成 {num_samples} 个序列...")
        print(f"   长度范围: [{min_length}, {max_length}]")
        print(f"   批次大小: {batch_size}")
        
        with torch.no_grad():
            for batch_idx in range(num_batches):
                current_batch_size = min(batch_size, num_samples - batch_idx * batch_size)
                
                # 随机采样长度
                lengths = torch.randint(min_length, max_length + 1, (current_batch_size,))
                max_len = lengths.max().item()
                
                # 创建初始噪声
                x_T = torch.randn(current_batch_size, max_len, self.model.embedding_dim).to(self.device)
                x_T = x_T * temperature  # 应用温度
                
                # 创建掩码
                mask = torch.zeros(current_batch_size, max_len, dtype=torch.bool).to(self.device)
                for i, length in enumerate(lengths):
                    mask[i, :length] = True
                
                # 准备条件（如果需要）
                condition = None
                if guidance_scale is not None and guidance_scale > 1.0:
                    # 简单的无条件/有条件混合
                    # 这里可以添加具体的条件逻辑
                    pass
                
                # 逆扩散过程
                x_0 = self._sample(x_T, mask, guidance_scale)
                
                # 解码为序列
                sequences = self._decode_sequences(x_0, mask)
                generated_sequences.extend(sequences)
                
                print(f"  批次 {batch_idx + 1}/{num_batches} 完成 ({len(sequences)} 序列)")
        
        print(f"✅ 生成完成: {len(generated_sequences)} 个序列")
        
        # 基础统计
        lengths = [len(seq) for seq in generated_sequences]
        unique_count = len(set(generated_sequences))
        
        print(f"📊 基础统计:")
        print(f"   唯一序列: {unique_count}/{len(generated_sequences)} ({unique_count/len(generated_sequences)*100:.1f}%)")
        print(f"   平均长度: {np.mean(lengths):.1f} ± {np.std(lengths):.1f}")
        print(f"   长度范围: [{min(lengths)}, {max(lengths)}]")
        
        return generated_sequences
    
    def _sample(self, x_T: torch.Tensor, mask: torch.Tensor, 
               guidance_scale: Optional[float] = None) -> torch.Tensor:
        """执行逆扩散采样"""
        batch_size = x_T.shape[0]
        
        # 简化的DDPM采样
        x = x_T
        
        # 逆向时间步
        for t in reversed(range(self.diffusion.timesteps)):
            t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
            
            # 预测噪声
            with torch.no_grad():
                # 使用模型预测
                if hasattr(self.model, 'forward_denoise'):
                    pred_noise = self.model.forward_denoise(x, t_batch, mask=mask)
                else:
                    pred_noise = self.model(x, t_batch, mask=mask)
            
            # 应用CFG如果需要
            if guidance_scale is not None and guidance_scale > 1.0:
                # 这里简化处理，实际需要条件和无条件预测
                pred_noise = pred_noise * guidance_scale
            
            # 一步去噪
            if t > 0:
                noise = torch.randn_like(x)
                x = self.diffusion.p_sample(x, pred_noise, t, noise=noise)
            else:
                # 最后一步不加噪声
                x = self.diffusion.p_sample(x, pred_noise, t, noise=None)
            
            # 应用掩码
            x = x * mask.unsqueeze(-1)
        
        return x
    
    def _decode_sequences(self, embeddings: torch.Tensor, mask: torch.Tensor) -> List[str]:
        """将嵌入解码为序列"""
        sequences = []
        batch_size = embeddings.shape[0]
        
        for i in range(batch_size):
            seq_len = mask[i].sum().item()
            seq_emb = embeddings[i, :seq_len]
            
            # 简单的最近邻解码
            # 投影到氨基酸空间
            if seq_emb.shape[-1] >= 20:
                # 取前20维作为氨基酸logits
                logits = seq_emb[:, :20]
            else:
                # 如果维度不够，进行线性投影
                logits = seq_emb
            
            # 获取最可能的氨基酸
            aa_indices = torch.argmax(logits, dim=-1).cpu().numpy()
            
            # 转换为序列
            seq = ''.join([self.AA_VOCAB[idx % len(self.AA_VOCAB)] for idx in aa_indices])
            sequences.append(seq)
        
        return sequences
    
    def save_sequences(self, sequences: List[str], output_path: str):
        """保存序列到文件"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            for seq in sequences:
                f.write(f"{seq}\n")
        
        print(f"💾 序列保存到: {output_path}")
        
        # 同时保存FASTA格式
        fasta_path = output_path.with_suffix('.fasta')
        with open(fasta_path, 'w') as f:
            for i, seq in enumerate(sequences):
                f.write(f">sequence_{i+1}\n{seq}\n")
        
        print(f"💾 FASTA保存到: {fasta_path}")


def main():
    parser = argparse.ArgumentParser(description='从训练模型生成序列')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型检查点路径')
    parser.add_argument('--num_samples', type=int, default=100,
                       help='生成样本数')
    parser.add_argument('--min_length', type=int, default=15,
                       help='最小序列长度')
    parser.add_argument('--max_length', type=int, default=50,
                       help='最大序列长度')
    parser.add_argument('--batch_size', type=int, default=50,
                       help='批次大小')
    parser.add_argument('--temperature', type=float, default=1.0,
                       help='采样温度')
    parser.add_argument('--guidance_scale', type=float, default=None,
                       help='CFG引导强度')
    parser.add_argument('--output', type=str, required=True,
                       help='输出文件路径')
    parser.add_argument('--device', type=str, default=None,
                       help='设备 (cuda/cpu)')
    
    args = parser.parse_args()
    
    # 检查文件存在性
    if not Path(args.config).exists():
        print(f"❌ 配置文件不存在: {args.config}")
        return
    
    if not Path(args.checkpoint).exists():
        print(f"❌ 检查点文件不存在: {args.checkpoint}")
        return
    
    # 初始化生成器
    generator = SequenceGenerator(args.config, args.checkpoint, args.device)
    
    # 生成序列
    sequences = generator.generate(
        num_samples=args.num_samples,
        min_length=args.min_length,
        max_length=args.max_length,
        batch_size=args.batch_size,
        temperature=args.temperature,
        guidance_scale=args.guidance_scale
    )
    
    # 保存结果
    generator.save_sequences(sequences, args.output)


if __name__ == "__main__":
    main()