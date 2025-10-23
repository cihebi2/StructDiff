#!/usr/bin/env python3
"""
DNA启动子扩散模型训练脚本
基于StructDiff架构，针对DNA启动子生成进行优化
"""

import os
import sys
import json
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
import wandb
from datetime import datetime

# 添加项目路径
sys.path.append(str(Path(__file__).parent.parent))

from scripts.promoter_model_adapter import PromoterDiffusionModel, DNAEmbedding
from scripts.promoter_evaluation import PromoterEvaluator


class PromoterDataset(Dataset):
    """DNA启动子数据集"""
    
    def __init__(self, data_file: str, vocab_file: str, max_length: int = 500):
        """
        初始化数据集
        
        Args:
            data_file: 数据文件路径（JSON格式）
            vocab_file: 词表文件路径
            max_length: 最大序列长度
        """
        # 加载数据
        with open(data_file, 'r') as f:
            self.data = json.load(f)
        
        # 加载词表
        with open(vocab_file, 'r') as f:
            self.vocab = json.load(f)
        
        self.sequences = self.data['sequences']
        self.labels = self.data['labels']
        self.metadata = self.data['metadata']
        self.max_length = max_length
        
        # 创建反向映射
        self.char_to_id = self.vocab['token2id']
        self.id_to_char = self.vocab['id2token']
        
        # 条件映射
        self.organism_map = {'E.coli': 0, 'prokaryote': 0, 'human': 1, 'eukaryote': 1, 'unknown': 0}
        self.type_map = {'constitutive': 0, 'inducible': 1, 'tissue_specific': 2, 'unknown': 0}
        
        print(f"📊 加载数据集: {len(self.sequences)} 条序列")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        """获取一个样本"""
        sequence = self.sequences[idx]
        label = self.labels[idx]  # 强度: 0=weak, 1=medium, 2=strong
        meta = self.metadata[idx]
        
        # 序列编码
        encoded = self.encode_sequence(sequence)
        
        # 提取条件信息
        organism = self.organism_map.get(meta.get('organism', 'unknown'), 0)
        seq_type = self.type_map.get(meta.get('type', 'unknown'), 0)
        gc_content = meta.get('gc_content', 50.0) / 100.0  # 归一化
        length_ratio = len(sequence) / self.max_length
        
        return {
            'sequence': encoded,
            'label': label,
            'organism': organism,
            'type': seq_type,
            'gc_content': gc_content,
            'length': length_ratio,
            'raw_sequence': sequence  # 保留原始序列用于评估
        }
    
    def encode_sequence(self, sequence: str) -> torch.Tensor:
        """将DNA序列编码为ID序列"""
        # 添加开始和结束标记
        sequence = '<START>' + sequence + '<END>'
        
        # 编码
        encoded = []
        i = 0
        while i < len(sequence) and len(encoded) < self.max_length:
            if sequence[i:i+7] == '<START>':
                encoded.append(self.char_to_id['<START>'])
                i += 7
            elif sequence[i:i+5] == '<END>':
                encoded.append(self.char_to_id['<END>'])
                i += 5
            elif sequence[i] in self.char_to_id:
                encoded.append(self.char_to_id[sequence[i]])
                i += 1
            else:
                encoded.append(self.char_to_id['<UNK>'])
                i += 1
        
        # 填充或截断
        if len(encoded) < self.max_length:
            encoded.extend([self.char_to_id['<PAD>']] * (self.max_length - len(encoded)))
        else:
            encoded = encoded[:self.max_length]
        
        return torch.tensor(encoded, dtype=torch.long)
    
    def decode_sequence(self, encoded: torch.Tensor) -> str:
        """将ID序列解码为DNA序列"""
        sequence = []
        for idx in encoded:
            token = self.id_to_char.get(str(idx.item()), '<UNK>')
            if token not in ['<PAD>', '<START>', '<END>', '<UNK>']:
                sequence.append(token)
        return ''.join(sequence)


class DiffusionTrainer:
    """扩散模型训练器"""
    
    def __init__(self, config: Dict):
        """
        初始化训练器
        
        Args:
            config: 训练配置
        """
        self.config = config
        self.device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        
        # 创建输出目录
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化模型
        self.model = PromoterDiffusionModel(config['model']).to(self.device)
        print(f"🚀 模型参数量: {sum(p.numel() for p in self.model.parameters()):,}")
        
        # 初始化优化器
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        # 学习率调度器
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config['training']['num_epochs'],
            eta_min=config['training']['min_learning_rate']
        )
        
        # 扩散过程参数
        self.num_timesteps = config['diffusion']['num_timesteps']
        self.beta_start = config['diffusion']['beta_start']
        self.beta_end = config['diffusion']['beta_end']
        
        # 计算扩散调度
        self.betas = torch.linspace(self.beta_start, self.beta_end, self.num_timesteps).to(self.device)
        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        # 评估器
        self.evaluator = PromoterEvaluator()
        
        # 初始化wandb（可选）
        if config.get('use_wandb', False):
            wandb.init(
                project="promoter-diffusion",
                config=config,
                name=f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
    
    def add_noise(self, x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        向序列添加噪声（前向扩散过程）
        
        Args:
            x: 原始序列 [batch_size, seq_len]
            t: 时间步 [batch_size]
            
        Returns:
            noisy_x: 噪声序列
            noise: 添加的噪声
        """
        batch_size = x.shape[0]
        
        # 获取对应时间步的参数
        alpha_t = self.alphas_cumprod[t].view(-1, 1)
        
        # 生成随机噪声（随机替换为其他碱基）
        noise = torch.randint(4, 8, x.shape, device=x.device)  # 只用ATCG
        
        # 计算噪声水平
        noise_level = 1 - alpha_t
        
        # 随机mask决定哪些位置添加噪声
        mask = torch.rand_like(x.float()) < noise_level
        
        # 应用噪声
        noisy_x = torch.where(mask, noise, x)
        
        return noisy_x, noise
    
    def compute_loss(self, batch: Dict) -> torch.Tensor:
        """
        计算损失函数
        
        Args:
            batch: 批次数据
            
        Returns:
            loss: 损失值
        """
        sequences = batch['sequence'].to(self.device)
        batch_size = sequences.shape[0]
        
        # 随机采样时间步
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=self.device)
        
        # 添加噪声
        noisy_sequences, noise = self.add_noise(sequences, t)
        
        # 准备条件
        conditions = {
            'organism': batch['organism'].to(self.device),
            'strength': batch['label'].to(self.device),
            'type': batch['type'].to(self.device),
            'continuous': torch.stack([
                batch['gc_content'].float(),
                batch['length'].float(),
                torch.zeros_like(batch['gc_content']).float(),  # 占位
                torch.zeros_like(batch['gc_content']).float()   # 占位
            ], dim=-1).to(self.device)
        }
        
        # 模型预测
        predicted_logits = self.model(noisy_sequences, t, conditions)
        
        # 计算交叉熵损失
        loss = F.cross_entropy(
            predicted_logits.reshape(-1, predicted_logits.shape[-1]),
            sequences.reshape(-1),
            ignore_index=0  # 忽略padding
        )
        
        return loss
    
    def train_epoch(self, dataloader: DataLoader, epoch: int) -> float:
        """
        训练一个epoch
        
        Args:
            dataloader: 数据加载器
            epoch: 当前epoch
            
        Returns:
            avg_loss: 平均损失
        """
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
        for batch in pbar:
            # 计算损失
            loss = self.compute_loss(batch)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            # 更新参数
            self.optimizer.step()
            
            # 记录损失
            total_loss += loss.item()
            num_batches += 1
            
            # 更新进度条
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # wandb日志
            if self.config.get('use_wandb', False):
                wandb.log({
                    'train_loss': loss.item(),
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> Dict:
        """
        验证模型
        
        Args:
            dataloader: 验证数据加载器
            
        Returns:
            metrics: 验证指标
        """
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        generated_sequences = []
        
        for batch in tqdm(dataloader, desc="Validation"):
            # 计算损失
            loss = self.compute_loss(batch)
            total_loss += loss.item()
            num_batches += 1
            
            # 生成序列（每个epoch生成几个样本用于评估）
            if len(generated_sequences) < 10:
                conditions = {
                    'organism': batch['organism'][:1].to(self.device),
                    'strength': batch['label'][:1].to(self.device),
                    'type': batch['type'][:1].to(self.device)
                }
                
                generated = self.model.generate(
                    batch_size=1,
                    seq_length=200,
                    conditions=conditions,
                    num_steps=50,  # 减少步数加快验证
                    device=self.device
                )
                
                # 解码序列
                dataset = dataloader.dataset
                seq = dataset.decode_sequence(generated[0])
                generated_sequences.append(seq)
        
        # 评估生成的序列
        eval_results = self.evaluator.evaluate_batch(generated_sequences)
        
        metrics = {
            'val_loss': total_loss / num_batches,
            'avg_quality_score': eval_results['average_score'],
            'core_element_rate': eval_results.get('core_element_detection_rate', 0),
            'gc_content_mean': eval_results.get('gc_content_mean', 0)
        }
        
        return metrics
    
    def save_checkpoint(self, epoch: int, metrics: Dict):
        """
        保存检查点
        
        Args:
            epoch: 当前epoch
            metrics: 验证指标
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        
        checkpoint_path = self.output_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # 保存最佳模型
        if not hasattr(self, 'best_score') or metrics['avg_quality_score'] > self.best_score:
            self.best_score = metrics['avg_quality_score']
            best_path = self.output_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"💾 保存最佳模型 (score: {self.best_score:.2f})")
    
    def train(self, train_dataloader: DataLoader, val_dataloader: DataLoader):
        """
        完整训练流程
        
        Args:
            train_dataloader: 训练数据加载器
            val_dataloader: 验证数据加载器
        """
        num_epochs = self.config['training']['num_epochs']
        
        print("🚀 开始训练...")
        print(f"   设备: {self.device}")
        print(f"   Epochs: {num_epochs}")
        print(f"   批次大小: {self.config['training']['batch_size']}")
        
        for epoch in range(1, num_epochs + 1):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch}/{num_epochs}")
            
            # 训练
            train_loss = self.train_epoch(train_dataloader, epoch)
            
            # 验证
            val_metrics = self.validate(val_dataloader)
            
            # 更新学习率
            self.scheduler.step()
            
            # 打印指标
            print(f"📊 训练损失: {train_loss:.4f}")
            print(f"📊 验证损失: {val_metrics['val_loss']:.4f}")
            print(f"📊 质量评分: {val_metrics['avg_quality_score']:.2f}")
            print(f"📊 核心元件检出率: {val_metrics['core_element_rate']:.2%}")
            
            # 保存检查点
            if epoch % self.config['training']['save_interval'] == 0:
                self.save_checkpoint(epoch, val_metrics)
            
            # wandb日志
            if self.config.get('use_wandb', False):
                wandb.log({
                    'epoch': epoch,
                    'train_loss': train_loss,
                    **val_metrics
                })
        
        print("\n✅ 训练完成！")


def create_default_config() -> Dict:
    """创建默认配置"""
    config = {
        'model': {
            'hidden_dim': 768,
            'num_layers': 12,
            'num_heads': 12,
            'vocab_size': 8,
            'max_length': 500
        },
        'diffusion': {
            'num_timesteps': 1000,
            'beta_start': 0.0001,
            'beta_end': 0.02
        },
        'training': {
            'batch_size': 32,
            'num_epochs': 100,
            'learning_rate': 1e-4,
            'min_learning_rate': 1e-6,
            'weight_decay': 0.01,
            'save_interval': 5
        },
        'data': {
            'train_file': 'data/promoter/train_data.json',
            'val_file': 'data/promoter/val_data.json',
            'test_file': 'data/promoter/test_data.json',
            'vocab_file': 'data/promoter/dna_vocabulary.json'
        },
        'output_dir': 'outputs/promoter_diffusion',
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'use_wandb': False
    }
    return config


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='训练DNA启动子扩散模型')
    parser.add_argument('--config', type=str, help='配置文件路径')
    parser.add_argument('--data_dir', type=str, default='data/promoter', help='数据目录')
    parser.add_argument('--output_dir', type=str, default='outputs/promoter_diffusion', help='输出目录')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--num_epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='学习率')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--use_wandb', action='store_true', help='使用wandb')
    
    args = parser.parse_args()
    
    # 加载或创建配置
    if args.config:
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        config = create_default_config()
    
    # 覆盖配置
    if args.data_dir:
        config['data']['train_file'] = f"{args.data_dir}/train_data.json"
        config['data']['val_file'] = f"{args.data_dir}/val_data.json"
        config['data']['vocab_file'] = f"{args.data_dir}/dna_vocabulary.json"
    if args.output_dir:
        config['output_dir'] = args.output_dir
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.num_epochs:
        config['training']['num_epochs'] = args.num_epochs
    if args.learning_rate:
        config['training']['learning_rate'] = args.learning_rate
    if args.device:
        config['device'] = args.device
    if args.use_wandb:
        config['use_wandb'] = True
    
    # 保存配置
    output_dir = Path(config['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print("🧬 DNA启动子扩散模型训练")
    print("="*50)
    
    # 创建数据集
    train_dataset = PromoterDataset(
        config['data']['train_file'],
        config['data']['vocab_file'],
        config['model']['max_length']
    )
    
    val_dataset = PromoterDataset(
        config['data']['val_file'],
        config['data']['vocab_file'],
        config['model']['max_length']
    )
    
    # 创建数据加载器
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 创建训练器
    trainer = DiffusionTrainer(config)
    
    # 开始训练
    trainer.train(train_dataloader, val_dataloader)
    
    print("\n🎉 训练完成！")
    print(f"📁 模型保存在: {config['output_dir']}")


if __name__ == "__main__":
    main()