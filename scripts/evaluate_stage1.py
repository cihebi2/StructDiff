#!/usr/bin/env python3
"""
Stage 1 训练评估脚本
提供全面的评估指标，包括去噪质量、嵌入空间质量、梯度稳定性等
"""

import torch
import torch.nn as nn
import numpy as np
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import pandas as pd
from tqdm import tqdm
import argparse
import yaml
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.stats import entropy
from collections import defaultdict

# 添加项目路径
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from structdiff.models.structdiff import StructDiff
from structdiff.diffusion.gaussian_diffusion import GaussianDiffusion
from structdiff.data.dataset import PeptideDataset
from structdiff.data.collator import PeptideCollator
from structdiff.metrics.sequence_metrics import compute_sequence_metrics
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


class Stage1Evaluator:
    """第一阶段训练评估器"""
    
    def __init__(self, config_path: str, checkpoint_path: str, device: str = "cuda"):
        """
        初始化评估器
        
        Args:
            config_path: 配置文件路径
            checkpoint_path: 检查点路径
            device: 计算设备
        """
        self.device = device
        self.config = self._load_config(config_path)
        self.checkpoint_path = checkpoint_path
        
        # 初始化模型和数据
        self._setup_model()
        self._setup_data()
        
        # 评估结果存储
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'config_path': config_path,
            'checkpoint_path': checkpoint_path,
            'metrics': {}
        }
    
    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _setup_model(self):
        """设置模型和扩散过程"""
        # 初始化模型
        self.model = StructDiff(self.config['model'])
        
        # 加载检查点
        if os.path.exists(self.checkpoint_path):
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            elif 'denoiser_state_dict' in checkpoint:
                # 只加载去噪器
                self.model.denoiser.load_state_dict(checkpoint['denoiser_state_dict'])
            print(f"Loaded checkpoint from {self.checkpoint_path}")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 初始化扩散过程
        self.diffusion = GaussianDiffusion(
            num_timesteps=self.config['diffusion']['num_timesteps'],
            noise_schedule=self.config['diffusion']['noise_schedule'],
            beta_start=self.config['diffusion']['beta_start'],
            beta_end=self.config['diffusion']['beta_end']
        ).to(self.device)
        
        # 初始化tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config['model']['sequence_encoder']['pretrained_model']
        )
    
    def _setup_data(self):
        """设置数据加载器"""
        # 数据路径
        data_dir = Path(self.config['data']['data_dir'])
        val_file = data_dir / self.config['data']['val_file']
        
        # 创建验证数据集
        self.val_dataset = PeptideDataset(
            data_file=val_file,
            tokenizer=self.tokenizer,
            max_length=self.config['data']['max_length']
        )
        
        # 创建数据加载器
        collator = PeptideCollator(
            tokenizer=self.tokenizer,
            max_length=self.config['data']['max_length']
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=32,  # 评估用较大批次
            shuffle=False,
            collate_fn=collator,
            num_workers=0
        )
    
    def evaluate_all(self) -> Dict:
        """执行所有评估"""
        print("Starting comprehensive Stage 1 evaluation...")
        
        # 1. 去噪质量评估
        print("\n1. Evaluating denoising quality...")
        self.results['metrics']['denoising'] = self.evaluate_denoising_quality()
        
        # 2. 重建准确性评估
        print("\n2. Evaluating reconstruction accuracy...")
        self.results['metrics']['reconstruction'] = self.evaluate_reconstruction_accuracy()
        
        # 3. 嵌入空间质量评估
        print("\n3. Evaluating embedding space quality...")
        self.results['metrics']['embedding'] = self.evaluate_embedding_space()
        
        # 4. 梯度流分析
        print("\n4. Analyzing gradient flow...")
        self.results['metrics']['gradients'] = self.analyze_gradient_flow()
        
        # 5. 时间步性能分析
        print("\n5. Analyzing timestep performance...")
        self.results['metrics']['timesteps'] = self.analyze_timestep_performance()
        
        # 6. 结构特征利用率
        print("\n6. Evaluating structure feature utilization...")
        self.results['metrics']['structure'] = self.evaluate_structure_utilization()
        
        # 7. 噪声鲁棒性评估
        print("\n7. Evaluating noise robustness...")
        self.results['metrics']['robustness'] = self.evaluate_noise_robustness()
        
        # 8. 生成质量评估（采样）
        print("\n8. Evaluating generation quality...")
        self.results['metrics']['generation'] = self.evaluate_generation_quality()
        
        return self.results
    
    def evaluate_denoising_quality(self) -> Dict:
        """评估去噪质量"""
        metrics = defaultdict(list)
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Denoising evaluation"):
                # 移动数据到设备
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # 获取序列嵌入
                sequence_embeds = self.model.sequence_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                ).last_hidden_state
                
                # 测试不同噪声水平
                for noise_level in [0.1, 0.3, 0.5, 0.7, 0.9]:
                    t = torch.full((input_ids.size(0),), 
                                 int(noise_level * self.diffusion.num_timesteps),
                                 device=self.device, dtype=torch.long)
                    
                    # 添加噪声
                    noise = torch.randn_like(sequence_embeds)
                    noisy_embeds = self.diffusion.q_sample(sequence_embeds, t, noise)
                    
                    # 预测噪声
                    predicted_noise = self.model.denoiser(
                        noisy_embeds, t,
                        condition=batch.get('peptide_type'),
                        structure_embeds=batch.get('structure_embeds')
                    )
                    
                    # 计算误差
                    mse = nn.functional.mse_loss(predicted_noise, noise).item()
                    mae = nn.functional.l1_loss(predicted_noise, noise).item()
                    
                    # 计算信噪比
                    signal_power = torch.mean(sequence_embeds ** 2).item()
                    noise_power = torch.mean(noise ** 2).item()
                    snr = 10 * np.log10(signal_power / (noise_power + 1e-8))
                    
                    # 计算去噪后的信噪比
                    denoised = noisy_embeds - predicted_noise
                    residual_noise = denoised - sequence_embeds
                    residual_power = torch.mean(residual_noise ** 2).item()
                    denoised_snr = 10 * np.log10(signal_power / (residual_power + 1e-8))
                    
                    metrics[f'mse_noise_{noise_level}'].append(mse)
                    metrics[f'mae_noise_{noise_level}'].append(mae)
                    metrics[f'snr_improvement_{noise_level}'].append(denoised_snr - snr)
        
        # 聚合指标
        aggregated = {}
        for key, values in metrics.items():
            aggregated[key] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }
        
        return aggregated
    
    def evaluate_reconstruction_accuracy(self) -> Dict:
        """评估重建准确性"""
        metrics = {
            'sequence_accuracy': [],
            'token_accuracy': [],
            'edit_distance': [],
            'perplexity': []
        }
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Reconstruction evaluation"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # 完整的加噪-去噪流程
                sequence_embeds = self.model.sequence_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                ).last_hidden_state
                
                # 使用中等噪声水平
                t = torch.full((input_ids.size(0),), 
                             self.diffusion.num_timesteps // 2,
                             device=self.device, dtype=torch.long)
                
                noise = torch.randn_like(sequence_embeds)
                noisy_embeds = self.diffusion.q_sample(sequence_embeds, t, noise)
                
                # 去噪
                predicted_noise = self.model.denoiser(
                    noisy_embeds, t,
                    condition=batch.get('peptide_type'),
                    structure_embeds=batch.get('structure_embeds')
                )
                
                denoised_embeds = noisy_embeds - predicted_noise
                
                # 解码为序列
                if hasattr(self.model, 'sequence_decoder'):
                    logits = self.model.sequence_decoder(denoised_embeds)
                    predicted_ids = torch.argmax(logits, dim=-1)
                    
                    # 计算准确率
                    mask = attention_mask.bool()
                    correct_tokens = (predicted_ids == input_ids) & mask
                    token_acc = correct_tokens.sum().item() / mask.sum().item()
                    
                    # 计算序列级准确率
                    seq_acc = (correct_tokens.sum(dim=1) == mask.sum(dim=1)).float().mean().item()
                    
                    # 计算困惑度
                    loss = nn.functional.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        input_ids.view(-1),
                        reduction='none'
                    )
                    loss = loss.view(input_ids.size())
                    loss = (loss * mask.float()).sum(dim=1) / mask.sum(dim=1).float()
                    perplexity = torch.exp(loss).mean().item()
                    
                    metrics['token_accuracy'].append(token_acc)
                    metrics['sequence_accuracy'].append(seq_acc)
                    metrics['perplexity'].append(perplexity)
                
                # 计算嵌入空间的重建误差
                reconstruction_error = nn.functional.mse_loss(
                    denoised_embeds, sequence_embeds
                ).item()
                metrics['edit_distance'].append(reconstruction_error)
        
        # 聚合结果
        aggregated = {}
        for key, values in metrics.items():
            if values:  # 确保有数据
                aggregated[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values)
                }
        
        return aggregated
    
    def evaluate_embedding_space(self) -> Dict:
        """评估嵌入空间质量"""
        embeddings = []
        labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Collecting embeddings"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # 获取嵌入
                sequence_embeds = self.model.sequence_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                ).last_hidden_state
                
                # 平均池化得到序列级嵌入
                mask_expanded = attention_mask.unsqueeze(-1).expand(sequence_embeds.size())
                sum_embeddings = torch.sum(sequence_embeds * mask_expanded, dim=1)
                sum_mask = mask_expanded.sum(dim=1).clamp(min=1e-9)
                mean_embeddings = sum_embeddings / sum_mask
                
                embeddings.append(mean_embeddings.cpu().numpy())
                if 'peptide_type' in batch:
                    labels.extend(batch['peptide_type'])
        
        embeddings = np.vstack(embeddings)
        
        # 计算嵌入空间指标
        metrics = {}
        
        # 1. 内在维度估计（使用PCA）
        pca = PCA(n_components=min(50, embeddings.shape[0]-1))
        pca.fit(embeddings)
        explained_variance_ratio = pca.explained_variance_ratio_
        
        # 找到解释90%方差所需的维度数
        cumsum = np.cumsum(explained_variance_ratio)
        intrinsic_dim = np.argmax(cumsum >= 0.9) + 1
        
        metrics['intrinsic_dimension'] = int(intrinsic_dim)
        metrics['explained_variance_90'] = float(cumsum[intrinsic_dim-1])
        
        # 2. 嵌入分布统计
        metrics['embedding_stats'] = {
            'mean_norm': float(np.mean(np.linalg.norm(embeddings, axis=1))),
            'std_norm': float(np.std(np.linalg.norm(embeddings, axis=1))),
            'sparsity': float(np.mean(np.abs(embeddings) < 0.01))  # 稀疏性
        }
        
        # 3. 类别分离度（如果有标签）
        if labels:
            unique_labels = list(set(labels))
            if len(unique_labels) > 1:
                # 计算类内和类间距离
                intra_distances = []
                inter_distances = []
                
                for label in unique_labels:
                    label_mask = np.array([l == label for l in labels])
                    label_embeds = embeddings[label_mask]
                    other_embeds = embeddings[~label_mask]
                    
                    if len(label_embeds) > 1:
                        # 类内距离
                        for i in range(len(label_embeds)):
                            for j in range(i+1, len(label_embeds)):
                                dist = np.linalg.norm(label_embeds[i] - label_embeds[j])
                                intra_distances.append(dist)
                        
                        # 类间距离（采样以避免过多计算）
                        sample_size = min(100, len(label_embeds) * len(other_embeds))
                        for _ in range(sample_size):
                            i = np.random.randint(len(label_embeds))
                            j = np.random.randint(len(other_embeds))
                            dist = np.linalg.norm(label_embeds[i] - other_embeds[j])
                            inter_distances.append(dist)
                
                if intra_distances and inter_distances:
                    metrics['class_separation'] = {
                        'mean_intra_distance': float(np.mean(intra_distances)),
                        'mean_inter_distance': float(np.mean(inter_distances)),
                        'separation_ratio': float(np.mean(inter_distances) / (np.mean(intra_distances) + 1e-8))
                    }
        
        # 4. 嵌入空间的各向同性
        # 计算协方差矩阵的特征值
        cov_matrix = np.cov(embeddings.T)
        eigenvalues = np.linalg.eigvalsh(cov_matrix)
        eigenvalues = eigenvalues[eigenvalues > 1e-8]  # 过滤掉接近零的特征值
        
        # 计算各向同性指标
        isotropy = np.min(eigenvalues) / np.max(eigenvalues) if len(eigenvalues) > 0 else 0
        metrics['isotropy'] = float(isotropy)
        
        return metrics
    
    def analyze_gradient_flow(self) -> Dict:
        """分析梯度流"""
        metrics = {
            'gradient_norms': {},
            'gradient_variance': {},
            'vanishing_gradient_ratio': {}
        }
        
        # 启用梯度计算
        self.model.train()
        
        # 收集各层的梯度
        layer_gradients = defaultdict(list)
        
        for batch_idx, batch in enumerate(tqdm(self.val_loader, desc="Gradient analysis")):
            if batch_idx >= 10:  # 只分析前10个批次
                break
            
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            
            # 前向传播
            sequence_embeds = self.model.sequence_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            ).last_hidden_state
            
            t = torch.randint(0, self.diffusion.num_timesteps, (input_ids.size(0),), device=self.device)
            noise = torch.randn_like(sequence_embeds)
            noisy_embeds = self.diffusion.q_sample(sequence_embeds, t, noise)
            
            # 计算损失并反向传播
            predicted_noise = self.model.denoiser(
                noisy_embeds, t,
                condition=batch.get('peptide_type'),
                structure_embeds=batch.get('structure_embeds')
            )
            
            loss = nn.functional.mse_loss(predicted_noise, noise)
            loss.backward()
            
            # 收集梯度
            for name, param in self.model.denoiser.named_parameters():
                if param.grad is not None:
                    grad_norm = param.grad.norm().item()
                    layer_gradients[name].append(grad_norm)
            
            # 清零梯度
            self.model.zero_grad()
        
        # 分析梯度统计
        for layer_name, grad_norms in layer_gradients.items():
            if grad_norms:
                metrics['gradient_norms'][layer_name] = {
                    'mean': float(np.mean(grad_norms)),
                    'std': float(np.std(grad_norms)),
                    'max': float(np.max(grad_norms)),
                    'min': float(np.min(grad_norms))
                }
                
                # 梯度消失比例
                vanishing_threshold = 1e-6
                vanishing_ratio = sum(g < vanishing_threshold for g in grad_norms) / len(grad_norms)
                metrics['vanishing_gradient_ratio'][layer_name] = float(vanishing_ratio)
        
        # 恢复评估模式
        self.model.eval()
        
        return metrics
    
    def analyze_timestep_performance(self) -> Dict:
        """分析不同时间步的性能"""
        timestep_metrics = defaultdict(list)
        
        # 定义要测试的时间步
        test_timesteps = [0, 100, 250, 500, 750, 999]
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Timestep analysis"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                sequence_embeds = self.model.sequence_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                ).last_hidden_state
                
                for timestep in test_timesteps:
                    t = torch.full((input_ids.size(0),), timestep, device=self.device, dtype=torch.long)
                    
                    # 添加噪声
                    noise = torch.randn_like(sequence_embeds)
                    noisy_embeds = self.diffusion.q_sample(sequence_embeds, t, noise)
                    
                    # 预测噪声
                    predicted_noise = self.model.denoiser(
                        noisy_embeds, t,
                        condition=batch.get('peptide_type'),
                        structure_embeds=batch.get('structure_embeds')
                    )
                    
                    # 计算误差
                    mse = nn.functional.mse_loss(predicted_noise, noise).item()
                    
                    # 计算预测的统计特性
                    pred_mean = predicted_noise.mean().item()
                    pred_std = predicted_noise.std().item()
                    
                    timestep_metrics[f't_{timestep}_mse'].append(mse)
                    timestep_metrics[f't_{timestep}_pred_mean'].append(pred_mean)
                    timestep_metrics[f't_{timestep}_pred_std'].append(pred_std)
        
        # 聚合结果
        aggregated = {}
        for key, values in timestep_metrics.items():
            aggregated[key] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values))
            }
        
        # 计算性能曲线
        mse_by_timestep = []
        for t in test_timesteps:
            key = f't_{t}_mse'
            if key in aggregated:
                mse_by_timestep.append(aggregated[key]['mean'])
        
        aggregated['performance_curve'] = {
            'timesteps': test_timesteps,
            'mse_values': mse_by_timestep
        }
        
        return aggregated
    
    def evaluate_structure_utilization(self) -> Dict:
        """评估结构特征利用率"""
        metrics = {
            'structure_impact': {},
            'attention_weights': {},
            'feature_importance': {}
        }
        
        with torch.no_grad():
            structure_impacts = []
            no_structure_losses = []
            with_structure_losses = []
            
            for batch in tqdm(self.val_loader, desc="Structure utilization"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                sequence_embeds = self.model.sequence_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                ).last_hidden_state
                
                t = torch.randint(0, self.diffusion.num_timesteps, (input_ids.size(0),), device=self.device)
                noise = torch.randn_like(sequence_embeds)
                noisy_embeds = self.diffusion.q_sample(sequence_embeds, t, noise)
                
                # 无结构特征的预测
                pred_no_structure = self.model.denoiser(
                    noisy_embeds, t,
                    condition=batch.get('peptide_type'),
                    structure_embeds=None
                )
                loss_no_structure = nn.functional.mse_loss(pred_no_structure, noise).item()
                no_structure_losses.append(loss_no_structure)
                
                # 有结构特征的预测
                if 'structure_embeds' in batch and batch['structure_embeds'] is not None:
                    pred_with_structure = self.model.denoiser(
                        noisy_embeds, t,
                        condition=batch.get('peptide_type'),
                        structure_embeds=batch['structure_embeds'].to(self.device)
                    )
                    loss_with_structure = nn.functional.mse_loss(pred_with_structure, noise).item()
                    with_structure_losses.append(loss_with_structure)
                    
                    # 计算结构特征的影响
                    impact = (loss_no_structure - loss_with_structure) / (loss_no_structure + 1e-8)
                    structure_impacts.append(impact)
        
        # 聚合结果
        if structure_impacts:
            metrics['structure_impact'] = {
                'mean_improvement': float(np.mean(structure_impacts)),
                'std_improvement': float(np.std(structure_impacts)),
                'positive_impact_ratio': float(sum(s > 0 for s in structure_impacts) / len(structure_impacts))
            }
        
        metrics['loss_comparison'] = {
            'mean_loss_no_structure': float(np.mean(no_structure_losses)),
            'mean_loss_with_structure': float(np.mean(with_structure_losses)) if with_structure_losses else None
        }
        
        return metrics
    
    def evaluate_noise_robustness(self) -> Dict:
        """评估噪声鲁棒性"""
        metrics = defaultdict(list)
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Robustness evaluation"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                sequence_embeds = self.model.sequence_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                ).last_hidden_state
                
                # 测试不同强度的扰动
                for perturbation_scale in [0.01, 0.05, 0.1, 0.2]:
                    # 添加输入扰动
                    perturbation = torch.randn_like(sequence_embeds) * perturbation_scale
                    perturbed_embeds = sequence_embeds + perturbation
                    
                    t = torch.full((input_ids.size(0),), 500, device=self.device, dtype=torch.long)
                    noise = torch.randn_like(sequence_embeds)
                    
                    # 原始输入的预测
                    noisy_original = self.diffusion.q_sample(sequence_embeds, t, noise)
                    pred_original = self.model.denoiser(
                        noisy_original, t,
                        condition=batch.get('peptide_type'),
                        structure_embeds=batch.get('structure_embeds')
                    )
                    
                    # 扰动输入的预测
                    noisy_perturbed = self.diffusion.q_sample(perturbed_embeds, t, noise)
                    pred_perturbed = self.model.denoiser(
                        noisy_perturbed, t,
                        condition=batch.get('peptide_type'),
                        structure_embeds=batch.get('structure_embeds')
                    )
                    
                    # 计算预测的稳定性
                    prediction_diff = nn.functional.mse_loss(pred_original, pred_perturbed).item()
                    relative_change = prediction_diff / (nn.functional.mse_loss(pred_original, torch.zeros_like(pred_original)).item() + 1e-8)
                    
                    metrics[f'perturbation_{perturbation_scale}_diff'].append(prediction_diff)
                    metrics[f'perturbation_{perturbation_scale}_relative'].append(relative_change)
        
        # 聚合结果
        aggregated = {}
        for key, values in metrics.items():
            aggregated[key] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values))
            }
        
        return aggregated
    
    def evaluate_generation_quality(self) -> Dict:
        """评估生成质量"""
        generated_sequences = []
        reference_sequences = []
        
        # 收集参考序列
        for batch in self.val_loader:
            for ids in batch['input_ids']:
                seq = self.tokenizer.decode(ids, skip_special_tokens=True)
                reference_sequences.append(seq)
            if len(reference_sequences) >= 100:
                break
        
        # 生成新序列
        with torch.no_grad():
            for i in tqdm(range(10), desc="Generating samples"):  # 生成10批
                batch_size = 10
                
                # 从噪声开始生成
                shape = (batch_size, self.config['data']['max_length'], self.model.denoiser.hidden_dim)
                x = torch.randn(shape, device=self.device)
                
                # 逆扩散过程
                for t in reversed(range(self.diffusion.num_timesteps)):
                    t_batch = torch.full((batch_size,), t, device=self.device, dtype=torch.long)
                    
                    # 预测噪声
                    predicted_noise = self.model.denoiser(x, t_batch)
                    
                    # 更新x
                    alpha = self.diffusion.alphas[t]
                    alpha_prev = self.diffusion.alphas[t-1] if t > 0 else 1.0
                    beta = 1 - alpha / alpha_prev
                    
                    x = (x - beta * predicted_noise / np.sqrt(1 - alpha)) / np.sqrt(alpha / alpha_prev)
                    
                    # 添加噪声（除了最后一步）
                    if t > 0:
                        noise = torch.randn_like(x)
                        x = x + np.sqrt(beta) * noise
                
                # 解码为序列
                if hasattr(self.model, 'sequence_decoder'):
                    logits = self.model.sequence_decoder(x)
                    predicted_ids = torch.argmax(logits, dim=-1)
                    
                    for ids in predicted_ids:
                        seq = self.tokenizer.decode(ids, skip_special_tokens=True)
                        generated_sequences.append(seq)
        
        # 计算生成质量指标
        if generated_sequences:
            metrics = compute_sequence_metrics(generated_sequences, reference_sequences)
        else:
            metrics = {'error': 'No sequences generated'}
        
        return metrics
    
    def save_results(self, output_dir: str):
        """保存评估结果"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存JSON结果
        json_path = output_path / f"evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        print(f"Results saved to {json_path}")
        
        # 生成可视化报告
        self.generate_report(output_path)
    
    def generate_report(self, output_dir: Path):
        """生成可视化报告"""
        # 创建图表
        fig, axes = plt.subplots(3, 3, figsize=(15, 15))
        fig.suptitle('Stage 1 Training Evaluation Report', fontsize=16)
        
        # 1. 去噪质量 vs 噪声水平
        if 'denoising' in self.results['metrics']:
            ax = axes[0, 0]
            noise_levels = [0.1, 0.3, 0.5, 0.7, 0.9]
            mse_values = []
            for level in noise_levels:
                key = f'mse_noise_{level}'
                if key in self.results['metrics']['denoising']:
                    mse_values.append(self.results['metrics']['denoising'][key]['mean'])
            
            if mse_values:
                ax.plot(noise_levels, mse_values, 'o-')
                ax.set_xlabel('Noise Level')
                ax.set_ylabel('MSE')
                ax.set_title('Denoising Quality')
                ax.grid(True)
        
        # 2. 时间步性能
        if 'timesteps' in self.results['metrics']:
            ax = axes[0, 1]
            perf = self.results['metrics']['timesteps'].get('performance_curve', {})
            if 'timesteps' in perf and 'mse_values' in perf:
                ax.plot(perf['timesteps'], perf['mse_values'], 'o-')
                ax.set_xlabel('Timestep')
                ax.set_ylabel('MSE')
                ax.set_title('Timestep Performance')
                ax.grid(True)
        
        # 3. 嵌入空间统计
        if 'embedding' in self.results['metrics']:
            ax = axes[0, 2]
            embed_stats = self.results['metrics']['embedding'].get('embedding_stats', {})
            if embed_stats:
                labels = list(embed_stats.keys())
                values = list(embed_stats.values())
                ax.bar(labels, values)
                ax.set_title('Embedding Statistics')
                ax.tick_params(axis='x', rotation=45)
        
        # 4. 梯度流分析
        if 'gradients' in self.results['metrics']:
            ax = axes[1, 0]
            grad_norms = self.results['metrics']['gradients'].get('gradient_norms', {})
            if grad_norms:
                layer_names = list(grad_norms.keys())[:10]  # 只显示前10层
                mean_norms = [grad_norms[name]['mean'] for name in layer_names]
                ax.bar(range(len(layer_names)), mean_norms)
                ax.set_xlabel('Layer Index')
                ax.set_ylabel('Mean Gradient Norm')
                ax.set_title('Gradient Flow')
                ax.grid(True)
        
        # 5. 结构特征影响
        if 'structure' in self.results['metrics']:
            ax = axes[1, 1]
            struct_impact = self.results['metrics']['structure'].get('structure_impact', {})
            if struct_impact:
                labels = ['Improvement', 'Positive Ratio']
                values = [
                    struct_impact.get('mean_improvement', 0),
                    struct_impact.get('positive_impact_ratio', 0)
                ]
                ax.bar(labels, values)
                ax.set_title('Structure Feature Impact')
                ax.set_ylabel('Value')
        
        # 6. 噪声鲁棒性
        if 'robustness' in self.results['metrics']:
            ax = axes[1, 2]
            perturbations = [0.01, 0.05, 0.1, 0.2]
            relative_changes = []
            for p in perturbations:
                key = f'perturbation_{p}_relative'
                if key in self.results['metrics']['robustness']:
                    relative_changes.append(self.results['metrics']['robustness'][key]['mean'])
            
            if relative_changes:
                ax.plot(perturbations, relative_changes, 'o-')
                ax.set_xlabel('Perturbation Scale')
                ax.set_ylabel('Relative Change')
                ax.set_title('Noise Robustness')
                ax.grid(True)
        
        # 7. 重建准确性
        if 'reconstruction' in self.results['metrics']:
            ax = axes[2, 0]
            recon = self.results['metrics']['reconstruction']
            if recon:
                metrics_names = ['Token Acc', 'Seq Acc', 'Perplexity']
                metrics_values = [
                    recon.get('token_accuracy', {}).get('mean', 0),
                    recon.get('sequence_accuracy', {}).get('mean', 0),
                    recon.get('perplexity', {}).get('mean', 0) / 100  # 缩放以便显示
                ]
                ax.bar(metrics_names, metrics_values)
                ax.set_title('Reconstruction Metrics')
                ax.set_ylabel('Value')
        
        # 8. 类别分离度
        if 'embedding' in self.results['metrics']:
            ax = axes[2, 1]
            class_sep = self.results['metrics']['embedding'].get('class_separation', {})
            if class_sep:
                labels = ['Intra-class', 'Inter-class']
                values = [
                    class_sep.get('mean_intra_distance', 0),
                    class_sep.get('mean_inter_distance', 0)
                ]
                ax.bar(labels, values)
                ax.set_title('Class Separation')
                ax.set_ylabel('Distance')
        
        # 9. 生成质量
        if 'generation' in self.results['metrics']:
            ax = axes[2, 2]
            gen_metrics = self.results['metrics']['generation']
            if gen_metrics and 'error' not in gen_metrics:
                metrics_to_show = ['uniqueness', 'aa_diversity', 'avg_similarity']
                labels = []
                values = []
                for metric in metrics_to_show:
                    if metric in gen_metrics:
                        labels.append(metric)
                        values.append(gen_metrics[metric])
                
                if values:
                    ax.bar(labels, values)
                    ax.set_title('Generation Quality')
                    ax.tick_params(axis='x', rotation=45)
        
        # 调整布局并保存
        plt.tight_layout()
        fig_path = output_dir / f"evaluation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Report saved to {fig_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Evaluate Stage 1 training')
    parser.add_argument('--config', type=str, required=True, help='Config file path')
    parser.add_argument('--checkpoint', type=str, required=True, help='Checkpoint path')
    parser.add_argument('--output', type=str, default='./evaluation_results', help='Output directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # 创建评估器
    evaluator = Stage1Evaluator(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        device=args.device
    )
    
    # 执行评估
    results = evaluator.evaluate_all()
    
    # 保存结果
    evaluator.save_results(args.output)
    
    # 打印摘要
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    
    for category, metrics in results['metrics'].items():
        print(f"\n{category.upper()}:")
        if isinstance(metrics, dict):
            for key, value in metrics.items():
                if isinstance(value, dict) and 'mean' in value:
                    print(f"  {key}: {value['mean']:.4f} (±{value.get('std', 0):.4f})")
                elif isinstance(value, (int, float)):
                    print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()