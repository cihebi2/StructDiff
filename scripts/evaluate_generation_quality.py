#!/usr/bin/env python3
"""
综合模型生成序列质量评估系统
评估多个训练模型的生成序列质量，提供全面的评价指标
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import pandas as pd
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from structdiff.models.structdiff import StructDiff
from structdiff.diffusion.gaussian_diffusion import GaussianDiffusion
from structdiff.data.dataset import PeptideDataset
from structdiff.data.collator import PeptideCollator
from structdiff.metrics.sequence_metrics import compute_sequence_metrics
from torch.utils.data import DataLoader

class GenerationQualityEvaluator:
    """生成序列质量综合评估器"""
    
    def __init__(self, config_path: str, device: str = None):
        """
        初始化评估器
        
        Args:
            config_path: 配置文件路径
            device: 设备 (cuda/cpu)
        """
        import yaml
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔧 使用设备: {self.device}")
        
        # 初始化模型
        self._init_models()
        
        # 加载参考数据集
        self._load_reference_data()
        
        # 评估结果存储
        self.results = {}
        
    def _init_models(self):
        """初始化评估所需的模型"""
        # 初始化扩散模型
        self.model = StructDiff(self.config).to(self.device)
        self.diffusion = GaussianDiffusion(
            timesteps=self.config.get('diffusion', {}).get('timesteps', 1000),
            beta_schedule=self.config.get('diffusion', {}).get('beta_schedule', 'linear')
        )
        
        # 尝试加载外部评估模型
        self.external_models = {}
        
        # ESM-2 for perplexity
        try:
            from transformers import AutoTokenizer, AutoModelForMaskedLM
            model_name = 'facebook/esm2_t6_8M_UR50D'
            self.esm2_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.esm2_model = AutoModelForMaskedLM.from_pretrained(model_name).to(self.device)
            self.esm2_model.eval()
            self.external_models['esm2'] = True
            print("✅ ESM-2模型加载成功")
        except Exception as e:
            print(f"⚠️ ESM-2模型加载失败: {e}")
            self.external_models['esm2'] = False
            
        # ESMFold for structure quality
        try:
            from structdiff.models.esmfold_wrapper import ESMFoldWrapper
            self.esmfold = ESMFoldWrapper(device=self.device)
            self.external_models['esmfold'] = self.esmfold.available
            if self.esmfold.available:
                print("✅ ESMFold模型加载成功")
            else:
                print("⚠️ ESMFold模型不可用")
        except Exception as e:
            print(f"⚠️ ESMFold加载失败: {e}")
            self.external_models['esmfold'] = False
    
    def _load_reference_data(self):
        """加载参考数据集"""
        try:
            # 加载训练数据作为参考
            train_data_path = self.config.get('data', {}).get('train_file', 'data/processed/train.csv')
            if Path(train_data_path).exists():
                df = pd.read_csv(train_data_path)
                self.reference_sequences = df['sequence'].tolist()
                self.reference_types = df.get('peptide_type', pd.Series(['unknown']*len(df))).tolist()
                print(f"✅ 加载了 {len(self.reference_sequences)} 条参考序列")
            else:
                self.reference_sequences = []
                self.reference_types = []
                print("⚠️ 未找到参考数据集")
        except Exception as e:
            print(f"⚠️ 加载参考数据失败: {e}")
            self.reference_sequences = []
            self.reference_types = []
    
    def evaluate_checkpoint(self, checkpoint_path: str, num_samples: int = 100, 
                           batch_size: int = 50, name: str = None) -> Dict:
        """
        评估单个检查点的生成质量
        
        Args:
            checkpoint_path: 模型检查点路径
            num_samples: 生成样本数量
            batch_size: 批次大小
            name: 评估名称
            
        Returns:
            评估结果字典
        """
        print(f"\n📊 评估检查点: {checkpoint_path}")
        
        # 加载模型
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            elif 'decoder_state_dict' in checkpoint:
                # 处理分离式训练的检查点
                if hasattr(self.model, 'decoder'):
                    self.model.decoder.load_state_dict(checkpoint['decoder_state_dict'])
                if 'denoiser_state_dict' in checkpoint and hasattr(self.model, 'denoiser'):
                    self.model.denoiser.load_state_dict(checkpoint['denoiser_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            self.model.eval()
            print("✅ 模型加载成功")
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            return {}
        
        # 生成序列
        generated_sequences = self._generate_sequences(num_samples, batch_size)
        
        if not generated_sequences:
            print("❌ 序列生成失败")
            return {}
        
        # 计算评估指标
        metrics = self._compute_all_metrics(generated_sequences)
        
        # 添加元信息
        metrics['checkpoint'] = checkpoint_path
        metrics['name'] = name or Path(checkpoint_path).stem
        metrics['num_samples'] = len(generated_sequences)
        metrics['timestamp'] = datetime.now().isoformat()
        
        return metrics
    
    def _generate_sequences(self, num_samples: int, batch_size: int) -> List[str]:
        """生成序列样本"""
        generated = []
        num_batches = (num_samples + batch_size - 1) // batch_size
        
        print(f"🔄 生成 {num_samples} 个序列...")
        
        with torch.no_grad():
            for batch_idx in range(num_batches):
                current_batch_size = min(batch_size, num_samples - batch_idx * batch_size)
                
                # 随机采样长度 (15-50 氨基酸)
                lengths = torch.randint(15, 51, (current_batch_size,)).to(self.device)
                
                # 生成噪声
                x_T = torch.randn(current_batch_size, lengths.max(), self.model.embedding_dim).to(self.device)
                
                # 创建掩码
                mask = torch.zeros(current_batch_size, lengths.max(), dtype=torch.bool).to(self.device)
                for i, length in enumerate(lengths):
                    mask[i, :length] = True
                
                # 逆扩散生成
                x_0 = self.diffusion.sample(
                    self.model,
                    x_T,
                    mask=mask,
                    progress_bar=False
                )
                
                # 解码为序列
                sequences = self._decode_sequences(x_0, mask)
                generated.extend(sequences)
                
                print(f"  批次 {batch_idx+1}/{num_batches} 完成")
        
        print(f"✅ 生成了 {len(generated)} 个序列")
        return generated
    
    def _decode_sequences(self, embeddings: torch.Tensor, mask: torch.Tensor) -> List[str]:
        """将嵌入向量解码为氨基酸序列"""
        # 标准氨基酸字母表
        AA_VOCAB = 'ACDEFGHIKLMNPQRSTVWY'
        
        sequences = []
        batch_size = embeddings.shape[0]
        
        # 简单的最近邻解码
        for i in range(batch_size):
            seq_len = mask[i].sum().item()
            seq_emb = embeddings[i, :seq_len]
            
            # 投影到氨基酸空间并选择最近的氨基酸
            # 这里使用简化的解码方法
            seq_indices = torch.argmax(seq_emb[:, :20], dim=-1).cpu().numpy()
            seq = ''.join([AA_VOCAB[idx % len(AA_VOCAB)] for idx in seq_indices])
            sequences.append(seq)
        
        return sequences
    
    def _compute_all_metrics(self, sequences: List[str]) -> Dict:
        """计算所有评估指标"""
        metrics = {}
        
        # 1. 基础统计指标
        metrics.update(self._compute_basic_metrics(sequences))
        
        # 2. 多样性指标
        metrics.update(self._compute_diversity_metrics(sequences))
        
        # 3. 质量指标
        metrics.update(self._compute_quality_metrics(sequences))
        
        # 4. 与参考序列的比较
        if self.reference_sequences:
            metrics.update(self._compute_reference_metrics(sequences))
        
        # 5. 生物学相关指标
        metrics.update(self._compute_biological_metrics(sequences))
        
        return metrics
    
    def _compute_basic_metrics(self, sequences: List[str]) -> Dict:
        """计算基础统计指标"""
        lengths = [len(seq) for seq in sequences]
        
        return {
            'basic_stats': {
                'num_sequences': len(sequences),
                'avg_length': np.mean(lengths),
                'std_length': np.std(lengths),
                'min_length': np.min(lengths),
                'max_length': np.max(lengths),
                'median_length': np.median(lengths)
            }
        }
    
    def _compute_diversity_metrics(self, sequences: List[str]) -> Dict:
        """计算多样性指标"""
        # 序列唯一性
        unique_sequences = set(sequences)
        uniqueness = len(unique_sequences) / len(sequences) if sequences else 0
        
        # 氨基酸分布
        all_aas = ''.join(sequences)
        aa_counts = Counter(all_aas)
        total_aas = len(all_aas)
        
        # Shannon熵
        if total_aas > 0:
            aa_probs = {aa: count/total_aas for aa, count in aa_counts.items()}
            shannon_entropy = -sum(p * np.log2(p) for p in aa_probs.values() if p > 0)
        else:
            shannon_entropy = 0
        
        # 序列内多样性
        intra_diversity = [len(set(seq))/len(seq) if seq else 0 for seq in sequences]
        
        return {
            'diversity': {
                'sequence_uniqueness': uniqueness,
                'unique_count': len(unique_sequences),
                'aa_shannon_entropy': shannon_entropy,
                'avg_intra_diversity': np.mean(intra_diversity),
                'aa_types_used': len(aa_counts),
                'duplicate_ratio': 1 - uniqueness
            }
        }
    
    def _compute_quality_metrics(self, sequences: List[str]) -> Dict:
        """计算质量指标"""
        metrics = {'quality': {}}
        
        # ESM-2 perplexity
        if self.external_models.get('esm2', False):
            perplexities = []
            for seq in sequences[:50]:  # 限制数量以节省时间
                ppl = self._compute_esm2_perplexity(seq)
                if ppl is not None:
                    perplexities.append(ppl)
            
            if perplexities:
                metrics['quality']['esm2_perplexity'] = np.mean(perplexities)
                metrics['quality']['esm2_ppl_std'] = np.std(perplexities)
        
        # ESMFold pLDDT
        if self.external_models.get('esmfold', False):
            plddts = []
            for seq in sequences[:20]:  # ESMFold较慢，限制数量
                plddt = self._compute_plddt(seq)
                if plddt is not None:
                    plddts.append(plddt)
            
            if plddts:
                metrics['quality']['avg_plddt'] = np.mean(plddts)
                metrics['quality']['plddt_std'] = np.std(plddts)
        
        # 序列有效性检查
        valid_count = sum(1 for seq in sequences if self._is_valid_sequence(seq))
        metrics['quality']['validity_ratio'] = valid_count / len(sequences) if sequences else 0
        
        return metrics
    
    def _compute_reference_metrics(self, sequences: List[str]) -> Dict:
        """计算与参考序列的比较指标"""
        from difflib import SequenceMatcher
        
        # 计算与最近参考序列的相似度
        max_similarities = []
        avg_similarities = []
        
        for gen_seq in sequences[:100]:  # 限制计算量
            similarities = []
            for ref_seq in self.reference_sequences[:100]:
                ratio = SequenceMatcher(None, gen_seq, ref_seq).ratio()
                similarities.append(ratio)
            
            if similarities:
                max_similarities.append(max(similarities))
                avg_similarities.append(np.mean(similarities))
        
        # 长度分布比较
        gen_lengths = [len(seq) for seq in sequences]
        ref_lengths = [len(seq) for seq in self.reference_sequences]
        
        # KL散度计算长度分布差异
        length_kl = self._compute_kl_divergence(gen_lengths, ref_lengths)
        
        return {
            'reference_comparison': {
                'max_similarity': np.mean(max_similarities) if max_similarities else 0,
                'avg_similarity': np.mean(avg_similarities) if avg_similarities else 0,
                'length_kl_divergence': length_kl,
                'ref_avg_length': np.mean(ref_lengths) if ref_lengths else 0,
                'length_diff': abs(np.mean(gen_lengths) - np.mean(ref_lengths)) if ref_lengths else 0
            }
        }
    
    def _compute_biological_metrics(self, sequences: List[str]) -> Dict:
        """计算生物学相关指标"""
        metrics = {'biological': {}}
        
        # 疏水性分析
        hydrophobic_aas = set('AILMFWV')
        hydrophilic_aas = set('KRDENQ')
        
        hydrophobic_ratios = []
        hydrophilic_ratios = []
        charge_balances = []
        
        for seq in sequences:
            if not seq:
                continue
                
            hydrophobic = sum(1 for aa in seq if aa in hydrophobic_aas) / len(seq)
            hydrophilic = sum(1 for aa in seq if aa in hydrophilic_aas) / len(seq)
            
            # 电荷平衡
            positive = sum(1 for aa in seq if aa in 'KR')
            negative = sum(1 for aa in seq if aa in 'DE')
            charge_balance = (positive - negative) / len(seq)
            
            hydrophobic_ratios.append(hydrophobic)
            hydrophilic_ratios.append(hydrophilic)
            charge_balances.append(charge_balance)
        
        metrics['biological']['avg_hydrophobicity'] = np.mean(hydrophobic_ratios) if hydrophobic_ratios else 0
        metrics['biological']['avg_hydrophilicity'] = np.mean(hydrophilic_ratios) if hydrophilic_ratios else 0
        metrics['biological']['avg_charge_balance'] = np.mean(charge_balances) if charge_balances else 0
        metrics['biological']['charge_balance_std'] = np.std(charge_balances) if charge_balances else 0
        
        # 二级结构倾向
        helix_formers = set('AELM')
        sheet_formers = set('VIFY')
        loop_formers = set('GPST')
        
        structure_tendencies = []
        for seq in sequences:
            if not seq:
                continue
            helix = sum(1 for aa in seq if aa in helix_formers) / len(seq)
            sheet = sum(1 for aa in seq if aa in sheet_formers) / len(seq)
            loop = sum(1 for aa in seq if aa in loop_formers) / len(seq)
            structure_tendencies.append({'helix': helix, 'sheet': sheet, 'loop': loop})
        
        if structure_tendencies:
            metrics['biological']['avg_helix_tendency'] = np.mean([s['helix'] for s in structure_tendencies])
            metrics['biological']['avg_sheet_tendency'] = np.mean([s['sheet'] for s in structure_tendencies])
            metrics['biological']['avg_loop_tendency'] = np.mean([s['loop'] for s in structure_tendencies])
        
        return metrics
    
    def _compute_esm2_perplexity(self, sequence: str) -> Optional[float]:
        """使用ESM-2计算序列的伪困惑度"""
        try:
            # Tokenize
            inputs = self.esm2_tokenizer(sequence, return_tensors='pt').to(self.device)
            
            # Get model outputs
            with torch.no_grad():
                outputs = self.esm2_model(**inputs)
                logits = outputs.logits
            
            # Calculate perplexity
            # Shift targets
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = inputs['input_ids'][..., 1:].contiguous()
            
            # Calculate loss
            loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
            
            # Average loss and convert to perplexity
            avg_loss = loss.mean().item()
            perplexity = np.exp(avg_loss)
            
            return perplexity
            
        except Exception as e:
            print(f"⚠️ ESM-2 perplexity计算失败: {e}")
            return None
    
    def _compute_plddt(self, sequence: str) -> Optional[float]:
        """使用ESMFold计算pLDDT分数"""
        try:
            if not self.esmfold.available:
                return None
                
            # 预测结构
            with torch.no_grad():
                result = self.esmfold.predict_structure(sequence)
                
            if result and 'plddt' in result:
                return float(np.mean(result['plddt']))
            
            return None
            
        except Exception as e:
            print(f"⚠️ pLDDT计算失败: {e}")
            return None
    
    def _is_valid_sequence(self, sequence: str) -> bool:
        """检查序列是否有效"""
        # 标准氨基酸
        valid_aas = set('ACDEFGHIKLMNPQRSTVWY')
        
        # 检查长度
        if len(sequence) < 5 or len(sequence) > 100:
            return False
        
        # 检查是否只包含有效氨基酸
        if not all(aa in valid_aas for aa in sequence):
            return False
        
        # 检查是否有过多重复
        if len(set(sequence)) < 3:  # 至少需要3种不同的氨基酸
            return False
        
        return True
    
    def _compute_kl_divergence(self, dist1: List[float], dist2: List[float]) -> float:
        """计算两个分布的KL散度"""
        # 创建直方图
        min_val = min(min(dist1), min(dist2))
        max_val = max(max(dist1), max(dist2))
        bins = np.linspace(min_val, max_val, 20)
        
        hist1, _ = np.histogram(dist1, bins=bins)
        hist2, _ = np.histogram(dist2, bins=bins)
        
        # 归一化
        hist1 = hist1 + 1e-10  # 避免除零
        hist2 = hist2 + 1e-10
        hist1 = hist1 / hist1.sum()
        hist2 = hist2 / hist2.sum()
        
        # 计算KL散度
        kl = np.sum(hist1 * np.log(hist1 / hist2))
        
        return float(kl)
    
    def evaluate_multiple_checkpoints(self, checkpoint_paths: List[str], 
                                     num_samples: int = 100) -> pd.DataFrame:
        """
        评估多个检查点并生成比较报告
        
        Args:
            checkpoint_paths: 检查点路径列表
            num_samples: 每个模型生成的样本数
            
        Returns:
            评估结果DataFrame
        """
        all_results = []
        
        for path in checkpoint_paths:
            if not Path(path).exists():
                print(f"⚠️ 检查点不存在: {path}")
                continue
                
            name = Path(path).parent.parent.name  # 获取实验名称
            results = self.evaluate_checkpoint(path, num_samples, name=name)
            
            if results:
                # 展平嵌套字典
                flat_results = {'model': name, 'checkpoint': path}
                for category, values in results.items():
                    if isinstance(values, dict):
                        for key, value in values.items():
                            flat_results[f"{category}_{key}"] = value
                    else:
                        flat_results[category] = values
                
                all_results.append(flat_results)
        
        # 创建DataFrame
        df = pd.DataFrame(all_results)
        
        # 保存结果
        output_file = f"evaluation_results/generation_quality_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        os.makedirs("evaluation_results", exist_ok=True)
        df.to_csv(output_file, index=False)
        print(f"\n📊 评估结果保存到: {output_file}")
        
        return df
    
    def generate_report(self, df: pd.DataFrame) -> str:
        """
        生成评估报告
        
        Args:
            df: 评估结果DataFrame
            
        Returns:
            报告文本
        """
        report = []
        report.append("=" * 80)
        report.append("生成序列质量评估报告")
        report.append("=" * 80)
        report.append(f"评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"评估模型数: {len(df)}")
        report.append("")
        
        # 关键指标排名
        report.append("📊 关键指标排名")
        report.append("-" * 40)
        
        # 多样性排名
        if 'diversity_sequence_uniqueness' in df.columns:
            df_sorted = df.sort_values('diversity_sequence_uniqueness', ascending=False)
            report.append("\n🎯 序列唯一性 (越高越好):")
            for idx, row in df_sorted.head(3).iterrows():
                report.append(f"  {row['model']}: {row['diversity_sequence_uniqueness']:.3f}")
        
        # 质量排名
        if 'quality_validity_ratio' in df.columns:
            df_sorted = df.sort_values('quality_validity_ratio', ascending=False)
            report.append("\n✅ 序列有效率 (越高越好):")
            for idx, row in df_sorted.head(3).iterrows():
                report.append(f"  {row['model']}: {row['quality_validity_ratio']:.3f}")
        
        # ESM-2 Perplexity排名
        if 'quality_esm2_perplexity' in df.columns:
            df_sorted = df.sort_values('quality_esm2_perplexity', ascending=True)
            report.append("\n🔬 ESM-2困惑度 (越低越好):")
            for idx, row in df_sorted.head(3).iterrows():
                report.append(f"  {row['model']}: {row['quality_esm2_perplexity']:.2f}")
        
        # pLDDT排名
        if 'quality_avg_plddt' in df.columns:
            df_sorted = df.sort_values('quality_avg_plddt', ascending=False)
            report.append("\n🏗️ 平均pLDDT (越高越好):")
            for idx, row in df_sorted.head(3).iterrows():
                report.append(f"  {row['model']}: {row['quality_avg_plddt']:.2f}")
        
        # 详细结果
        report.append("\n" + "=" * 80)
        report.append("📋 详细评估结果")
        report.append("=" * 80)
        
        for idx, row in df.iterrows():
            report.append(f"\n模型: {row['model']}")
            report.append("-" * 40)
            
            # 基础统计
            report.append("基础统计:")
            report.append(f"  生成序列数: {row.get('basic_stats_num_sequences', 'N/A')}")
            report.append(f"  平均长度: {row.get('basic_stats_avg_length', 'N/A'):.1f}")
            report.append(f"  长度范围: [{row.get('basic_stats_min_length', 'N/A'):.0f}, {row.get('basic_stats_max_length', 'N/A'):.0f}]")
            
            # 多样性
            report.append("多样性:")
            report.append(f"  序列唯一性: {row.get('diversity_sequence_uniqueness', 'N/A'):.3f}")
            report.append(f"  氨基酸熵: {row.get('diversity_aa_shannon_entropy', 'N/A'):.2f}")
            
            # 质量
            report.append("质量指标:")
            report.append(f"  有效率: {row.get('quality_validity_ratio', 'N/A'):.3f}")
            if 'quality_esm2_perplexity' in row:
                report.append(f"  ESM-2困惑度: {row['quality_esm2_perplexity']:.2f}")
            if 'quality_avg_plddt' in row:
                report.append(f"  平均pLDDT: {row['quality_avg_plddt']:.2f}")
            
            # 生物学特性
            if 'biological_avg_hydrophobicity' in row:
                report.append("生物学特性:")
                report.append(f"  疏水性: {row['biological_avg_hydrophobicity']:.3f}")
                report.append(f"  电荷平衡: {row.get('biological_avg_charge_balance', 'N/A'):.3f}")
        
        report_text = "\n".join(report)
        
        # 保存报告
        report_file = f"evaluation_results/generation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_text)
        print(f"\n📝 报告保存到: {report_file}")
        
        return report_text


def main():
    parser = argparse.ArgumentParser(description='评估生成序列质量')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--checkpoints', nargs='+', help='要评估的检查点路径列表')
    parser.add_argument('--num_samples', type=int, default=100, help='每个模型生成的样本数')
    parser.add_argument('--device', type=str, help='设备 (cuda/cpu)')
    parser.add_argument('--auto_find', action='store_true', help='自动查找所有可用的检查点')
    
    args = parser.parse_args()
    
    # 初始化评估器
    evaluator = GenerationQualityEvaluator(args.config, args.device)
    
    # 获取要评估的检查点
    checkpoint_paths = []
    
    if args.auto_find:
        # 自动查找所有输出目录中的best_model.pth
        outputs_dir = Path("outputs")
        for exp_dir in outputs_dir.glob("*/"):
            checkpoint_path = exp_dir / "checkpoints" / "best_model.pth"
            if checkpoint_path.exists():
                checkpoint_paths.append(str(checkpoint_path))
                print(f"找到检查点: {checkpoint_path}")
    elif args.checkpoints:
        checkpoint_paths = args.checkpoints
    else:
        print("❌ 请提供检查点路径或使用 --auto_find")
        return
    
    if not checkpoint_paths:
        print("❌ 未找到任何检查点")
        return
    
    # 评估所有检查点
    df = evaluator.evaluate_multiple_checkpoints(checkpoint_paths, args.num_samples)
    
    # 生成报告
    if not df.empty:
        report = evaluator.generate_report(df)
        print("\n" + report)
    else:
        print("❌ 评估失败，未生成结果")


if __name__ == "__main__":
    main()