#!/usr/bin/env python3
"""
DNA启动子数据准备脚本
用于收集和处理启动子序列数据，为StructDiff改造做准备
"""

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from collections import Counter
import requests
from Bio import SeqIO
from Bio.Seq import Seq
from tqdm import tqdm

class PromoterDataCollector:
    """启动子数据收集和处理器"""
    
    def __init__(self, output_dir: str = "data/promoter"):
        """
        初始化数据收集器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # DNA碱基词表
        self.vocab = ['A', 'T', 'G', 'C', 'N']  # N for unknown
        self.vocab_size = len(self.vocab)
        
        # 启动子元件patterns
        self.motifs = {
            'TATA_box': ['TATAAA', 'TATAWAW'],  # W = A or T
            'CAAT_box': ['CAAT', 'CCAAT'],
            'GC_box': ['GGGCGG'],
            'minus_10': ['TATAAT'],  # 原核
            'minus_35': ['TTGACA'],  # 原核
            'INR': ['YYANWYY'],  # Y = C or T, W = A or T, N = any
            'DPE': ['RGWYV'],  # R = A or G, W = A or T, Y = C or T, V = A or C or G
        }
        
        # 数据统计
        self.stats = {
            'total_sequences': 0,
            'species_distribution': Counter(),
            'length_distribution': [],
            'gc_content_distribution': [],
            'motif_counts': Counter()
        }
    
    def download_sample_data(self):
        """
        下载示例启动子数据（模拟）
        实际使用时应从真实数据库下载
        """
        print("📥 准备示例启动子数据...")
        
        # 创建示例数据
        sample_promoters = []
        
        # 强启动子示例
        strong_promoters = [
            {
                'sequence': 'TTGACAATTAATCATCCGGCTCGTATAATGTGTGGAATTGTGAGCGGATAACAATTTCACACA',
                'strength': 'strong',
                'organism': 'E.coli',
                'type': 'constitutive',
                'annotation': 'T7 promoter variant'
            },
            {
                'sequence': 'TTGACAGCTAGCTCAGTCCTAGGTATAATGCTAGCTACTAGAGAAAGAGGAGAAATACTAGATG',
                'strength': 'strong',
                'organism': 'E.coli',
                'type': 'constitutive',
                'annotation': 'J23100 Anderson promoter'
            }
        ]
        
        # 中等强度启动子
        medium_promoters = [
            {
                'sequence': 'TTGACAGCTAGCTCAGTCCTAGGTATTATGCTAGCTACTAGAGAAAGAGGAGAAATACTAGATG',
                'strength': 'medium',
                'organism': 'E.coli',
                'type': 'constitutive',
                'annotation': 'J23105 Anderson promoter'
            }
        ]
        
        # 弱启动子
        weak_promoters = [
            {
                'sequence': 'TTGACAGCTAGCTCAGTCCTAGGGATTATGCTAGCTACTAGAGAAAGAGGAGAAATACTAGATG',
                'strength': 'weak',
                'organism': 'E.coli',
                'type': 'constitutive',
                'annotation': 'J23114 Anderson promoter'
            }
        ]
        
        # 诱导型启动子
        inducible_promoters = [
            {
                'sequence': 'AATTGTGAGCGGATAACAATTGACATTGTGAGCGGATAACAAGATACTGAGCACATCAGCAGG',
                'strength': 'strong',
                'organism': 'E.coli',
                'type': 'inducible',
                'annotation': 'lac promoter',
                'inducer': 'IPTG'
            },
            {
                'sequence': 'CGACATTGATTATTTGCACGGCGTCACACTTTGCTATGCCATAGCATTTTTATCCATAAGATT',
                'strength': 'medium',
                'organism': 'E.coli',
                'type': 'inducible',
                'annotation': 'ara promoter',
                'inducer': 'arabinose'
            }
        ]
        
        # 真核启动子示例
        eukaryotic_promoters = [
            {
                'sequence': 'GGGCGGGGCGGGGGCGGGGCGGGTATAAAAGGGCGGGGCGGGGCGAGGCGTGGGCGGGGCGGGG',
                'strength': 'strong',
                'organism': 'human',
                'type': 'constitutive',
                'annotation': 'CMV promoter core'
            },
            {
                'sequence': 'GCCCAATCTGAAAGTAAAAAGATGTCCAAATGTCGTAACAACTCCGCCCCATTGACGCAAATGG',
                'strength': 'strong',
                'organism': 'human',
                'type': 'constitutive',
                'annotation': 'SV40 promoter'
            }
        ]
        
        # 合并所有示例
        sample_promoters.extend(strong_promoters)
        sample_promoters.extend(medium_promoters)
        sample_promoters.extend(weak_promoters)
        sample_promoters.extend(inducible_promoters)
        sample_promoters.extend(eukaryotic_promoters)
        
        # 生成更多变体（通过小的突变）
        print("🧬 生成启动子变体...")
        variants = []
        for promoter in sample_promoters:
            # 生成5个变体
            for i in range(5):
                variant = self._generate_variant(promoter['sequence'])
                new_promoter = promoter.copy()
                new_promoter['sequence'] = variant
                new_promoter['annotation'] = f"{promoter['annotation']}_variant_{i+1}"
                variants.append(new_promoter)
        
        sample_promoters.extend(variants)
        
        # 保存数据
        df = pd.DataFrame(sample_promoters)
        output_file = self.output_dir / 'sample_promoters.csv'
        df.to_csv(output_file, index=False)
        
        print(f"✅ 保存了 {len(sample_promoters)} 条示例启动子到 {output_file}")
        
        return df
    
    def _generate_variant(self, sequence: str, mutation_rate: float = 0.05) -> str:
        """
        生成序列变体（引入小的突变）
        
        Args:
            sequence: 原始序列
            mutation_rate: 突变率
            
        Returns:
            变体序列
        """
        bases = ['A', 'T', 'G', 'C']
        variant = list(sequence)
        
        for i in range(len(variant)):
            if np.random.random() < mutation_rate:
                # 随机替换为另一个碱基
                current_base = variant[i]
                other_bases = [b for b in bases if b != current_base]
                variant[i] = np.random.choice(other_bases)
        
        return ''.join(variant)
    
    def analyze_promoters(self, df: pd.DataFrame) -> Dict:
        """
        分析启动子序列特征
        
        Args:
            df: 启动子数据框
            
        Returns:
            分析结果
        """
        print("\n📊 分析启动子特征...")
        
        analysis = {
            'total_sequences': len(df),
            'organisms': df['organism'].value_counts().to_dict(),
            'types': df['type'].value_counts().to_dict(),
            'strength_distribution': df['strength'].value_counts().to_dict(),
            'length_stats': {
                'mean': df['sequence'].str.len().mean(),
                'std': df['sequence'].str.len().std(),
                'min': df['sequence'].str.len().min(),
                'max': df['sequence'].str.len().max()
            },
            'gc_content': [],
            'motif_analysis': {}
        }
        
        # 分析每个序列
        for seq in df['sequence']:
            # GC含量
            gc = self._calculate_gc_content(seq)
            analysis['gc_content'].append(gc)
            
            # Motif检测
            for motif_name, patterns in self.motifs.items():
                if motif_name not in analysis['motif_analysis']:
                    analysis['motif_analysis'][motif_name] = 0
                
                for pattern in patterns:
                    if self._check_motif(seq, pattern):
                        analysis['motif_analysis'][motif_name] += 1
                        break
        
        # 计算GC含量统计
        analysis['gc_stats'] = {
            'mean': np.mean(analysis['gc_content']),
            'std': np.std(analysis['gc_content']),
            'min': np.min(analysis['gc_content']),
            'max': np.max(analysis['gc_content'])
        }
        
        return analysis
    
    def _calculate_gc_content(self, sequence: str) -> float:
        """计算GC含量"""
        gc_count = sequence.count('G') + sequence.count('C')
        return gc_count / len(sequence) * 100 if len(sequence) > 0 else 0
    
    def _check_motif(self, sequence: str, pattern: str) -> bool:
        """
        检查序列中是否包含特定motif
        支持简单的IUPAC模糊碱基
        """
        # 简化版本，只检查精确匹配
        # 实际应用中应该使用更复杂的模式匹配
        iupac_map = {
            'W': '[AT]',
            'Y': '[CT]',
            'R': '[AG]',
            'N': '[ATGC]',
            'V': '[ACG]'
        }
        
        # 转换IUPAC代码
        import re
        regex_pattern = pattern
        for code, regex in iupac_map.items():
            regex_pattern = regex_pattern.replace(code, regex)
        
        return bool(re.search(regex_pattern, sequence))
    
    def prepare_training_data(self, df: pd.DataFrame) -> Tuple[List, List, List]:
        """
        准备训练数据
        
        Args:
            df: 启动子数据框
            
        Returns:
            (sequences, labels, metadata)
        """
        print("\n🔧 准备训练数据...")
        
        sequences = []
        labels = []
        metadata = []
        
        # 强度映射
        strength_map = {'weak': 0, 'medium': 1, 'strong': 2}
        
        for _, row in df.iterrows():
            sequences.append(row['sequence'])
            
            # 标签（可以是强度、类型等）
            if 'strength' in row:
                labels.append(strength_map.get(row['strength'], 1))
            else:
                labels.append(1)  # 默认中等强度
            
            # 元数据
            meta = {
                'organism': row.get('organism', 'unknown'),
                'type': row.get('type', 'unknown'),
                'annotation': row.get('annotation', ''),
                'length': len(row['sequence']),
                'gc_content': self._calculate_gc_content(row['sequence'])
            }
            metadata.append(meta)
        
        # 分割训练/验证/测试集
        n = len(sequences)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)
        
        indices = np.random.permutation(n)
        
        train_data = {
            'sequences': [sequences[i] for i in indices[:n_train]],
            'labels': [labels[i] for i in indices[:n_train]],
            'metadata': [metadata[i] for i in indices[:n_train]]
        }
        
        val_data = {
            'sequences': [sequences[i] for i in indices[n_train:n_train+n_val]],
            'labels': [labels[i] for i in indices[n_train:n_train+n_val]],
            'metadata': [metadata[i] for i in indices[n_train:n_train+n_val]]
        }
        
        test_data = {
            'sequences': [sequences[i] for i in indices[n_train+n_val:]],
            'labels': [labels[i] for i in indices[n_train+n_val:]],
            'metadata': [metadata[i] for i in indices[n_train+n_val:]]
        }
        
        # 保存数据
        with open(self.output_dir / 'train_data.json', 'w') as f:
            json.dump(train_data, f, indent=2)
        
        with open(self.output_dir / 'val_data.json', 'w') as f:
            json.dump(val_data, f, indent=2)
        
        with open(self.output_dir / 'test_data.json', 'w') as f:
            json.dump(test_data, f, indent=2)
        
        print(f"✅ 数据集划分完成:")
        print(f"   训练集: {len(train_data['sequences'])} 条")
        print(f"   验证集: {len(val_data['sequences'])} 条")
        print(f"   测试集: {len(test_data['sequences'])} 条")
        
        return train_data, val_data, test_data
    
    def create_vocabulary(self, save: bool = True) -> Dict:
        """
        创建DNA词表
        
        Args:
            save: 是否保存词表
            
        Returns:
            词表字典
        """
        vocab = {
            'tokens': ['<PAD>', '<START>', '<END>', '<UNK>'] + self.vocab,
            'token2id': {},
            'id2token': {}
        }
        
        for i, token in enumerate(vocab['tokens']):
            vocab['token2id'][token] = i
            vocab['id2token'][i] = token
        
        vocab['vocab_size'] = len(vocab['tokens'])
        
        if save:
            with open(self.output_dir / 'dna_vocabulary.json', 'w') as f:
                json.dump(vocab, f, indent=2)
            print(f"✅ 词表已保存: {vocab['vocab_size']} 个tokens")
        
        return vocab


def main():
    """主函数"""
    print("🚀 DNA启动子数据准备工具")
    print("="*50)
    
    # 初始化数据收集器
    collector = PromoterDataCollector()
    
    # 1. 下载/创建示例数据
    df = collector.download_sample_data()
    
    # 2. 分析数据特征
    analysis = collector.analyze_promoters(df)
    
    print("\n📈 数据分析结果:")
    print(f"   总序列数: {analysis['total_sequences']}")
    print(f"   物种分布: {analysis['organisms']}")
    print(f"   类型分布: {analysis['types']}")
    print(f"   强度分布: {analysis['strength_distribution']}")
    print(f"   平均长度: {analysis['length_stats']['mean']:.1f} ± {analysis['length_stats']['std']:.1f}")
    print(f"   GC含量: {analysis['gc_stats']['mean']:.1f}% ± {analysis['gc_stats']['std']:.1f}%")
    print(f"   Motif检测:")
    for motif, count in analysis['motif_analysis'].items():
        print(f"      {motif}: {count} 条")
    
    # 3. 准备训练数据
    train_data, val_data, test_data = collector.prepare_training_data(df)
    
    # 4. 创建词表
    vocab = collector.create_vocabulary()
    
    # 5. 保存分析报告
    # 转换numpy类型为Python原生类型
    def convert_numpy(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: convert_numpy(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        else:
            return obj
    
    analysis_json = convert_numpy(analysis)
    with open(collector.output_dir / 'data_analysis.json', 'w') as f:
        json.dump(analysis_json, f, indent=2)
    
    print(f"\n✅ 数据准备完成！")
    print(f"📁 输出目录: {collector.output_dir}")
    print("\n下一步:")
    print("1. 使用 promoter_model_adapter.py 改造模型")
    print("2. 使用 promoter_evaluation.py 实现评估系统")
    print("3. 开始训练新模型")


if __name__ == "__main__":
    main()