#!/usr/bin/env python3
"""
DNA启动子序列评估系统
提供全面的启动子质量评估指标，无需实验验证
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from collections import Counter
import re
import json
from pathlib import Path
from scipy import stats
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

class PromoterEvaluator:
    """启动子序列评估器"""
    
    def __init__(self):
        """初始化评估器"""
        
        # 核心启动子元件定义
        self.core_elements = {
            # 真核启动子元件
            'TATA_box': {
                'consensus': 'TATAAAA',
                'position': -30,  # 相对于TSS
                'tolerance': 5,
                'weight': 0.3
            },
            'CAAT_box': {
                'consensus': 'GGCCAATCT',
                'position': -80,
                'tolerance': 10,
                'weight': 0.2
            },
            'GC_box': {
                'consensus': 'GGGCGG',
                'position': -90,
                'tolerance': 20,
                'weight': 0.15
            },
            'INR': {  # Initiator
                'consensus': 'YYANWYY',  # Y=C/T, N=any, W=A/T
                'position': 0,
                'tolerance': 2,
                'weight': 0.2
            },
            # 原核启动子元件
            'minus_10': {
                'consensus': 'TATAAT',
                'position': -10,
                'tolerance': 2,
                'weight': 0.35
            },
            'minus_35': {
                'consensus': 'TTGACA',
                'position': -35,
                'tolerance': 3,
                'weight': 0.35
            }
        }
        
        # TFBS (转录因子结合位点) 数据库
        self.tfbs_database = {
            'SP1': 'GGGCGG',
            'AP1': 'TGAGTCA',
            'NFkB': 'GGGACTTTCC',
            'CREB': 'TGACGTCA',
            'E2F': 'TTTCGCGC',
            'p53': 'RRRCWWGYYY',  # R=A/G, W=A/T, Y=C/T
            'Oct1': 'ATGCAAAT',
            'HNF1': 'GTTAATGATTAAC'
        }
        
        # CpG岛参数
        self.cpg_island_params = {
            'min_length': 200,
            'min_gc_content': 50,
            'min_obs_exp_ratio': 0.6
        }
        
    def evaluate_all(self, sequences: List[str], 
                    organism: str = 'prokaryote',
                    reference_sequences: Optional[List[str]] = None) -> Dict:
        """
        全面评估启动子序列
        
        Args:
            sequences: 待评估的启动子序列列表
            organism: 生物类型 ('prokaryote', 'eukaryote')
            reference_sequences: 参考序列（可选）
            
        Returns:
            评估结果字典
        """
        print(f"\n🔬 评估 {len(sequences)} 条启动子序列...")
        
        results = {
            'num_sequences': len(sequences),
            'organism': organism,
            'core_elements': self.evaluate_core_elements(sequences, organism),
            'sequence_composition': self.evaluate_composition(sequences),
            'tfbs_analysis': self.evaluate_tfbs(sequences),
            'structural_features': self.evaluate_structural_features(sequences),
            'diversity_metrics': self.evaluate_diversity(sequences),
            'quality_scores': self.calculate_quality_scores(sequences, organism)
        }
        
        # 如果有参考序列，计算相似性
        if reference_sequences:
            results['similarity'] = self.evaluate_similarity(sequences, reference_sequences)
        
        return results
    
    def evaluate_core_elements(self, sequences: List[str], organism: str) -> Dict:
        """
        评估核心启动子元件
        
        Args:
            sequences: 序列列表
            organism: 生物类型
            
        Returns:
            核心元件评估结果
        """
        print("  📍 评估核心启动子元件...")
        
        # 选择相应的元件
        if organism == 'prokaryote':
            elements_to_check = ['minus_10', 'minus_35']
        else:  # eukaryote
            elements_to_check = ['TATA_box', 'CAAT_box', 'GC_box', 'INR']
        
        element_scores = {elem: [] for elem in elements_to_check}
        element_counts = {elem: 0 for elem in elements_to_check}
        
        for seq in sequences:
            for elem_name in elements_to_check:
                elem = self.core_elements[elem_name]
                score, found = self._score_element(seq, elem)
                element_scores[elem_name].append(score)
                if found:
                    element_counts[elem_name] += 1
        
        # 计算统计
        results = {}
        for elem_name in elements_to_check:
            scores = element_scores[elem_name]
            results[elem_name] = {
                'presence_rate': element_counts[elem_name] / len(sequences),
                'avg_score': np.mean(scores),
                'std_score': np.std(scores),
                'count': element_counts[elem_name]
            }
        
        # 计算综合得分
        total_score = sum(
            results[elem]['avg_score'] * self.core_elements[elem]['weight']
            for elem in elements_to_check
        )
        results['overall_score'] = total_score
        
        return results
    
    def _score_element(self, sequence: str, element: Dict) -> Tuple[float, bool]:
        """
        为单个元件打分
        
        Args:
            sequence: 序列
            element: 元件定义
            
        Returns:
            (分数, 是否找到)
        """
        consensus = element['consensus']
        best_score = 0
        found = False
        
        # 将IUPAC代码转换为正则表达式
        pattern = self._iupac_to_regex(consensus)
        
        # 在序列中搜索最佳匹配
        for match in re.finditer(pattern, sequence):
            # 计算位置得分
            pos = match.start()
            expected_pos = element['position']
            
            if expected_pos < 0:  # 从末尾计算
                pos = pos - len(sequence)
            
            pos_diff = abs(pos - expected_pos)
            
            if pos_diff <= element['tolerance']:
                # 位置得分（越接近期望位置越高）
                pos_score = 1.0 - (pos_diff / element['tolerance']) * 0.5
                
                # 序列相似度得分
                matched_seq = match.group()
                seq_score = self._calculate_similarity(matched_seq, consensus)
                
                # 综合得分
                score = (pos_score + seq_score) / 2
                
                if score > best_score:
                    best_score = score
                    found = True
        
        return best_score, found
    
    def _iupac_to_regex(self, sequence: str) -> str:
        """将IUPAC代码转换为正则表达式"""
        iupac_map = {
            'R': '[AG]', 'Y': '[CT]', 'M': '[AC]',
            'K': '[GT]', 'S': '[GC]', 'W': '[AT]',
            'H': '[ACT]', 'B': '[CGT]', 'V': '[ACG]',
            'D': '[AGT]', 'N': '[ATGC]'
        }
        
        pattern = sequence
        for code, regex in iupac_map.items():
            pattern = pattern.replace(code, regex)
        
        return pattern
    
    def _calculate_similarity(self, seq1: str, seq2: str) -> float:
        """计算两个序列的相似度"""
        if len(seq1) != len(seq2):
            return 0.0
        
        matches = sum(1 for a, b in zip(seq1, seq2) if a == b or 'N' in [a, b])
        return matches / len(seq1)
    
    def evaluate_composition(self, sequences: List[str]) -> Dict:
        """
        评估序列组成
        
        Args:
            sequences: 序列列表
            
        Returns:
            组成分析结果
        """
        print("  🧬 分析序列组成...")
        
        gc_contents = []
        at_contents = []
        lengths = []
        dinucleotide_freqs = Counter()
        
        for seq in sequences:
            # GC含量
            gc = (seq.count('G') + seq.count('C')) / len(seq) * 100
            gc_contents.append(gc)
            
            # AT含量
            at = (seq.count('A') + seq.count('T')) / len(seq) * 100
            at_contents.append(at)
            
            # 长度
            lengths.append(len(seq))
            
            # 二核苷酸频率
            for i in range(len(seq) - 1):
                dinuc = seq[i:i+2]
                dinucleotide_freqs[dinuc] += 1
        
        # CpG比率（对真核重要）
        cpg_ratios = []
        for seq in sequences:
            obs_cpg = seq.count('CG')
            exp_cpg = (seq.count('C') * seq.count('G')) / len(seq)
            if exp_cpg > 0:
                cpg_ratio = obs_cpg / exp_cpg
            else:
                cpg_ratio = 0
            cpg_ratios.append(cpg_ratio)
        
        return {
            'gc_content': {
                'mean': np.mean(gc_contents),
                'std': np.std(gc_contents),
                'min': np.min(gc_contents),
                'max': np.max(gc_contents)
            },
            'at_content': {
                'mean': np.mean(at_contents),
                'std': np.std(at_contents)
            },
            'length': {
                'mean': np.mean(lengths),
                'std': np.std(lengths),
                'min': np.min(lengths),
                'max': np.max(lengths)
            },
            'cpg_ratio': {
                'mean': np.mean(cpg_ratios),
                'std': np.std(cpg_ratios)
            },
            'top_dinucleotides': dinucleotide_freqs.most_common(5)
        }
    
    def evaluate_tfbs(self, sequences: List[str]) -> Dict:
        """
        评估转录因子结合位点
        
        Args:
            sequences: 序列列表
            
        Returns:
            TFBS分析结果
        """
        print("  🎯 扫描转录因子结合位点...")
        
        tfbs_counts = {tf: 0 for tf in self.tfbs_database}
        tfbs_density = []
        unique_tfbs_per_seq = []
        
        for seq in sequences:
            seq_tfbs = set()
            total_sites = 0
            
            for tf_name, motif in self.tfbs_database.items():
                pattern = self._iupac_to_regex(motif)
                matches = re.findall(pattern, seq)
                
                if matches:
                    tfbs_counts[tf_name] += len(matches)
                    seq_tfbs.add(tf_name)
                    total_sites += len(matches)
            
            # TFBS密度（每100bp的位点数）
            density = (total_sites / len(seq)) * 100 if len(seq) > 0 else 0
            tfbs_density.append(density)
            
            # 每个序列的独特TFBS数
            unique_tfbs_per_seq.append(len(seq_tfbs))
        
        # 计算TFBS多样性
        tfbs_diversity = len([tf for tf, count in tfbs_counts.items() if count > 0])
        
        return {
            'tfbs_counts': tfbs_counts,
            'tfbs_diversity': tfbs_diversity,
            'avg_tfbs_density': np.mean(tfbs_density),
            'avg_unique_tfbs': np.mean(unique_tfbs_per_seq),
            'most_common_tfbs': sorted(tfbs_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        }
    
    def evaluate_structural_features(self, sequences: List[str]) -> Dict:
        """
        评估结构特征
        
        Args:
            sequences: 序列列表
            
        Returns:
            结构特征分析结果
        """
        print("  🔬 分析结构特征...")
        
        results = {
            'cpg_islands': self._detect_cpg_islands(sequences),
            'tandem_repeats': self._detect_tandem_repeats(sequences),
            'palindromes': self._detect_palindromes(sequences),
            'gc_skew': self._calculate_gc_skew(sequences)
        }
        
        return results
    
    def _detect_cpg_islands(self, sequences: List[str]) -> Dict:
        """检测CpG岛"""
        cpg_island_count = 0
        
        for seq in sequences:
            # 滑动窗口检测CpG岛
            window_size = 200
            if len(seq) >= window_size:
                for i in range(len(seq) - window_size + 1):
                    window = seq[i:i+window_size]
                    
                    # 计算GC含量
                    gc_content = (window.count('G') + window.count('C')) / window_size * 100
                    
                    # 计算CpG观察/期望比
                    obs_cpg = window.count('CG')
                    exp_cpg = (window.count('C') * window.count('G')) / window_size
                    
                    if exp_cpg > 0:
                        cpg_ratio = obs_cpg / exp_cpg
                    else:
                        cpg_ratio = 0
                    
                    # 判断是否为CpG岛
                    if (gc_content >= self.cpg_island_params['min_gc_content'] and
                        cpg_ratio >= self.cpg_island_params['min_obs_exp_ratio']):
                        cpg_island_count += 1
                        break  # 每个序列只计数一次
        
        return {
            'sequences_with_cpg_islands': cpg_island_count,
            'cpg_island_rate': cpg_island_count / len(sequences)
        }
    
    def _detect_tandem_repeats(self, sequences: List[str]) -> Dict:
        """检测串联重复"""
        repeat_counts = []
        
        for seq in sequences:
            repeats = 0
            # 检测2-6bp的重复
            for repeat_len in range(2, 7):
                for i in range(len(seq) - repeat_len * 2 + 1):
                    pattern = seq[i:i+repeat_len]
                    if seq[i+repeat_len:i+repeat_len*2] == pattern:
                        repeats += 1
            
            repeat_counts.append(repeats)
        
        return {
            'avg_tandem_repeats': np.mean(repeat_counts),
            'max_tandem_repeats': np.max(repeat_counts)
        }
    
    def _detect_palindromes(self, sequences: List[str]) -> Dict:
        """检测回文序列"""
        palindrome_counts = []
        
        complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
        
        for seq in sequences:
            palindromes = 0
            # 检测4-8bp的回文
            for pal_len in range(4, 9):
                for i in range(len(seq) - pal_len + 1):
                    subseq = seq[i:i+pal_len]
                    # 计算反向互补
                    rev_comp = ''.join(complement.get(base, 'N') for base in subseq[::-1])
                    if subseq == rev_comp:
                        palindromes += 1
            
            palindrome_counts.append(palindromes)
        
        return {
            'avg_palindromes': np.mean(palindrome_counts),
            'sequences_with_palindromes': sum(1 for c in palindrome_counts if c > 0)
        }
    
    def _calculate_gc_skew(self, sequences: List[str]) -> Dict:
        """计算GC偏斜"""
        gc_skews = []
        
        for seq in sequences:
            g_count = seq.count('G')
            c_count = seq.count('C')
            
            if (g_count + c_count) > 0:
                gc_skew = (g_count - c_count) / (g_count + c_count)
            else:
                gc_skew = 0
            
            gc_skews.append(gc_skew)
        
        return {
            'mean_gc_skew': np.mean(gc_skews),
            'std_gc_skew': np.std(gc_skews)
        }
    
    def evaluate_diversity(self, sequences: List[str]) -> Dict:
        """
        评估序列多样性
        
        Args:
            sequences: 序列列表
            
        Returns:
            多样性指标
        """
        print("  📊 计算多样性指标...")
        
        # 序列唯一性
        unique_sequences = len(set(sequences))
        uniqueness_ratio = unique_sequences / len(sequences)
        
        # k-mer多样性
        kmer_diversity = {}
        for k in [3, 4, 5]:
            kmers = set()
            for seq in sequences:
                for i in range(len(seq) - k + 1):
                    kmers.add(seq[i:i+k])
            
            # 理论最大k-mer数
            max_kmers = min(4**k, sum(len(seq) - k + 1 for seq in sequences))
            kmer_diversity[f'{k}-mer'] = len(kmers) / max_kmers if max_kmers > 0 else 0
        
        # 编辑距离
        if len(sequences) > 1:
            sample_size = min(100, len(sequences))
            sample_indices = np.random.choice(len(sequences), sample_size, replace=False)
            
            edit_distances = []
            for i in range(sample_size):
                for j in range(i+1, sample_size):
                    dist = self._levenshtein_distance(
                        sequences[sample_indices[i]], 
                        sequences[sample_indices[j]]
                    )
                    edit_distances.append(dist)
            
            avg_edit_distance = np.mean(edit_distances) if edit_distances else 0
        else:
            avg_edit_distance = 0
        
        return {
            'unique_sequences': unique_sequences,
            'uniqueness_ratio': uniqueness_ratio,
            'kmer_diversity': kmer_diversity,
            'avg_edit_distance': avg_edit_distance
        }
    
    def _levenshtein_distance(self, s1: str, s2: str) -> int:
        """计算Levenshtein距离"""
        if len(s1) < len(s2):
            return self._levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def calculate_quality_scores(self, sequences: List[str], organism: str) -> Dict:
        """
        计算综合质量分数
        
        Args:
            sequences: 序列列表
            organism: 生物类型
            
        Returns:
            质量分数
        """
        print("  🏆 计算质量分数...")
        
        scores = []
        
        for seq in sequences:
            score = 0
            max_score = 0
            
            # 1. 核心元件得分 (40%)
            if organism == 'prokaryote':
                elements = ['minus_10', 'minus_35']
            else:
                elements = ['TATA_box', 'CAAT_box']
            
            for elem_name in elements:
                elem_score, _ = self._score_element(seq, self.core_elements[elem_name])
                score += elem_score * 20  # 每个元件20分
                max_score += 20
            
            # 2. GC含量得分 (20%)
            gc_content = (seq.count('G') + seq.count('C')) / len(seq) * 100
            if organism == 'prokaryote':
                # 原核生物理想GC: 50-60%
                if 50 <= gc_content <= 60:
                    score += 20
                elif 40 <= gc_content <= 70:
                    score += 10
            else:
                # 真核生物理想GC: 40-60%
                if 40 <= gc_content <= 60:
                    score += 20
                elif 30 <= gc_content <= 70:
                    score += 10
            max_score += 20
            
            # 3. 长度得分 (20%)
            if organism == 'prokaryote':
                if 50 <= len(seq) <= 100:
                    score += 20
                elif 30 <= len(seq) <= 150:
                    score += 10
            else:
                if 100 <= len(seq) <= 500:
                    score += 20
                elif 50 <= len(seq) <= 1000:
                    score += 10
            max_score += 20
            
            # 4. TFBS得分 (20%)
            tfbs_found = 0
            for tf_name, motif in list(self.tfbs_database.items())[:5]:  # 检查前5个常见TFBS
                pattern = self._iupac_to_regex(motif)
                if re.search(pattern, seq):
                    tfbs_found += 1
            
            score += min(tfbs_found * 4, 20)  # 每个TFBS 4分，最多20分
            max_score += 20
            
            # 归一化到0-100
            final_score = (score / max_score) * 100 if max_score > 0 else 0
            scores.append(final_score)
        
        return {
            'mean_quality': np.mean(scores),
            'std_quality': np.std(scores),
            'min_quality': np.min(scores),
            'max_quality': np.max(scores),
            'high_quality_rate': sum(1 for s in scores if s >= 70) / len(scores),
            'distribution': {
                'excellent (>=80)': sum(1 for s in scores if s >= 80),
                'good (70-80)': sum(1 for s in scores if 70 <= s < 80),
                'fair (60-70)': sum(1 for s in scores if 60 <= s < 70),
                'poor (<60)': sum(1 for s in scores if s < 60)
            }
        }
    
    def evaluate_similarity(self, generated: List[str], reference: List[str]) -> Dict:
        """
        评估生成序列与参考序列的相似性
        
        Args:
            generated: 生成的序列
            reference: 参考序列
            
        Returns:
            相似性指标
        """
        print("  🔄 计算与参考序列的相似性...")
        
        # 计算每个生成序列与最近参考序列的距离
        min_distances = []
        
        for gen_seq in generated:
            min_dist = float('inf')
            for ref_seq in reference:
                # 如果长度差异太大，使用归一化距离
                if abs(len(gen_seq) - len(ref_seq)) > len(ref_seq) * 0.5:
                    continue
                
                dist = self._levenshtein_distance(gen_seq, ref_seq)
                normalized_dist = dist / max(len(gen_seq), len(ref_seq))
                
                if normalized_dist < min_dist:
                    min_dist = normalized_dist
            
            if min_dist != float('inf'):
                min_distances.append(min_dist)
        
        # k-mer相似性
        kmer_similarities = []
        for k in [3, 4, 5]:
            gen_kmers = set()
            for seq in generated:
                for i in range(len(seq) - k + 1):
                    gen_kmers.add(seq[i:i+k])
            
            ref_kmers = set()
            for seq in reference:
                for i in range(len(seq) - k + 1):
                    ref_kmers.add(seq[i:i+k])
            
            if len(ref_kmers) > 0:
                similarity = len(gen_kmers & ref_kmers) / len(ref_kmers)
            else:
                similarity = 0
            
            kmer_similarities.append((f'{k}-mer', similarity))
        
        return {
            'avg_min_distance': np.mean(min_distances) if min_distances else 1.0,
            'median_min_distance': np.median(min_distances) if min_distances else 1.0,
            'kmer_similarities': dict(kmer_similarities),
            'novel_sequences': sum(1 for d in min_distances if d > 0.3) if min_distances else len(generated)
        }
    
    def print_report(self, results: Dict):
        """
        打印评估报告
        
        Args:
            results: 评估结果
        """
        print("\n" + "="*60)
        print("📊 启动子序列评估报告")
        print("="*60)
        
        print(f"\n评估序列数: {results['num_sequences']}")
        print(f"生物类型: {results['organism']}")
        
        print("\n1. 核心元件分析:")
        for elem, stats in results['core_elements'].items():
            if elem != 'overall_score':
                print(f"   {elem}:")
                print(f"      存在率: {stats['presence_rate']:.1%}")
                print(f"      平均得分: {stats['avg_score']:.3f}")
        print(f"   综合得分: {results['core_elements']['overall_score']:.3f}")
        
        print("\n2. 序列组成:")
        comp = results['sequence_composition']
        print(f"   GC含量: {comp['gc_content']['mean']:.1f}% ± {comp['gc_content']['std']:.1f}%")
        print(f"   长度: {comp['length']['mean']:.0f} ± {comp['length']['std']:.0f} bp")
        print(f"   CpG比率: {comp['cpg_ratio']['mean']:.2f}")
        
        print("\n3. TFBS分析:")
        tfbs = results['tfbs_analysis']
        print(f"   TFBS多样性: {tfbs['tfbs_diversity']} 种")
        print(f"   平均TFBS密度: {tfbs['avg_tfbs_density']:.2f} 个/100bp")
        print(f"   常见TFBS:")
        for tf, count in tfbs['most_common_tfbs'][:3]:
            print(f"      {tf}: {count} 个")
        
        print("\n4. 质量评估:")
        quality = results['quality_scores']
        print(f"   平均质量分数: {quality['mean_quality']:.1f}/100")
        print(f"   高质量比例: {quality['high_quality_rate']:.1%}")
        print(f"   质量分布:")
        for level, count in quality['distribution'].items():
            print(f"      {level}: {count} 条")
        
        print("\n5. 多样性指标:")
        diversity = results['diversity_metrics']
        print(f"   唯一序列: {diversity['unique_sequences']} 条")
        print(f"   唯一性比例: {diversity['uniqueness_ratio']:.1%}")
        print(f"   k-mer多样性:")
        for k, div in diversity['kmer_diversity'].items():
            print(f"      {k}: {div:.3f}")


def main():
    """演示评估系统"""
    print("🚀 DNA启动子评估系统演示")
    print("="*50)
    
    # 创建示例序列
    sample_sequences = [
        # 原核启动子示例
        "TTGACAATTAATCATCCGGCTCGTATAATGTGTGGAATTGTGAGCGGATAACAATTTCACACA",
        "TTGACAGCTAGCTCAGTCCTAGGTATAATGCTAGCTACTAGAGAAAGAGGAGAAATACTAGATG",
        "AATTGTGAGCGGATAACAATTGACATTGTGAGCGGATAACAAGATACTGAGCACATCAGCAGG",
        # 真核启动子示例
        "GGGCGGGGCGGGGGCGGGGCGGGTATAAAAGGGCGGGGCGGGGCGAGGCGTGGGCGGGGCGGGG",
        "GCCCAATCTGAAAGTAAAAAGATGTCCAAATGTCGTAACAACTCCGCCCCATTGACGCAAATGG",
    ]
    
    # 初始化评估器
    evaluator = PromoterEvaluator()
    
    # 评估原核启动子
    print("\n评估原核启动子...")
    prokaryote_results = evaluator.evaluate_all(
        sample_sequences[:3],
        organism='prokaryote'
    )
    
    # 评估真核启动子
    print("\n评估真核启动子...")
    eukaryote_results = evaluator.evaluate_all(
        sample_sequences[3:],
        organism='eukaryote'
    )
    
    # 打印报告
    evaluator.print_report(prokaryote_results)
    evaluator.print_report(eukaryote_results)
    
    print("\n✅ 评估完成！")


if __name__ == "__main__":
    main()