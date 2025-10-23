#!/usr/bin/env python3
"""
快速质量检查脚本 - 用于快速评估已训练模型的生成质量
无需外部依赖，纯Python实现的核心评估指标
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import Counter
from datetime import datetime
import math

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

class QuickQualityChecker:
    """快速质量检查器 - 轻量级评估"""
    
    def __init__(self):
        self.AA_VOCAB = 'ACDEFGHIKLMNPQRSTVWY'
        self.hydrophobic = set('AILMFWV')
        self.hydrophilic = set('KRDENQ')
        self.positive = set('KRH')
        self.negative = set('DE')
        self.aromatic = set('FWY')
        self.small = set('AGST')
        self.results = {}
        
    def analyze_sequences(self, sequences, name="Unknown"):
        """
        分析序列集合的质量
        
        Args:
            sequences: 序列列表
            name: 数据集名称
            
        Returns:
            分析结果字典
        """
        if not sequences:
            return {"error": "No sequences provided"}
        
        results = {
            "name": name,
            "timestamp": datetime.now().isoformat(),
            "total_sequences": len(sequences)
        }
        
        # 1. 基础统计
        results["basic_stats"] = self._compute_basic_stats(sequences)
        
        # 2. 多样性分析
        results["diversity"] = self._compute_diversity(sequences)
        
        # 3. 氨基酸组成
        results["composition"] = self._compute_composition(sequences)
        
        # 4. 生物化学特性
        results["biochemical"] = self._compute_biochemical(sequences)
        
        # 5. 序列质量评分
        results["quality_score"] = self._compute_quality_score(results)
        
        return results
    
    def _compute_basic_stats(self, sequences):
        """计算基础统计信息"""
        lengths = [len(seq) for seq in sequences]
        
        return {
            "count": len(sequences),
            "avg_length": sum(lengths) / len(lengths),
            "min_length": min(lengths),
            "max_length": max(lengths),
            "length_std": self._std(lengths),
            "length_distribution": self._get_distribution(lengths)
        }
    
    def _compute_diversity(self, sequences):
        """计算多样性指标"""
        # 唯一序列
        unique_seqs = set(sequences)
        uniqueness = len(unique_seqs) / len(sequences)
        
        # 计算序列对之间的平均差异
        sample_size = min(100, len(sequences))
        sample_pairs = [(sequences[i], sequences[j]) 
                       for i in range(sample_size) 
                       for j in range(i+1, min(i+10, sample_size))]
        
        if sample_pairs:
            avg_distance = sum(self._sequence_distance(s1, s2) 
                             for s1, s2 in sample_pairs) / len(sample_pairs)
        else:
            avg_distance = 0
        
        # 氨基酸使用多样性
        all_aas = ''.join(sequences)
        aa_types = len(set(all_aas))
        
        # Shannon熵
        aa_counts = Counter(all_aas)
        total = sum(aa_counts.values())
        shannon_entropy = -sum((count/total) * math.log2(count/total) 
                              for count in aa_counts.values() if count > 0)
        
        # 序列内多样性
        intra_diversity = [len(set(seq))/len(seq) if seq else 0 for seq in sequences]
        avg_intra_diversity = sum(intra_diversity) / len(intra_diversity) if intra_diversity else 0
        
        return {
            "uniqueness_ratio": uniqueness,
            "unique_count": len(unique_seqs),
            "duplicate_count": len(sequences) - len(unique_seqs),
            "avg_pairwise_distance": avg_distance,
            "aa_types_used": aa_types,
            "shannon_entropy": shannon_entropy,
            "max_entropy": math.log2(20),  # 理论最大熵
            "normalized_entropy": shannon_entropy / math.log2(20),
            "avg_intra_diversity": avg_intra_diversity
        }
    
    def _compute_composition(self, sequences):
        """计算氨基酸组成"""
        all_aas = ''.join(sequences)
        aa_counts = Counter(all_aas)
        total = sum(aa_counts.values())
        
        # 计算每种氨基酸的频率
        aa_freq = {aa: aa_counts.get(aa, 0) / total for aa in self.AA_VOCAB}
        
        # 计算偏离天然蛋白质的程度
        # 使用UniProt中的平均氨基酸频率作为参考
        natural_freq = {
            'A': 0.0825, 'C': 0.0137, 'D': 0.0545, 'E': 0.0675,
            'F': 0.0386, 'G': 0.0707, 'H': 0.0227, 'I': 0.0596,
            'K': 0.0584, 'L': 0.0966, 'M': 0.0242, 'N': 0.0406,
            'P': 0.0470, 'Q': 0.0393, 'R': 0.0553, 'S': 0.0656,
            'T': 0.0534, 'V': 0.0687, 'W': 0.0108, 'Y': 0.0292
        }
        
        # KL散度
        kl_divergence = sum(
            aa_freq[aa] * math.log(aa_freq[aa] / natural_freq[aa]) 
            if aa_freq[aa] > 0 else 0
            for aa in self.AA_VOCAB
        )
        
        # 最常见和最少见的氨基酸
        sorted_aas = sorted(aa_counts.items(), key=lambda x: x[1], reverse=True)
        top_3 = sorted_aas[:3] if len(sorted_aas) >= 3 else sorted_aas
        bottom_3 = sorted_aas[-3:] if len(sorted_aas) >= 3 else sorted_aas
        
        return {
            "aa_frequencies": aa_freq,
            "kl_from_natural": kl_divergence,
            "most_common": {aa: count/total for aa, count in top_3},
            "least_common": {aa: count/total for aa, count in bottom_3},
            "missing_aas": [aa for aa in self.AA_VOCAB if aa not in aa_counts]
        }
    
    def _compute_biochemical(self, sequences):
        """计算生物化学特性"""
        properties = {
            "hydrophobicity": [],
            "charge": [],
            "aromaticity": [],
            "size_index": [],
            "flexibility": []
        }
        
        # 柔性氨基酸
        flexible = set('GNPS')
        
        for seq in sequences:
            if not seq:
                continue
            
            seq_len = len(seq)
            
            # 疏水性
            hydrophobic_ratio = sum(1 for aa in seq if aa in self.hydrophobic) / seq_len
            properties["hydrophobicity"].append(hydrophobic_ratio)
            
            # 净电荷
            pos_charge = sum(1 for aa in seq if aa in self.positive)
            neg_charge = sum(1 for aa in seq if aa in self.negative)
            net_charge = (pos_charge - neg_charge) / seq_len
            properties["charge"].append(net_charge)
            
            # 芳香性
            aromatic_ratio = sum(1 for aa in seq if aa in self.aromatic) / seq_len
            properties["aromaticity"].append(aromatic_ratio)
            
            # 大小指数（小氨基酸比例）
            small_ratio = sum(1 for aa in seq if aa in self.small) / seq_len
            properties["size_index"].append(small_ratio)
            
            # 柔性
            flexibility_ratio = sum(1 for aa in seq if aa in flexible) / seq_len
            properties["flexibility"].append(flexibility_ratio)
        
        # 计算统计值
        results = {}
        for prop_name, values in properties.items():
            if values:
                results[prop_name] = {
                    "mean": sum(values) / len(values),
                    "std": self._std(values),
                    "min": min(values),
                    "max": max(values)
                }
            else:
                results[prop_name] = {"mean": 0, "std": 0, "min": 0, "max": 0}
        
        # 二级结构倾向
        helix_formers = set('AELM')
        sheet_formers = set('VIFY')
        loop_formers = set('GPSD')
        
        structure_tendency = {
            "helix": [],
            "sheet": [],
            "loop": []
        }
        
        for seq in sequences:
            if not seq:
                continue
            seq_len = len(seq)
            structure_tendency["helix"].append(
                sum(1 for aa in seq if aa in helix_formers) / seq_len
            )
            structure_tendency["sheet"].append(
                sum(1 for aa in seq if aa in sheet_formers) / seq_len
            )
            structure_tendency["loop"].append(
                sum(1 for aa in seq if aa in loop_formers) / seq_len
            )
        
        for struct_type, values in structure_tendency.items():
            if values:
                results[f"{struct_type}_tendency"] = sum(values) / len(values)
        
        return results
    
    def _compute_quality_score(self, results):
        """计算综合质量评分（0-100）"""
        score = 0
        max_score = 0
        
        # 多样性评分 (30分)
        if "diversity" in results:
            div = results["diversity"]
            # 唯一性 (10分)
            score += div["uniqueness_ratio"] * 10
            max_score += 10
            
            # 熵 (10分)
            score += div["normalized_entropy"] * 10
            max_score += 10
            
            # 序列内多样性 (10分)
            score += min(div["avg_intra_diversity"] * 20, 10)  # 0.5为满分
            max_score += 10
        
        # 长度分布合理性 (20分)
        if "basic_stats" in results:
            stats = results["basic_stats"]
            # 长度在15-50之间得分
            avg_len = stats["avg_length"]
            if 15 <= avg_len <= 50:
                len_score = 20 - abs(avg_len - 32.5) * 0.6  # 32.5为中心
                score += max(0, len_score)
            max_score += 20
        
        # 氨基酸组成自然性 (30分)
        if "composition" in results:
            comp = results["composition"]
            # KL散度越小越好
            kl = comp["kl_from_natural"]
            comp_score = max(0, 30 - kl * 100)  # KL=0.3时为0分
            score += comp_score
            max_score += 30
            
            # 使用的氨基酸种类 (10分)
            aa_diversity = len(self.AA_VOCAB) - len(comp.get("missing_aas", []))
            score += (aa_diversity / 20) * 10
            max_score += 10
        
        # 生化特性平衡 (10分)
        if "biochemical" in results:
            bio = results["biochemical"]
            # 疏水性适中 (目标0.3-0.5)
            hydro = bio.get("hydrophobicity", {}).get("mean", 0)
            if 0.3 <= hydro <= 0.5:
                score += 5
            elif 0.2 <= hydro <= 0.6:
                score += 2.5
            max_score += 5
            
            # 电荷平衡
            charge = abs(bio.get("charge", {}).get("mean", 0))
            if charge < 0.1:
                score += 5
            elif charge < 0.2:
                score += 2.5
            max_score += 5
        
        # 归一化到0-100
        final_score = (score / max_score * 100) if max_score > 0 else 0
        
        return {
            "total_score": round(final_score, 2),
            "max_possible": 100,
            "breakdown": {
                "diversity": round(score * 100 / max_score if max_score > 0 else 0, 2),
                "components": {
                    "uniqueness": results.get("diversity", {}).get("uniqueness_ratio", 0),
                    "entropy": results.get("diversity", {}).get("normalized_entropy", 0),
                    "composition_naturality": round(comp_score/30 if 'composition' in results else 0, 2)
                }
            }
        }
    
    def _sequence_distance(self, seq1, seq2):
        """计算两个序列之间的归一化编辑距离"""
        if not seq1 or not seq2:
            return 1.0
        
        # 简化的编辑距离（使用集合差异近似）
        set1, set2 = set(seq1), set(seq2)
        common = len(set1 & set2)
        total = len(set1 | set2)
        
        return 1 - (common / total) if total > 0 else 1.0
    
    def _std(self, values):
        """计算标准差"""
        if len(values) < 2:
            return 0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return math.sqrt(variance)
    
    def _get_distribution(self, values):
        """获取值的分布"""
        if not values:
            return {}
        
        # 创建5个区间
        min_val, max_val = min(values), max(values)
        if min_val == max_val:
            return {f"{min_val}": len(values)}
        
        bins = 5
        step = (max_val - min_val) / bins
        distribution = {}
        
        for i in range(bins):
            start = min_val + i * step
            end = min_val + (i + 1) * step
            if i == bins - 1:
                end = max_val + 0.1  # 确保最大值包含在内
            
            count = sum(1 for v in values if start <= v < end)
            label = f"{start:.0f}-{end:.0f}"
            distribution[label] = count
        
        return distribution
    
    def compare_datasets(self, datasets_dict):
        """
        比较多个数据集
        
        Args:
            datasets_dict: {name: sequences} 字典
            
        Returns:
            比较结果
        """
        all_results = {}
        
        for name, sequences in datasets_dict.items():
            all_results[name] = self.analyze_sequences(sequences, name)
        
        # 生成比较表
        comparison = self._generate_comparison_table(all_results)
        
        return {
            "individual_results": all_results,
            "comparison": comparison
        }
    
    def _generate_comparison_table(self, results):
        """生成比较表"""
        if not results:
            return {}
        
        metrics = {}
        
        # 提取关键指标进行比较
        for name, data in results.items():
            metrics[name] = {
                "Quality Score": data.get("quality_score", {}).get("total_score", 0),
                "Sequences": data.get("total_sequences", 0),
                "Uniqueness": data.get("diversity", {}).get("uniqueness_ratio", 0),
                "Avg Length": data.get("basic_stats", {}).get("avg_length", 0),
                "AA Diversity": data.get("diversity", {}).get("aa_types_used", 0),
                "Shannon Entropy": data.get("diversity", {}).get("normalized_entropy", 0),
                "Hydrophobicity": data.get("biochemical", {}).get("hydrophobicity", {}).get("mean", 0),
                "Net Charge": abs(data.get("biochemical", {}).get("charge", {}).get("mean", 0))
            }
        
        # 找出最佳值
        best = {}
        for metric in ["Quality Score", "Uniqueness", "AA Diversity", "Shannon Entropy"]:
            values = [(name, metrics[name][metric]) for name in metrics]
            best[metric] = max(values, key=lambda x: x[1])[0]
        
        # 最低净电荷（绝对值）
        charge_values = [(name, metrics[name]["Net Charge"]) for name in metrics]
        best["Net Charge"] = min(charge_values, key=lambda x: x[1])[0]
        
        return {
            "metrics": metrics,
            "best_performers": best
        }
    
    def print_report(self, results, detailed=False):
        """打印分析报告"""
        print("\n" + "="*80)
        print(f"📊 序列质量分析报告")
        print("="*80)
        
        if "individual_results" in results:
            # 多数据集比较
            for name, data in results["individual_results"].items():
                self._print_single_report(name, data, detailed)
            
            # 打印比较表
            print("\n" + "="*80)
            print("📈 模型比较")
            print("="*80)
            
            comparison = results["comparison"]
            if "metrics" in comparison:
                # 打印表格
                metrics = comparison["metrics"]
                
                # 表头
                headers = ["Model"] + list(next(iter(metrics.values())).keys())
                col_widths = [max(len(str(h)), 15) for h in headers]
                
                # 打印表头
                header_line = " | ".join(h.ljust(w) for h, w in zip(headers, col_widths))
                print(header_line)
                print("-" * len(header_line))
                
                # 打印数据
                for name, values in metrics.items():
                    row = [name[:15]] + [f"{v:.3f}" if isinstance(v, float) else str(v) 
                                        for v in values.values()]
                    print(" | ".join(str(r).ljust(w) for r, w in zip(row, col_widths)))
                
                # 最佳表现者
                print("\n🏆 最佳表现:")
                for metric, model in comparison.get("best_performers", {}).items():
                    print(f"  {metric}: {model}")
        else:
            # 单数据集
            self._print_single_report(results.get("name", "Unknown"), results, detailed)
    
    def _print_single_report(self, name, data, detailed=False):
        """打印单个数据集的报告"""
        print(f"\n📁 数据集: {name}")
        print("-"*40)
        
        # 质量评分
        if "quality_score" in data:
            score = data["quality_score"]["total_score"]
            print(f"⭐ 质量评分: {score}/100")
            
            # 评分等级
            if score >= 80:
                grade = "优秀 🌟"
            elif score >= 60:
                grade = "良好 ✅"
            elif score >= 40:
                grade = "中等 📊"
            else:
                grade = "需改进 ⚠️"
            print(f"   等级: {grade}")
        
        # 基础统计
        if "basic_stats" in data:
            stats = data["basic_stats"]
            print(f"\n📊 基础统计:")
            print(f"  序列数: {stats['count']}")
            print(f"  平均长度: {stats['avg_length']:.1f} ± {stats['length_std']:.1f}")
            print(f"  长度范围: [{stats['min_length']}, {stats['max_length']}]")
        
        # 多样性
        if "diversity" in data:
            div = data["diversity"]
            print(f"\n🎨 多样性:")
            print(f"  唯一序列比例: {div['uniqueness_ratio']:.1%}")
            print(f"  氨基酸种类: {div['aa_types_used']}/20")
            print(f"  归一化熵: {div['normalized_entropy']:.3f}")
        
        # 生化特性
        if "biochemical" in data:
            bio = data["biochemical"]
            print(f"\n🧪 生化特性:")
            print(f"  疏水性: {bio['hydrophobicity']['mean']:.3f}")
            print(f"  净电荷: {bio['charge']['mean']:.3f}")
            print(f"  芳香性: {bio['aromaticity']['mean']:.3f}")
            
        if detailed and "composition" in data:
            comp = data["composition"]
            print(f"\n🔬 氨基酸组成:")
            print(f"  最常见: {list(comp['most_common'].keys())}")
            print(f"  缺失: {comp['missing_aas']}")


def main():
    parser = argparse.ArgumentParser(description='快速检查生成序列质量')
    parser.add_argument('--sequences', type=str, help='序列文件路径（每行一个序列）')
    parser.add_argument('--compare', nargs='+', help='比较多个序列文件')
    parser.add_argument('--detailed', action='store_true', help='显示详细报告')
    parser.add_argument('--output', type=str, help='输出JSON文件路径')
    
    args = parser.parse_args()
    
    checker = QuickQualityChecker()
    
    if args.compare:
        # 比较多个文件
        datasets = {}
        for filepath in args.compare:
            if Path(filepath).exists():
                with open(filepath, 'r') as f:
                    sequences = [line.strip() for line in f if line.strip()]
                datasets[Path(filepath).stem] = sequences
            else:
                print(f"⚠️ 文件不存在: {filepath}")
        
        if datasets:
            results = checker.compare_datasets(datasets)
            checker.print_report(results, args.detailed)
            
            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"\n💾 结果保存到: {args.output}")
    
    elif args.sequences:
        # 分析单个文件
        if Path(args.sequences).exists():
            with open(args.sequences, 'r') as f:
                sequences = [line.strip() for line in f if line.strip()]
            
            results = checker.analyze_sequences(sequences, Path(args.sequences).stem)
            checker.print_report(results, args.detailed)
            
            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f"\n💾 结果保存到: {args.output}")
        else:
            print(f"❌ 文件不存在: {args.sequences}")
    
    else:
        # 演示模式：生成一些示例序列进行分析
        print("📌 演示模式：分析示例序列")
        
        # 生成不同质量的示例序列
        good_sequences = [
            "ACDEFGHIKLMNPQRSTVWY",
            "MKWVTFISLLFLFSSAYSRGVFRR",
            "GIGAVLKVLTTGLPALISWIKRKR",
            "RLCRIVVIRVCR",
            "GWLKKIGKKIERVGQHTRDATIQV"
        ] * 20  # 重复以增加数量
        
        poor_sequences = [
            "AAAAAAAAAA",
            "GGGGGGGGGG",
            "LLLLLLLLLL",
            "AAAGGGLLL"
        ] * 25
        
        datasets = {
            "High_Quality": good_sequences,
            "Low_Quality": poor_sequences
        }
        
        results = checker.compare_datasets(datasets)
        checker.print_report(results, True)


if __name__ == "__main__":
    main()