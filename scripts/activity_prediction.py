#!/usr/bin/env python3
"""
综合肽段活性预测器
支持AMP（抗菌肽）、AFP（抗真菌肽）、AVP（抗病毒肽）的预测
基于序列特征和机器学习方法
"""

import numpy as np
from typing import List, Dict, Tuple
from collections import Counter
import json
from pathlib import Path
from tqdm import tqdm

class ComprehensiveActivityPredictor:
    """综合活性预测器"""
    
    def __init__(self):
        """初始化预测器"""
        # 氨基酸分类
        self.positive_aa = set('KRH')  # 正电荷
        self.negative_aa = set('DE')   # 负电荷
        self.hydrophobic_aa = set('AILMFVWY')  # 疏水
        self.aromatic_aa = set('FWY')  # 芳香族
        self.polar_aa = set('STNQC')   # 极性
        self.small_aa = set('AGST')    # 小分子
        
        # Eisenberg疏水性标度
        self.hydrophobicity_scale = {
            'A': 0.62, 'R': -2.53, 'N': -0.78, 'D': -0.90, 'C': 0.29,
            'Q': -0.85, 'E': -0.74, 'G': 0.48, 'H': -0.40, 'I': 1.38,
            'L': 1.06, 'K': -1.50, 'M': 0.64, 'F': 1.19, 'P': 0.12,
            'S': -0.18, 'T': -0.05, 'W': 0.81, 'Y': 0.26, 'V': 1.08
        }
        
        # 活性预测阈值（基于文献）
        self.activity_thresholds = {
            'AMP': {
                'min_length': 10,
                'max_length': 50,
                'min_charge': 2,
                'hydrophobicity_range': (0.3, 0.7),
                'min_amphipathicity': 0.3
            },
            'AFP': {
                'min_length': 15,
                'max_length': 60,
                'min_aromatic': 0.15,
                'min_cysteine': 0.02,
                'hydrophobicity_range': (0.35, 0.75)
            },
            'AVP': {
                'min_length': 10,
                'max_length': 70,
                'min_aromatic': 0.12,
                'flexibility_range': (0.1, 0.3),
                'charge_range': (-2, 5)
            }
        }
    
    def predict_all_activities(self, sequences: List[str]) -> Dict:
        """
        预测所有类型的活性
        
        Args:
            sequences: 肽段序列列表
            
        Returns:
            包含各种活性预测结果的字典
        """
        print(f"\n🔬 开始综合活性预测 (共{len(sequences)}条序列)...")
        
        results = {
            'AMP': self.predict_amp_activity(sequences),
            'AFP': self.predict_afp_activity(sequences),
            'AVP': self.predict_avp_activity(sequences),
            'multi_functional': self.predict_multifunctional(sequences),
            'summary': {}
        }
        
        # 计算总结统计
        results['summary'] = self._calculate_summary(results, sequences)
        
        return results
    
    def predict_amp_activity(self, sequences: List[str]) -> Dict:
        """预测抗菌肽活性"""
        print("  预测AMP（抗菌肽）活性...")
        
        predictions = []
        scores = []
        feature_matrix = []
        
        for seq in sequences:
            features = self._extract_amp_features(seq)
            score = self._calculate_amp_score(features)
            is_active = score > 0.5
            
            predictions.append(is_active)
            scores.append(score)
            feature_matrix.append(features)
        
        active_count = sum(predictions)
        
        return {
            'predictions': predictions,
            'scores': scores,
            'active_count': active_count,
            'active_ratio': active_count / len(sequences),
            'avg_score': np.mean(scores),
            'high_confidence': sum(s > 0.7 for s in scores),
            'features': {
                'avg_charge': np.mean([f['net_charge'] for f in feature_matrix]),
                'avg_hydrophobicity': np.mean([f['hydrophobicity'] for f in feature_matrix]),
                'avg_amphipathicity': np.mean([f['amphipathicity'] for f in feature_matrix])
            }
        }
    
    def predict_afp_activity(self, sequences: List[str]) -> Dict:
        """预测抗真菌肽活性"""
        print("  预测AFP（抗真菌肽）活性...")
        
        predictions = []
        scores = []
        feature_matrix = []
        
        for seq in sequences:
            features = self._extract_afp_features(seq)
            score = self._calculate_afp_score(features)
            is_active = score > 0.5
            
            predictions.append(is_active)
            scores.append(score)
            feature_matrix.append(features)
        
        active_count = sum(predictions)
        
        return {
            'predictions': predictions,
            'scores': scores,
            'active_count': active_count,
            'active_ratio': active_count / len(sequences),
            'avg_score': np.mean(scores),
            'high_confidence': sum(s > 0.7 for s in scores),
            'features': {
                'avg_aromaticity': np.mean([f['aromaticity'] for f in feature_matrix]),
                'avg_cysteine_ratio': np.mean([f['cysteine_ratio'] for f in feature_matrix]),
                'avg_hydrophobicity': np.mean([f['hydrophobicity'] for f in feature_matrix])
            }
        }
    
    def predict_avp_activity(self, sequences: List[str]) -> Dict:
        """预测抗病毒肽活性"""
        print("  预测AVP（抗病毒肽）活性...")
        
        predictions = []
        scores = []
        feature_matrix = []
        
        for seq in sequences:
            features = self._extract_avp_features(seq)
            score = self._calculate_avp_score(features)
            is_active = score > 0.5
            
            predictions.append(is_active)
            scores.append(score)
            feature_matrix.append(features)
        
        active_count = sum(predictions)
        
        return {
            'predictions': predictions,
            'scores': scores,
            'active_count': active_count,
            'active_ratio': active_count / len(sequences),
            'avg_score': np.mean(scores),
            'high_confidence': sum(s > 0.7 for s in scores),
            'features': {
                'avg_aromaticity': np.mean([f['aromaticity'] for f in feature_matrix]),
                'avg_flexibility': np.mean([f['flexibility'] for f in feature_matrix]),
                'avg_charge': np.mean([f['net_charge'] for f in feature_matrix])
            }
        }
    
    def predict_multifunctional(self, sequences: List[str]) -> Dict:
        """预测多功能肽"""
        print("  分析多功能肽...")
        
        amp_pred = self.predict_amp_activity(sequences)['predictions']
        afp_pred = self.predict_afp_activity(sequences)['predictions']
        avp_pred = self.predict_avp_activity(sequences)['predictions']
        
        multi_functional = []
        activity_combinations = Counter()
        
        for i in range(len(sequences)):
            activities = []
            if amp_pred[i]: activities.append('AMP')
            if afp_pred[i]: activities.append('AFP')
            if avp_pred[i]: activities.append('AVP')
            
            multi_functional.append(activities)
            if len(activities) > 1:
                # 将tuple转换为字符串key以便JSON序列化
                combo_key = '+'.join(sorted(activities))
                activity_combinations[combo_key] += 1
        
        # 统计
        no_activity = sum(1 for a in multi_functional if len(a) == 0)
        single_activity = sum(1 for a in multi_functional if len(a) == 1)
        dual_activity = sum(1 for a in multi_functional if len(a) == 2)
        triple_activity = sum(1 for a in multi_functional if len(a) == 3)
        
        return {
            'activities_per_sequence': multi_functional,
            'no_activity': no_activity,
            'single_activity': single_activity,
            'dual_activity': dual_activity,
            'triple_activity': triple_activity,
            'activity_combinations': dict(activity_combinations),
            'multi_functional_ratio': (dual_activity + triple_activity) / len(sequences)
        }
    
    def _extract_amp_features(self, sequence: str) -> Dict:
        """提取AMP相关特征"""
        length = len(sequence)
        if length == 0:
            return self._get_empty_features()
        
        # 基本组成
        aa_composition = Counter(sequence)
        
        # 电荷特征
        positive_count = sum(aa_composition[aa] for aa in self.positive_aa)
        negative_count = sum(aa_composition[aa] for aa in self.negative_aa)
        net_charge = positive_count - negative_count
        
        # 疏水性
        hydrophobic_count = sum(aa_composition[aa] for aa in self.hydrophobic_aa)
        hydrophobicity_ratio = hydrophobic_count / length
        avg_hydrophobicity = np.mean([self.hydrophobicity_scale.get(aa, 0) for aa in sequence])
        
        # 两性性（简化计算）
        amphipathicity = self._calculate_amphipathicity(sequence)
        
        # 特定motif
        has_kk_motif = 'KK' in sequence
        has_rr_motif = 'RR' in sequence
        proline_kink = 'PP' in sequence or 'PG' in sequence
        
        return {
            'length': length,
            'net_charge': net_charge,
            'charge_density': net_charge / length,
            'hydrophobicity': hydrophobicity_ratio,
            'avg_hydrophobicity': avg_hydrophobicity,
            'amphipathicity': amphipathicity,
            'positive_ratio': positive_count / length,
            'has_kk_motif': has_kk_motif,
            'has_rr_motif': has_rr_motif,
            'has_proline_kink': proline_kink
        }
    
    def _extract_afp_features(self, sequence: str) -> Dict:
        """提取AFP相关特征"""
        length = len(sequence)
        if length == 0:
            return self._get_empty_features()
        
        aa_composition = Counter(sequence)
        
        # 芳香族氨基酸
        aromatic_count = sum(aa_composition[aa] for aa in self.aromatic_aa)
        aromaticity = aromatic_count / length
        
        # 半胱氨酸（二硫键）
        cysteine_ratio = aa_composition['C'] / length
        
        # 疏水性
        hydrophobic_count = sum(aa_composition[aa] for aa in self.hydrophobic_aa)
        hydrophobicity = hydrophobic_count / length
        
        # 电荷
        positive_count = sum(aa_composition[aa] for aa in self.positive_aa)
        net_charge = positive_count - sum(aa_composition[aa] for aa in self.negative_aa)
        
        # β-sheet倾向（Val, Ile, Phe, Tyr, Trp）
        beta_sheet_aa = set('VIFYW')
        beta_tendency = sum(aa_composition[aa] for aa in beta_sheet_aa) / length
        
        return {
            'length': length,
            'aromaticity': aromaticity,
            'cysteine_ratio': cysteine_ratio,
            'hydrophobicity': hydrophobicity,
            'net_charge': net_charge,
            'beta_tendency': beta_tendency,
            'trp_content': aa_composition['W'] / length,
            'phe_content': aa_composition['F'] / length
        }
    
    def _extract_avp_features(self, sequence: str) -> Dict:
        """提取AVP相关特征"""
        length = len(sequence)
        if length == 0:
            return self._get_empty_features()
        
        aa_composition = Counter(sequence)
        
        # 芳香族氨基酸（AVP的关键特征）
        aromatic_count = sum(aa_composition[aa] for aa in self.aromatic_aa)
        aromaticity = aromatic_count / length
        
        # 结构灵活性（Gly, Pro含量）
        flexibility = (aa_composition['G'] + aa_composition['P']) / length
        
        # 电荷
        positive_count = sum(aa_composition[aa] for aa in self.positive_aa)
        negative_count = sum(aa_composition[aa] for aa in self.negative_aa)
        net_charge = positive_count - negative_count
        
        # 极性
        polar_count = sum(aa_composition[aa] for aa in self.polar_aa)
        polarity = polar_count / length
        
        # 特定氨基酸
        trp_ratio = aa_composition['W'] / length
        arg_ratio = aa_composition['R'] / length
        
        return {
            'length': length,
            'aromaticity': aromaticity,
            'flexibility': flexibility,
            'net_charge': net_charge,
            'charge_density': net_charge / length,
            'polarity': polarity,
            'trp_ratio': trp_ratio,
            'arg_ratio': arg_ratio,
            'aromatic_clustering': self._calculate_aromatic_clustering(sequence)
        }
    
    def _calculate_amp_score(self, features: Dict) -> float:
        """计算AMP活性分数"""
        score = 0.0
        thresholds = self.activity_thresholds['AMP']
        
        # 长度评分
        if thresholds['min_length'] <= features['length'] <= thresholds['max_length']:
            score += 0.2
        
        # 电荷评分
        if features['net_charge'] >= thresholds['min_charge']:
            score += 0.25
            if features['net_charge'] >= 4:
                score += 0.1
        
        # 疏水性评分
        hydro_min, hydro_max = thresholds['hydrophobicity_range']
        if hydro_min <= features['hydrophobicity'] <= hydro_max:
            score += 0.2
        
        # 两性性评分
        if features['amphipathicity'] >= thresholds['min_amphipathicity']:
            score += 0.15
        
        # Motif奖励
        if features['has_kk_motif'] or features['has_rr_motif']:
            score += 0.1
        
        # 正电荷密度奖励
        if features['charge_density'] > 0.15:
            score += 0.1
        
        return min(score, 1.0)
    
    def _calculate_afp_score(self, features: Dict) -> float:
        """计算AFP活性分数"""
        score = 0.0
        thresholds = self.activity_thresholds['AFP']
        
        # 长度评分
        if thresholds['min_length'] <= features['length'] <= thresholds['max_length']:
            score += 0.15
        
        # 芳香性评分
        if features['aromaticity'] >= thresholds['min_aromatic']:
            score += 0.25
            if features['trp_content'] > 0.05:
                score += 0.1
        
        # 半胱氨酸评分
        if features['cysteine_ratio'] >= thresholds['min_cysteine']:
            score += 0.15
        
        # 疏水性评分
        hydro_min, hydro_max = thresholds['hydrophobicity_range']
        if hydro_min <= features['hydrophobicity'] <= hydro_max:
            score += 0.2
        
        # β-sheet倾向
        if features['beta_tendency'] > 0.3:
            score += 0.15
        
        # 电荷（适度正电荷有利）
        if 2 <= features['net_charge'] <= 6:
            score += 0.1
        
        return min(score, 1.0)
    
    def _calculate_avp_score(self, features: Dict) -> float:
        """计算AVP活性分数"""
        score = 0.0
        thresholds = self.activity_thresholds['AVP']
        
        # 长度评分
        if thresholds['min_length'] <= features['length'] <= thresholds['max_length']:
            score += 0.15
        
        # 芳香性评分（AVP的关键）
        if features['aromaticity'] >= thresholds['min_aromatic']:
            score += 0.3
            if features['trp_ratio'] > 0.08:
                score += 0.15
        
        # 灵活性评分
        flex_min, flex_max = thresholds['flexibility_range']
        if flex_min <= features['flexibility'] <= flex_max:
            score += 0.15
        
        # 电荷评分
        charge_min, charge_max = thresholds['charge_range']
        if charge_min <= features['net_charge'] <= charge_max:
            score += 0.1
        
        # 芳香族聚集
        if features['aromatic_clustering'] > 0.3:
            score += 0.1
        
        # 精氨酸含量
        if features['arg_ratio'] > 0.1:
            score += 0.05
        
        return min(score, 1.0)
    
    def _calculate_amphipathicity(self, sequence: str) -> float:
        """计算两性性（简化的疏水矩）"""
        if len(sequence) < 7:
            return 0.0
        
        # 使用滑动窗口检测疏水/亲水模式
        window_size = 7
        amphipathic_windows = 0
        total_windows = len(sequence) - window_size + 1
        
        for i in range(total_windows):
            window = sequence[i:i+window_size]
            hydrophobic_positions = [j for j, aa in enumerate(window) if aa in self.hydrophobic_aa]
            
            # 检查是否存在分离的疏水/亲水面
            if len(hydrophobic_positions) >= 2 and len(hydrophobic_positions) <= 5:
                # 简单判断：疏水残基是否聚集
                distances = np.diff(hydrophobic_positions)
                if np.mean(distances) > 1.5:  # 有一定间隔
                    amphipathic_windows += 1
        
        return amphipathic_windows / max(total_windows, 1)
    
    def _calculate_aromatic_clustering(self, sequence: str) -> float:
        """计算芳香族氨基酸聚集度"""
        if len(sequence) < 5:
            return 0.0
        
        aromatic_positions = [i for i, aa in enumerate(sequence) if aa in self.aromatic_aa]
        
        if len(aromatic_positions) < 2:
            return 0.0
        
        # 计算芳香族氨基酸之间的平均距离
        distances = np.diff(aromatic_positions)
        avg_distance = np.mean(distances)
        
        # 距离越小，聚集度越高
        if avg_distance <= 2:
            return 1.0
        elif avg_distance <= 4:
            return 0.5
        else:
            return 0.2
    
    def _get_empty_features(self) -> Dict:
        """返回空特征字典"""
        return {
            'length': 0,
            'net_charge': 0,
            'charge_density': 0,
            'hydrophobicity': 0,
            'avg_hydrophobicity': 0,
            'amphipathicity': 0,
            'aromaticity': 0,
            'flexibility': 0,
            'cysteine_ratio': 0,
            'beta_tendency': 0
        }
    
    def _calculate_summary(self, results: Dict, sequences: List[str]) -> Dict:
        """计算总结统计"""
        total_sequences = len(sequences)
        
        # 计算各类活性统计
        amp_active = results['AMP']['active_count']
        afp_active = results['AFP']['active_count']
        avp_active = results['AVP']['active_count']
        
        # 至少有一种活性
        any_activity = 0
        for activities in results['multi_functional']['activities_per_sequence']:
            if len(activities) > 0:
                any_activity += 1
        
        return {
            'total_sequences': total_sequences,
            'any_activity_ratio': any_activity / total_sequences,
            'amp_ratio': amp_active / total_sequences,
            'afp_ratio': afp_active / total_sequences,
            'avp_ratio': avp_active / total_sequences,
            'multi_functional_ratio': results['multi_functional']['multi_functional_ratio'],
            'most_common_activity': self._get_most_common_activity(results),
            'avg_confidence_scores': {
                'AMP': results['AMP']['avg_score'],
                'AFP': results['AFP']['avg_score'],
                'AVP': results['AVP']['avg_score']
            }
        }
    
    def _get_most_common_activity(self, results: Dict) -> str:
        """获取最常见的活性类型"""
        counts = {
            'AMP': results['AMP']['active_count'],
            'AFP': results['AFP']['active_count'],
            'AVP': results['AVP']['active_count']
        }
        return max(counts, key=counts.get)


def evaluate_model_activities(model_name: str, sequences_file: str) -> Dict:
    """
    评估模型生成序列的活性
    
    Args:
        model_name: 模型名称
        sequences_file: 序列文件路径
        
    Returns:
        活性评估结果
    """
    print(f"\n{'='*60}")
    print(f"评估模型: {model_name}")
    print(f"序列文件: {sequences_file}")
    
    # 读取序列
    with open(sequences_file, 'r') as f:
        sequences = [line.strip() for line in f if line.strip()]
    
    print(f"序列数量: {len(sequences)}")
    
    # 创建预测器并评估
    predictor = ComprehensiveActivityPredictor()
    results = predictor.predict_all_activities(sequences)
    
    # 添加模型信息
    results['model_name'] = model_name
    results['num_sequences'] = len(sequences)
    
    return results


def print_activity_report(results: Dict):
    """打印活性评估报告"""
    print(f"\n{'='*60}")
    print(f"📊 {results['model_name']} 活性评估报告")
    print(f"{'='*60}")
    
    summary = results['summary']
    
    print(f"\n总体统计:")
    print(f"  评估序列数: {summary['total_sequences']}")
    print(f"  具有活性比例: {summary['any_activity_ratio']:.1%}")
    print(f"  多功能肽比例: {summary['multi_functional_ratio']:.1%}")
    
    print(f"\n各类活性预测:")
    print(f"  AMP (抗菌): {summary['amp_ratio']:.1%} (置信度: {summary['avg_confidence_scores']['AMP']:.3f})")
    print(f"  AFP (抗真菌): {summary['afp_ratio']:.1%} (置信度: {summary['avg_confidence_scores']['AFP']:.3f})")
    print(f"  AVP (抗病毒): {summary['avp_ratio']:.1%} (置信度: {summary['avg_confidence_scores']['AVP']:.3f})")
    
    print(f"\n活性分布:")
    multi = results['multi_functional']
    print(f"  无活性: {multi['no_activity']} ({multi['no_activity']/summary['total_sequences']:.1%})")
    print(f"  单一活性: {multi['single_activity']} ({multi['single_activity']/summary['total_sequences']:.1%})")
    print(f"  双重活性: {multi['dual_activity']} ({multi['dual_activity']/summary['total_sequences']:.1%})")
    print(f"  三重活性: {multi['triple_activity']} ({multi['triple_activity']/summary['total_sequences']:.1%})")
    
    if multi['activity_combinations']:
        print(f"\n活性组合:")
        for combo, count in sorted(multi['activity_combinations'].items(), key=lambda x: -x[1]):
            print(f"  {combo}: {count}条")
    
    print(f"\n关键特征:")
    print(f"  AMP - 平均电荷: {results['AMP']['features']['avg_charge']:.2f}")
    print(f"  AMP - 平均疏水性: {results['AMP']['features']['avg_hydrophobicity']:.3f}")
    print(f"  AFP - 平均芳香性: {results['AFP']['features']['avg_aromaticity']:.3f}")
    print(f"  AVP - 平均芳香性: {results['AVP']['features']['avg_aromaticity']:.3f}")


def main():
    """主函数"""
    print("🔬 综合肽段活性评估")
    print("="*60)
    
    # 评估的模型
    models = [
        ("stage2_optimal", "Stage2_Optimal"),
        ("stage2_gpu45", "Stage2_GPU45"),
        ("stage2_structure", "Stage2_Structure")
    ]
    
    all_results = {}
    
    for model_file, model_name in models:
        seq_file = f"results/{model_file}_samples_v2.txt"
        
        if not Path(seq_file).exists():
            print(f"⚠️ 文件不存在: {seq_file}")
            continue
        
        # 评估活性
        results = evaluate_model_activities(model_name, seq_file)
        all_results[model_name] = results
        
        # 打印报告
        print_activity_report(results)
        
        # 保存结果
        output_file = f"results/activity_{model_file}.json"
        with open(output_file, 'w') as f:
            # 转换numpy类型为Python类型
            json_results = convert_numpy_to_python(results)
            json.dump(json_results, f, indent=2)
        print(f"\n✅ 结果已保存到: {output_file}")
    
    # 对比分析
    if len(all_results) > 1:
        print_comparison_report(all_results)
    
    # 保存综合结果
    with open("results/activity_all_models.json", 'w') as f:
        json_results = convert_numpy_to_python(all_results)
        json.dump(json_results, f, indent=2)
    
    print("\n✅ 活性评估完成！")


def convert_numpy_to_python(obj):
    """递归转换numpy类型为Python原生类型"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_to_python(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_to_python(item) for item in obj]
    else:
        return obj


def print_comparison_report(all_results: Dict):
    """打印对比报告"""
    print(f"\n{'='*60}")
    print("📊 模型活性对比")
    print(f"{'='*60}")
    
    print(f"\n{'模型':<20} {'AMP':<10} {'AFP':<10} {'AVP':<10} {'多功能':<10}")
    print("-" * 60)
    
    for model_name, results in all_results.items():
        summary = results['summary']
        print(f"{model_name:<20} "
              f"{summary['amp_ratio']*100:<10.1f} "
              f"{summary['afp_ratio']*100:<10.1f} "
              f"{summary['avp_ratio']*100:<10.1f} "
              f"{summary['multi_functional_ratio']*100:<10.1f}")
    
    # 找出最佳模型
    print("\n最佳活性模型:")
    
    # AMP最佳
    best_amp = max(all_results.items(), key=lambda x: x[1]['summary']['amp_ratio'])
    print(f"  AMP: {best_amp[0]} ({best_amp[1]['summary']['amp_ratio']:.1%})")
    
    # AFP最佳
    best_afp = max(all_results.items(), key=lambda x: x[1]['summary']['afp_ratio'])
    print(f"  AFP: {best_afp[0]} ({best_afp[1]['summary']['afp_ratio']:.1%})")
    
    # AVP最佳
    best_avp = max(all_results.items(), key=lambda x: x[1]['summary']['avp_ratio'])
    print(f"  AVP: {best_avp[0]} ({best_avp[1]['summary']['avp_ratio']:.1%})")
    
    # 多功能最佳
    best_multi = max(all_results.items(), key=lambda x: x[1]['summary']['multi_functional_ratio'])
    print(f"  多功能: {best_multi[0]} ({best_multi[1]['summary']['multi_functional_ratio']:.1%})")


if __name__ == "__main__":
    main()