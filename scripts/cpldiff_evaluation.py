#!/usr/bin/env python3
"""
CPL-Diff标准评估系统
实现与CPL-Diff论文完全一致的评估指标
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
import argparse
import json
import math
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from statistics import mean, stdev
from collections import defaultdict
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 检查依赖
try:
    from transformers import AutoTokenizer, AutoModelForMaskedLM
    HAS_TRANSFORMERS = True
except ImportError:
    print("⚠️ transformers not installed. ESM-2 perplexity will not be available.")
    HAS_TRANSFORMERS = False

try:
    from modlamp.descriptors import GlobalDescriptor, PeptideDescriptor
    HAS_MODLAMP = True
except ImportError:
    print("⚠️ modlamp not installed. Instability and physicochemical properties will not be available.")
    print("   Install with: pip install modlamp")
    HAS_MODLAMP = False

try:
    from Bio import SeqIO, Align
    from Bio.Align import substitution_matrices
    HAS_BIOPYTHON = True
except ImportError:
    print("⚠️ biopython not installed. Similarity scores will not be available.")
    print("   Install with: pip install biopython")
    HAS_BIOPYTHON = False

try:
    from structdiff.models.esmfold_wrapper import ESMFoldWrapper
    HAS_ESMFOLD = True
except:
    HAS_ESMFOLD = False
    print("⚠️ ESMFold not available. pLDDT scores will not be calculated.")


class CPLDiffEvaluator:
    """CPL-Diff标准评估器"""
    
    def __init__(self, device: str = None, reference_file: str = None):
        """
        初始化评估器
        
        Args:
            device: 计算设备 (cuda/cpu)
            reference_file: 参考序列文件路径（用于相似性计算）
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔧 使用设备: {self.device}")
        
        self.reference_file = reference_file
        self.reference_sequences = []
        if reference_file and Path(reference_file).exists():
            self.reference_sequences = self._load_sequences(reference_file)
            print(f"📂 加载了 {len(self.reference_sequences)} 条参考序列")
        
        # 初始化模型
        self._init_models()
        
    def _init_models(self):
        """初始化所需的模型"""
        self.esm2_model = None
        self.esm2_tokenizer = None
        self.esmfold_model = None
        
        # 初始化ESM-2模型（用于Pseudo-Perplexity）
        if HAS_TRANSFORMERS:
            try:
                print("📥 加载ESM-2模型...")
                model_name = 'facebook/esm2_t6_8M_UR50D'
                self.esm2_tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.esm2_model = AutoModelForMaskedLM.from_pretrained(model_name)
                self.esm2_model = self.esm2_model.to(self.device)
                self.esm2_model.eval()
                print("✅ ESM-2模型加载成功")
            except Exception as e:
                print(f"❌ ESM-2模型加载失败: {e}")
                self.esm2_model = None
        
        # 初始化ESMFold模型（用于pLDDT）
        if HAS_ESMFOLD:
            try:
                print("📥 加载ESMFold模型...")
                self.esmfold_model = ESMFoldWrapper(device=self.device)
                if self.esmfold_model.available:
                    print("✅ ESMFold模型加载成功")
                else:
                    print("⚠️ ESMFold模型不可用")
                    self.esmfold_model = None
            except Exception as e:
                print(f"❌ ESMFold模型加载失败: {e}")
                self.esmfold_model = None
    
    def _load_sequences(self, file_path: str) -> List[str]:
        """加载序列文件"""
        sequences = []
        file_path = Path(file_path)
        
        if file_path.suffix == '.fasta':
            # FASTA格式
            if HAS_BIOPYTHON:
                for record in SeqIO.parse(file_path, "fasta"):
                    sequences.append(str(record.seq))
            else:
                # 简单的FASTA解析
                with open(file_path, 'r') as f:
                    seq = ''
                    for line in f:
                        if line.startswith('>'):
                            if seq:
                                sequences.append(seq)
                                seq = ''
                        else:
                            seq += line.strip()
                    if seq:
                        sequences.append(seq)
        else:
            # 文本格式（每行一个序列）
            with open(file_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        sequences.append(line)
        
        return sequences
    
    def calculate_pseudo_perplexity(self, sequences: List[str]) -> Dict:
        """
        计算ESM-2 Pseudo-Perplexity（伪困惑度）
        与CPL-Diff完全一致的实现
        
        Args:
            sequences: 序列列表
            
        Returns:
            包含perplexity统计的字典
        """
        if not self.esm2_model or not sequences:
            return {"error": "ESM-2 model not available or no sequences"}
        
        print("🔬 计算ESM-2 Pseudo-Perplexity...")
        perplexities = []
        
        with torch.no_grad():
            for seq in tqdm(sequences, desc="Calculating perplexity"):
                try:
                    # 编码序列
                    tensor_input = self.esm2_tokenizer.encode(seq, return_tensors='pt')
                    seq_len = tensor_input.size(-1)
                    
                    # 创建重复输入（每个位置一个副本）
                    repeat_input = tensor_input.repeat(seq_len - 2, 1)
                    
                    # 创建掩码矩阵（逐位掩码，跳过CLS和SEP）
                    mask = torch.ones(seq_len - 1).diag(1)[:-2]
                    masked_input = repeat_input.masked_fill(mask == 1, self.esm2_tokenizer.mask_token_id)
                    
                    # 准备标签（-100表示不计算loss的位置）
                    labels = repeat_input.masked_fill(
                        masked_input != self.esm2_tokenizer.mask_token_id, -100
                    ).to(self.device)
                    
                    # 计算loss
                    outputs = self.esm2_model(masked_input.to(self.device), labels=labels)
                    loss = outputs.loss
                    
                    # 计算perplexity
                    perplexity = torch.exp(loss).item()
                    perplexities.append(perplexity)
                    
                except Exception as e:
                    print(f"⚠️ 序列 {seq[:10]}... 计算失败: {e}")
                    continue
        
        if perplexities:
            return {
                "mean": np.mean(perplexities),
                "std": np.std(perplexities),
                "min": np.min(perplexities),
                "max": np.max(perplexities),
                "values": perplexities[:10]  # 保存前10个值作为示例
            }
        else:
            return {"error": "No valid perplexity values calculated"}
    
    def calculate_plddt(self, sequences: List[str], sample_size: int = 20) -> Dict:
        """
        计算pLDDT分数（预测局部距离差异测试）
        
        Args:
            sequences: 序列列表
            sample_size: 采样数量（ESMFold较慢）
            
        Returns:
            包含pLDDT统计的字典
        """
        if not self.esmfold_model or not sequences:
            return {"error": "ESMFold not available or no sequences"}
        
        print(f"🔬 计算pLDDT分数（采样{min(sample_size, len(sequences))}条）...")
        plddt_scores = []
        
        # 随机采样
        sampled_sequences = sequences[:sample_size] if len(sequences) > sample_size else sequences
        
        for seq in tqdm(sampled_sequences, desc="Calculating pLDDT"):
            try:
                result = self.esmfold_model.predict_structure(seq)
                if result and 'plddt' in result:
                    # 获取pLDDT张量并转换为numpy
                    plddt_tensor = result['plddt']
                    if hasattr(plddt_tensor, 'cpu'):
                        plddt_values = plddt_tensor.cpu().numpy()
                    else:
                        plddt_values = plddt_tensor
                    
                    # 计算平均pLDDT
                    avg_plddt = float(np.mean(plddt_values))
                    
                    # pLDDT应该在0-100范围内
                    if avg_plddt > 0 and avg_plddt <= 100:
                        plddt_scores.append(avg_plddt)
                    else:
                        print(f"⚠️ 序列 {seq[:10]}... pLDDT值异常: {avg_plddt}")
                else:
                    print(f"⚠️ 序列 {seq[:10]}... 未返回pLDDT")
            except Exception as e:
                print(f"⚠️ 序列 {seq[:10]}... pLDDT计算失败: {e}")
                import traceback
                print(f"   详细错误: {traceback.format_exc()}")
                continue
        
        if plddt_scores:
            return {
                "mean": np.mean(plddt_scores),
                "std": np.std(plddt_scores),
                "min": np.min(plddt_scores),
                "max": np.max(plddt_scores),
                "sample_size": len(plddt_scores)
            }
        else:
            return {"error": "No valid pLDDT scores calculated"}
    
    def calculate_instability(self, sequences: List[str]) -> Dict:
        """
        计算不稳定性指数
        使用modlAMP包，与CPL-Diff一致
        
        Args:
            sequences: 序列列表
            
        Returns:
            包含instability统计的字典
        """
        if not HAS_MODLAMP or not sequences:
            return {"error": "modlAMP not available or no sequences"}
        
        print("🔬 计算Instability Index...")
        
        # 创建临时FASTA文件
        temp_fasta = "temp_sequences.fasta"
        with open(temp_fasta, 'w') as f:
            for i, seq in enumerate(sequences):
                f.write(f">seq_{i}\n{seq}\n")
        
        try:
            # 使用GlobalDescriptor计算
            desc = GlobalDescriptor(temp_fasta)
            desc.instability_index()
            instability_scores = desc.descriptor.squeeze()
            
            # 确保是列表
            if not isinstance(instability_scores, (list, np.ndarray)):
                instability_scores = [instability_scores]
            
            # 清理临时文件
            os.remove(temp_fasta)
            
            return {
                "mean": np.mean(instability_scores),
                "std": np.std(instability_scores),
                "min": np.min(instability_scores),
                "max": np.max(instability_scores),
                "below_40": sum(1 for s in instability_scores if s < 40) / len(instability_scores)
            }
        except Exception as e:
            print(f"❌ Instability计算失败: {e}")
            if os.path.exists(temp_fasta):
                os.remove(temp_fasta)
            return {"error": str(e)}
    
    def calculate_similarity(self, sequences: List[str]) -> Dict:
        """
        计算相似性分数
        使用BLOSUM62矩阵，与CPL-Diff一致
        
        Args:
            sequences: 序列列表
            
        Returns:
            包含similarity统计的字典
        """
        if not HAS_BIOPYTHON or not sequences:
            return {"error": "Biopython not available or no sequences"}
        
        if not self.reference_sequences:
            return {"error": "No reference sequences loaded"}
        
        print("🔬 计算Similarity Score...")
        
        # 初始化比对器
        aligner = Align.PairwiseAligner()
        aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
        
        similarity_scores = []
        
        for seq in tqdm(sequences, desc="Calculating similarity"):
            seq_scores = []
            for ref_seq in self.reference_sequences[:100]:  # 限制参考序列数量
                try:
                    alignments = aligner.align(seq, ref_seq)
                    if alignments:
                        score = alignments[0].score
                        seq_scores.append(score)
                except Exception:
                    continue
            
            if seq_scores:
                # 取平均分数
                avg_score = np.mean(seq_scores)
                similarity_scores.append(avg_score)
        
        if similarity_scores:
            return {
                "mean": np.mean(similarity_scores),
                "std": np.std(similarity_scores),
                "min": np.min(similarity_scores),
                "max": np.max(similarity_scores)
            }
        else:
            return {"error": "No valid similarity scores calculated"}
    
    def calculate_functional_activity(self, sequences: List[str]) -> Dict:
        """
        计算功能活性（AMP/AFP/AVP）
        
        Args:
            sequences: 序列列表
            
        Returns:
            活性评估结果
        """
        print("🔬 计算功能活性...")
        
        try:
            # 导入活性预测器
            import sys
            import os
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from scripts.activity_prediction import ComprehensiveActivityPredictor
            
            predictor = ComprehensiveActivityPredictor()
            results = predictor.predict_all_activities(sequences)
            
            # 提取关键指标
            return {
                "amp_ratio": results['summary']['amp_ratio'],
                "afp_ratio": results['summary']['afp_ratio'],
                "avp_ratio": results['summary']['avp_ratio'],
                "any_activity_ratio": results['summary']['any_activity_ratio'],
                "multi_functional_ratio": results['summary']['multi_functional_ratio'],
                "avg_confidence": {
                    "AMP": results['summary']['avg_confidence_scores']['AMP'],
                    "AFP": results['summary']['avg_confidence_scores']['AFP'],
                    "AVP": results['summary']['avg_confidence_scores']['AVP']
                },
                "activity_distribution": {
                    "no_activity": results['multi_functional']['no_activity'],
                    "single_activity": results['multi_functional']['single_activity'],
                    "dual_activity": results['multi_functional']['dual_activity'],
                    "triple_activity": results['multi_functional']['triple_activity']
                },
                "high_confidence_amp": results['AMP']['high_confidence'],
                "high_confidence_afp": results['AFP']['high_confidence'],
                "high_confidence_avp": results['AVP']['high_confidence']
            }
        except Exception as e:
            print(f"⚠️ 功能活性计算错误: {e}")
            return {"error": str(e)}
    
    def calculate_physicochemical_properties(self, sequences: List[str]) -> Dict:
        """
        计算理化性质
        包括：电荷、等电点、疏水性、芳香性
        
        Args:
            sequences: 序列列表
            
        Returns:
            包含理化性质统计的字典
        """
        if not HAS_MODLAMP or not sequences:
            return {"error": "modlAMP not available or no sequences"}
        
        print("🔬 计算理化性质...")
        
        # 创建临时FASTA文件
        temp_fasta = "temp_sequences.fasta"
        with open(temp_fasta, 'w') as f:
            for i, seq in enumerate(sequences):
                f.write(f">seq_{i}\n{seq}\n")
        
        try:
            properties = {}
            
            # 使用PeptideDescriptor计算各种性质
            desc = PeptideDescriptor(temp_fasta, 'eisenberg')  # Eisenberg疏水性标度
            
            # 1. 疏水性 (Hydrophobicity)
            desc.calculate_moment(window=7)  # 窗口大小7，与CPL-Diff一致
            hydrophobicity = desc.descriptor[:, 0] if desc.descriptor.ndim > 1 else desc.descriptor
            properties['hydrophobicity'] = {
                "mean": float(np.mean(hydrophobicity)),
                "std": float(np.std(hydrophobicity)),
                "min": float(np.min(hydrophobicity)),
                "max": float(np.max(hydrophobicity))
            }
            
            # 2. 电荷 (Charge at pH 7.4)
            desc.calculate_charge(ph=7.4)
            charge = desc.descriptor[:, 0] if desc.descriptor.ndim > 1 else desc.descriptor
            properties['charge'] = {
                "mean": float(np.mean(charge)),
                "std": float(np.std(charge)),
                "min": float(np.min(charge)),
                "max": float(np.max(charge))
            }
            
            # 3. 等电点 (Isoelectric Point)
            desc.isoelectric_point()
            pi = desc.descriptor[:, 0] if desc.descriptor.ndim > 1 else desc.descriptor
            properties['isoelectric_point'] = {
                "mean": float(np.mean(pi)),
                "std": float(np.std(pi)),
                "min": float(np.min(pi)),
                "max": float(np.max(pi))
            }
            
            # 4. 芳香性 (Aromaticity) - F, W, Y的比例
            aromaticity_scores = []
            for seq in sequences:
                aromatic_count = sum(1 for aa in seq if aa in 'FWY')
                aromaticity = aromatic_count / len(seq) if seq else 0
                aromaticity_scores.append(aromaticity)
            
            properties['aromaticity'] = {
                "mean": float(np.mean(aromaticity_scores)),
                "std": float(np.std(aromaticity_scores)),
                "min": float(np.min(aromaticity_scores)),
                "max": float(np.max(aromaticity_scores))
            }
            
            # 清理临时文件
            os.remove(temp_fasta)
            
            return properties
            
        except Exception as e:
            print(f"❌ 理化性质计算失败: {e}")
            if os.path.exists(temp_fasta):
                os.remove(temp_fasta)
            return {"error": str(e)}
    
    def evaluate_sequences(self, sequences: List[str], name: str = "Unknown") -> Dict:
        """
        对序列进行完整评估
        
        Args:
            sequences: 序列列表
            name: 数据集名称
            
        Returns:
            完整的评估结果
        """
        print(f"\n{'='*60}")
        print(f"📊 评估数据集: {name}")
        print(f"   序列数量: {len(sequences)}")
        print(f"{'='*60}")
        
        results = {
            "name": name,
            "num_sequences": len(sequences)
        }
        
        # 1. ESM-2 Pseudo-Perplexity
        if self.esm2_model:
            results["pseudo_perplexity"] = self.calculate_pseudo_perplexity(sequences)
        
        # 2. pLDDT
        if self.esmfold_model:
            results["plddt"] = self.calculate_plddt(sequences)
        
        # 3. Instability
        if HAS_MODLAMP:
            results["instability"] = self.calculate_instability(sequences)
        
        # 4. Similarity
        if HAS_BIOPYTHON and self.reference_sequences:
            results["similarity"] = self.calculate_similarity(sequences)
        
        # 5. Physicochemical Properties
        if HAS_MODLAMP:
            results["physicochemical"] = self.calculate_physicochemical_properties(sequences)
        
        # 6. Functional Activity (AMP/AFP/AVP)
        try:
            results["functional_activity"] = self.calculate_functional_activity(sequences)
        except Exception as e:
            print(f"⚠️ 功能活性评估失败: {e}")
            results["functional_activity"] = {"error": str(e)}
        
        # 计算信息熵
        entropy_scores = []
        for seq in sequences:
            if seq:
                # 计算Shannon熵
                aa_counts = defaultdict(int)
                for aa in seq:
                    aa_counts[aa] += 1
                seq_len = len(seq)
                entropy = 0
                for count in aa_counts.values():
                    p = count / seq_len
                    if p > 0:
                        entropy -= p * math.log2(p)
                entropy_scores.append(entropy)
        
        if entropy_scores:
            results["entropy"] = {
                "mean": np.mean(entropy_scores),
                "std": np.std(entropy_scores),
                "min": np.min(entropy_scores),
                "max": np.max(entropy_scores)
            }
        
        return results
    
    def print_results(self, results: Dict):
        """打印评估结果"""
        print(f"\n📊 {results['name']} 评估结果")
        print("="*60)
        
        # Pseudo-Perplexity
        if "pseudo_perplexity" in results and "mean" in results["pseudo_perplexity"]:
            pp = results["pseudo_perplexity"]
            print(f"ESM-2 Pseudo-Perplexity: {pp['mean']:.2f} ± {pp['std']:.2f}")
            print(f"  Range: [{pp['min']:.2f}, {pp['max']:.2f}]")
        
        # pLDDT
        if "plddt" in results and "mean" in results["plddt"]:
            plddt = results["plddt"]
            print(f"pLDDT Score: {plddt['mean']:.2f} ± {plddt['std']:.2f}")
            print(f"  Range: [{plddt['min']:.2f}, {plddt['max']:.2f}]")
        
        # Instability
        if "instability" in results and "mean" in results["instability"]:
            inst = results["instability"]
            print(f"Instability Index: {inst['mean']:.2f} ± {inst['std']:.2f}")
            print(f"  Range: [{inst['min']:.2f}, {inst['max']:.2f}]")
            print(f"  Stable (<40): {inst['below_40']*100:.1f}%")
        
        # Similarity
        if "similarity" in results and "mean" in results["similarity"]:
            sim = results["similarity"]
            print(f"Similarity Score: {sim['mean']:.2f} ± {sim['std']:.2f}")
            print(f"  Range: [{sim['min']:.2f}, {sim['max']:.2f}]")
        
        # Physicochemical Properties
        if "physicochemical" in results:
            phys = results["physicochemical"]
            if "charge" in phys:
                print(f"Charge (pH 7.4): {phys['charge']['mean']:.2f} ± {phys['charge']['std']:.2f}")
            if "hydrophobicity" in phys:
                print(f"Hydrophobicity: {phys['hydrophobicity']['mean']:.3f} ± {phys['hydrophobicity']['std']:.3f}")
            if "aromaticity" in phys:
                print(f"Aromaticity: {phys['aromaticity']['mean']:.3f} ± {phys['aromaticity']['std']:.3f}")
            if "isoelectric_point" in phys:
                print(f"Isoelectric Point: {phys['isoelectric_point']['mean']:.2f} ± {phys['isoelectric_point']['std']:.2f}")
        
        # Entropy
        if "entropy" in results:
            ent = results["entropy"]
            print(f"Shannon Entropy: {ent['mean']:.2f} ± {ent['std']:.2f}")
        
        print("="*60)
    
    def compare_with_cpldiff(self, results: Dict) -> Dict:
        """
        与CPL-Diff论文结果对比
        
        Args:
            results: 评估结果
            
        Returns:
            对比分析
        """
        # CPL-Diff AMP基准值（来自论文）
        cpldiff_benchmarks = {
            "pseudo_perplexity": {"mean": 10.58, "std": 4.62},
            "instability": {"mean": 37.91, "std": 59.15},
            "entropy": {"mean": 2.40, "std": 0.79}
        }
        
        comparison = {}
        
        # Perplexity对比
        if "pseudo_perplexity" in results and "mean" in results["pseudo_perplexity"]:
            our_pp = results["pseudo_perplexity"]["mean"]
            cpldiff_pp = cpldiff_benchmarks["pseudo_perplexity"]["mean"]
            comparison["perplexity_diff"] = our_pp - cpldiff_pp
            comparison["perplexity_ratio"] = our_pp / cpldiff_pp
            comparison["perplexity_better"] = our_pp < cpldiff_pp
        
        # Instability对比
        if "instability" in results and "mean" in results["instability"]:
            our_inst = results["instability"]["mean"]
            cpldiff_inst = cpldiff_benchmarks["instability"]["mean"]
            comparison["instability_diff"] = our_inst - cpldiff_inst
            comparison["instability_ratio"] = our_inst / cpldiff_inst
            comparison["instability_better"] = our_inst < cpldiff_inst
        
        return comparison


def main():
    parser = argparse.ArgumentParser(description='CPL-Diff标准评估')
    parser.add_argument('--sequences', type=str, required=True, help='序列文件路径')
    parser.add_argument('--reference', type=str, help='参考序列文件（用于相似性计算）')
    parser.add_argument('--name', type=str, default='Unknown', help='数据集名称')
    parser.add_argument('--output', type=str, help='输出JSON文件路径')
    parser.add_argument('--device', type=str, help='计算设备 (cuda/cpu)')
    
    args = parser.parse_args()
    
    # 检查序列文件
    if not Path(args.sequences).exists():
        print(f"❌ 序列文件不存在: {args.sequences}")
        return
    
    # 初始化评估器
    evaluator = CPLDiffEvaluator(device=args.device, reference_file=args.reference)
    
    # 加载序列
    sequences = evaluator._load_sequences(args.sequences)
    print(f"📂 加载了 {len(sequences)} 条序列")
    
    # 评估
    results = evaluator.evaluate_sequences(sequences, name=args.name)
    
    # 打印结果
    evaluator.print_results(results)
    
    # 与CPL-Diff对比
    comparison = evaluator.compare_with_cpldiff(results)
    if comparison:
        print("\n📈 与CPL-Diff对比:")
        for key, value in comparison.items():
            print(f"  {key}: {value}")
    
    # 保存结果
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 结果保存到: {args.output}")


if __name__ == "__main__":
    main()