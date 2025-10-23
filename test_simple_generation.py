#!/usr/bin/env python3
"""
简化的生成测试脚本 - 不使用ESMFold
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'  # 使用GPU 1

import torch
import sys
from pathlib import Path
import json
from omegaconf import OmegaConf
import numpy as np
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from structdiff.utils.config import load_config
from transformers import AutoTokenizer

def decode_sequences(logits, tokenizer):
    """解码生成的序列"""
    # 获取最可能的token
    pred_tokens = torch.argmax(logits, dim=-1)
    
    sequences = []
    for tokens in pred_tokens:
        # 解码为字符串
        seq = tokenizer.decode(tokens.cpu().numpy(), skip_special_tokens=True)
        # 清理序列
        seq = seq.replace(' ', '').replace('<pad>', '').replace('<cls>', '').replace('<eos>', '')
        sequences.append(seq)
    
    return sequences

def simple_generation():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 加载检查点
    checkpoint_path = "outputs/separated_stage2_restart/checkpoints/best_model.pth"
    print(f"加载检查点: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    print(f"检查点键: {checkpoint.keys()}")
    
    # 获取模型权重
    if 'model' in checkpoint:
        model_dict = checkpoint['model']
        decoder_dict = {k: v for k, v in model_dict.items() if 'decode_projection' in k}
        print(f"找到解码器权重: {decoder_dict.keys()}")
    
    # 加载配置
    config = load_config("configs/separated_training_stage2_restart.yaml")
    
    # 创建分词器
    tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
    vocab_size = len(tokenizer)
    print(f"词汇表大小: {vocab_size}")
    
    # 直接创建一个简单的生成器
    import torch.nn as nn
    
    class SimpleGenerator(nn.Module):
        def __init__(self, hidden_dim=320, vocab_size=33):
            super().__init__()
            self.decode_projection = nn.Linear(hidden_dim, vocab_size)
            self.hidden_dim = hidden_dim
            
        def forward(self, x):
            return self.decode_projection(x)
    
    model = SimpleGenerator(hidden_dim=320, vocab_size=33)
    
    # 加载权重
    if 'model' in checkpoint:
        model_dict = checkpoint['model']
        # 只加载decode_projection层
        decode_dict = {k.replace('decode_projection.', ''): v 
                       for k, v in model_dict.items() 
                       if 'decode_projection' in k}
        if decode_dict:
            model.decode_projection.load_state_dict(decode_dict)
            print("✓ 解码器权重加载成功")
    
    model = model.to(device)
    model.eval()
    
    print("\n开始生成肽段...")
    
    # 生成参数
    num_samples = 10
    seq_length = 20
    
    generated_sequences = []
    
    with torch.no_grad():
        # 生成随机隐藏状态（模拟扩散模型的输出）
        hidden_states = torch.randn(num_samples, seq_length, model.hidden_dim).to(device)
        
        # 通过解码器
        logits = model(hidden_states)
        
        # 解码序列
        sequences = decode_sequences(logits, tokenizer)
        
        for i, seq in enumerate(sequences):
            # 清理序列，只保留有效氨基酸
            clean_seq = ''.join([c for c in seq.upper() if c in 'ACDEFGHIKLMNPQRSTVWY'])
            if len(clean_seq) > 5:  # 只保留长度大于5的序列
                generated_sequences.append(clean_seq)
                print(f"序列 {i+1}: {clean_seq}")
    
    # 保存结果
    output_file = "results/generations/simple_test.fasta"
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    
    records = []
    for i, seq in enumerate(generated_sequences):
        record = SeqRecord(
            Seq(seq),
            id=f"peptide_{i+1}",
            description=f"Generated antimicrobial peptide"
        )
        records.append(record)
    
    SeqIO.write(records, output_file, "fasta")
    print(f"\n✅ 生成完成！保存到: {output_file}")
    print(f"生成了 {len(generated_sequences)} 个有效序列")
    
    # 简单统计
    if generated_sequences:
        lengths = [len(seq) for seq in generated_sequences]
        print(f"平均长度: {np.mean(lengths):.1f}")
        print(f"长度范围: {min(lengths)}-{max(lengths)}")

if __name__ == "__main__":
    simple_generation()