#!/usr/bin/env python3
"""
批量评估多个第一阶段实验的脚本
对比分析不同配置的性能差异
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List
import argparse
from datetime import datetime
from collections import defaultdict
import subprocess
import yaml

from evaluate_stage1 import Stage1Evaluator


def find_experiments(base_dir: str = "./outputs") -> List[Dict]:
    """
    自动发现完成的实验
    
    Returns:
        实验信息列表，每个包含config_path和checkpoint_path
    """
    experiments = []
    base_path = Path(base_dir)
    
    # 实验目录模式
    experiment_patterns = [
        "stage1_*",
        "separated_*",
        "*stage1*"
    ]
    
    for pattern in experiment_patterns:
        for exp_dir in base_path.glob(pattern):
            if exp_dir.is_dir():
                # 查找配置文件
                config_path = None
                for config_pattern in ["*.yaml", "*.yml"]:
                    configs = list(Path("./configs").glob(f"*{exp_dir.name}*"))
                    if configs:
                        config_path = str(configs[0])
                        break
                
                if not config_path:
                    # 尝试从常见配置中匹配
                    config_map = {
                        "stage1_gpu01": "configs/stage1_gpu01.yaml",
                        "stage1_high_lr_gpu1": "configs/stage1_high_lr_gpu1.yaml",
                        "stage1_large_batch_v2": "configs/stage1_large_batch_v2.yaml",
                        "stage1_amp_optimized_gpu3": "configs/stage1_amp_optimized_gpu3.yaml",
                        "stage1_linear_schedule_gpu5": "configs/stage1_linear_schedule_gpu5.yaml",
                        "separated_training_structure_enabled": "configs/separated_training_structure_enabled.yaml"
                    }
                    config_path = config_map.get(exp_dir.name)
                
                # 查找检查点
                checkpoint_dir = exp_dir / "checkpoints"
                if checkpoint_dir.exists():
                    # 寻找最佳检查点
                    checkpoints = list(checkpoint_dir.glob("best_*.pth"))
                    if not checkpoints:
                        checkpoints = list(checkpoint_dir.glob("checkpoint_*.pth"))
                    if not checkpoints:
                        checkpoints = list(checkpoint_dir.glob("*.pth"))
                    
                    if checkpoints and config_path and Path(config_path).exists():
                        # 选择最新的检查点
                        checkpoint_path = str(max(checkpoints, key=lambda x: x.stat().st_mtime))
                        
                        experiments.append({
                            'name': exp_dir.name,
                            'config_path': config_path,
                            'checkpoint_path': checkpoint_path,
                            'output_dir': str(exp_dir)
                        })
    
    return experiments


def run_single_evaluation(experiment: Dict, output_base: str = "./evaluation_results") -> Dict:
    """
    运行单个实验的评估
    
    Args:
        experiment: 实验信息字典
        output_base: 输出基目录
        
    Returns:
        评估结果字典
    """
    print(f"Evaluating {experiment['name']}...")
    
    try:
        # 创建评估器
        evaluator = Stage1Evaluator(
            config_path=experiment['config_path'],
            checkpoint_path=experiment['checkpoint_path'],
            device="cuda"
        )
        
        # 执行评估
        results = evaluator.evaluate_all()
        
        # 保存结果
        output_dir = Path(output_base) / experiment['name']
        evaluator.save_results(str(output_dir))
        
        # 添加实验信息
        results['experiment_info'] = experiment
        results['evaluation_success'] = True
        
        return results
        
    except Exception as e:
        print(f"Error evaluating {experiment['name']}: {str(e)}")
        return {
            'experiment_info': experiment,
            'evaluation_success': False,
            'error': str(e)
        }


def extract_key_metrics(results: Dict) -> Dict:
    """
    从完整结果中提取关键指标用于对比
    
    Args:
        results: 完整评估结果
        
    Returns:
        关键指标字典
    """
    key_metrics = {}
    
    if not results.get('evaluation_success', False):
        return {'error': results.get('error', 'Unknown error')}
    
    metrics = results.get('metrics', {})
    
    # 去噪质量 (使用中等噪声水平的MSE)
    if 'denoising' in metrics:
        denoising = metrics['denoising']
        key_metrics['denoising_mse_0.5'] = denoising.get('mse_noise_0.5', {}).get('mean', None)
        key_metrics['snr_improvement_0.5'] = denoising.get('snr_improvement_0.5', {}).get('mean', None)
    
    # 重建准确性
    if 'reconstruction' in metrics:
        recon = metrics['reconstruction']
        key_metrics['token_accuracy'] = recon.get('token_accuracy', {}).get('mean', None)
        key_metrics['sequence_accuracy'] = recon.get('sequence_accuracy', {}).get('mean', None)
        key_metrics['perplexity'] = recon.get('perplexity', {}).get('mean', None)
    
    # 嵌入空间质量
    if 'embedding' in metrics:
        embedding = metrics['embedding']
        key_metrics['intrinsic_dimension'] = embedding.get('intrinsic_dimension', None)
        key_metrics['isotropy'] = embedding.get('isotropy', None)
        
        embed_stats = embedding.get('embedding_stats', {})
        key_metrics['mean_embedding_norm'] = embed_stats.get('mean_norm', None)
        key_metrics['embedding_sparsity'] = embed_stats.get('sparsity', None)
        
        class_sep = embedding.get('class_separation', {})
        key_metrics['separation_ratio'] = class_sep.get('separation_ratio', None)
    
    # 梯度流稳定性
    if 'gradients' in metrics:
        gradients = metrics['gradients']
        grad_norms = gradients.get('gradient_norms', {})
        vanishing_ratios = gradients.get('vanishing_gradient_ratio', {})
        
        # 计算平均梯度范数
        if grad_norms:
            mean_grad_norms = [info['mean'] for info in grad_norms.values()]
            key_metrics['avg_gradient_norm'] = np.mean(mean_grad_norms) if mean_grad_norms else None
        
        # 计算梯度消失比例
        if vanishing_ratios:
            key_metrics['avg_vanishing_ratio'] = np.mean(list(vanishing_ratios.values()))
    
    # 时间步性能
    if 'timesteps' in metrics:
        timesteps = metrics['timesteps']
        perf_curve = timesteps.get('performance_curve', {})
        if 'mse_values' in perf_curve:
            key_metrics['avg_timestep_mse'] = np.mean(perf_curve['mse_values'])
            key_metrics['timestep_mse_std'] = np.std(perf_curve['mse_values'])
    
    # 结构特征利用
    if 'structure' in metrics:
        structure = metrics['structure']
        struct_impact = structure.get('structure_impact', {})
        key_metrics['structure_improvement'] = struct_impact.get('mean_improvement', None)
        key_metrics['structure_positive_ratio'] = struct_impact.get('positive_impact_ratio', None)
    
    # 噪声鲁棒性
    if 'robustness' in metrics:
        robustness = metrics['robustness']
        # 使用中等扰动的相对变化
        key_metrics['robustness_0.1'] = robustness.get('perturbation_0.1_relative', {}).get('mean', None)
    
    # 生成质量
    if 'generation' in metrics:
        generation = metrics['generation']
        if 'error' not in generation:
            key_metrics['uniqueness'] = generation.get('uniqueness', None)
            key_metrics['aa_diversity'] = generation.get('aa_diversity', None)
            key_metrics['avg_similarity'] = generation.get('avg_similarity', None)
    
    return key_metrics


def create_comparison_report(all_results: List[Dict], output_dir: str):
    """
    创建对比分析报告
    
    Args:
        all_results: 所有实验的评估结果
        output_dir: 输出目录
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 提取关键指标
    comparison_data = []
    for results in all_results:
        if results.get('evaluation_success', False):
            exp_info = results['experiment_info']
            key_metrics = extract_key_metrics(results)
            
            # 从配置中提取训练参数
            config_path = exp_info['config_path']
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # 提取训练配置参数
            stage1_config = config.get('separated_training', {}).get('stage1', {})
            
            row_data = {
                'experiment_name': exp_info['name'],
                'batch_size': stage1_config.get('batch_size', None),
                'learning_rate': stage1_config.get('learning_rate', None),
                'noise_schedule': config.get('diffusion', {}).get('noise_schedule', None),
                'use_amp': config.get('training_enhancements', {}).get('use_amp', None),
                'gradient_accumulation': config.get('training_enhancements', {}).get('gradient_accumulation_steps', None),
                **key_metrics
            }
            
            comparison_data.append(row_data)
    
    # 创建DataFrame
    df = pd.DataFrame(comparison_data)
    
    # 保存到CSV
    csv_path = output_path / f"experiment_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Comparison data saved to {csv_path}")
    
    # 创建可视化报告
    create_comparison_plots(df, output_path)
    
    # 生成排名报告
    generate_ranking_report(df, output_path)
    
    return df


def create_comparison_plots(df: pd.DataFrame, output_dir: Path):
    """创建对比图表"""
    
    # 设置图表样式
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 创建多子图布局
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle('Stage 1 Experiments Comparison', fontsize=16)
    
    # 1. 去噪质量对比
    ax = axes[0, 0]
    if 'denoising_mse_0.5' in df.columns and not df['denoising_mse_0.5'].isna().all():
        df_plot = df.dropna(subset=['denoising_mse_0.5'])
        bars = ax.bar(range(len(df_plot)), df_plot['denoising_mse_0.5'])
        ax.set_xlabel('Experiment')
        ax.set_ylabel('Denoising MSE')
        ax.set_title('Denoising Quality (Noise=0.5)')
        ax.set_xticks(range(len(df_plot)))
        ax.set_xticklabels(df_plot['experiment_name'], rotation=45, ha='right')
        
        # 标注数值
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', fontsize=8)
    
    # 2. 重建准确性对比
    ax = axes[0, 1]
    accuracy_cols = ['token_accuracy', 'sequence_accuracy']
    available_cols = [col for col in accuracy_cols if col in df.columns and not df[col].isna().all()]
    if available_cols:
        df_acc = df.dropna(subset=available_cols)
        x = np.arange(len(df_acc))
        width = 0.35
        
        for i, col in enumerate(available_cols):
            ax.bar(x + i*width, df_acc[col], width, label=col.replace('_', ' ').title())
        
        ax.set_xlabel('Experiment')
        ax.set_ylabel('Accuracy')
        ax.set_title('Reconstruction Accuracy')
        ax.set_xticks(x + width/2)
        ax.set_xticklabels(df_acc['experiment_name'], rotation=45, ha='right')
        ax.legend()
    
    # 3. 嵌入空间质量
    ax = axes[0, 2]
    if 'isotropy' in df.columns and not df['isotropy'].isna().all():
        df_plot = df.dropna(subset=['isotropy'])
        bars = ax.bar(range(len(df_plot)), df_plot['isotropy'])
        ax.set_xlabel('Experiment')
        ax.set_ylabel('Isotropy')
        ax.set_title('Embedding Space Isotropy')
        ax.set_xticks(range(len(df_plot)))
        ax.set_xticklabels(df_plot['experiment_name'], rotation=45, ha='right')
    
    # 4. 梯度流稳定性
    ax = axes[0, 3]
    if 'avg_vanishing_ratio' in df.columns and not df['avg_vanishing_ratio'].isna().all():
        df_plot = df.dropna(subset=['avg_vanishing_ratio'])
        bars = ax.bar(range(len(df_plot)), df_plot['avg_vanishing_ratio'])
        ax.set_xlabel('Experiment')
        ax.set_ylabel('Vanishing Gradient Ratio')
        ax.set_title('Gradient Flow Stability')
        ax.set_xticks(range(len(df_plot)))
        ax.set_xticklabels(df_plot['experiment_name'], rotation=45, ha='right')
    
    # 5. 学习率 vs 性能散点图
    ax = axes[1, 0]
    if 'learning_rate' in df.columns and 'denoising_mse_0.5' in df.columns:
        df_plot = df.dropna(subset=['learning_rate', 'denoising_mse_0.5'])
        if len(df_plot) > 0:
            scatter = ax.scatter(df_plot['learning_rate'], df_plot['denoising_mse_0.5'],
                               c=range(len(df_plot)), cmap='viridis')
            ax.set_xlabel('Learning Rate')
            ax.set_ylabel('Denoising MSE')
            ax.set_title('Learning Rate vs Performance')
            
            # 添加实验名称标注
            for i, name in enumerate(df_plot['experiment_name']):
                ax.annotate(name[:10], (df_plot.iloc[i]['learning_rate'], 
                                       df_plot.iloc[i]['denoising_mse_0.5']),
                           fontsize=8, alpha=0.7)
    
    # 6. 批次大小 vs 性能
    ax = axes[1, 1]
    if 'batch_size' in df.columns and 'denoising_mse_0.5' in df.columns:
        df_plot = df.dropna(subset=['batch_size', 'denoising_mse_0.5'])
        if len(df_plot) > 0:
            scatter = ax.scatter(df_plot['batch_size'], df_plot['denoising_mse_0.5'],
                               c=range(len(df_plot)), cmap='viridis')
            ax.set_xlabel('Batch Size')
            ax.set_ylabel('Denoising MSE')
            ax.set_title('Batch Size vs Performance')
            
            for i, name in enumerate(df_plot['experiment_name']):
                ax.annotate(name[:10], (df_plot.iloc[i]['batch_size'], 
                                       df_plot.iloc[i]['denoising_mse_0.5']),
                           fontsize=8, alpha=0.7)
    
    # 7. 结构特征影响
    ax = axes[1, 2]
    if 'structure_improvement' in df.columns and not df['structure_improvement'].isna().all():
        df_plot = df.dropna(subset=['structure_improvement'])
        bars = ax.bar(range(len(df_plot)), df_plot['structure_improvement'])
        ax.set_xlabel('Experiment')
        ax.set_ylabel('Structure Improvement')
        ax.set_title('Structure Feature Impact')
        ax.set_xticks(range(len(df_plot)))
        ax.set_xticklabels(df_plot['experiment_name'], rotation=45, ha='right')
        ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    
    # 8. 生成质量指标
    ax = axes[1, 3]
    gen_cols = ['uniqueness', 'aa_diversity']
    available_gen_cols = [col for col in gen_cols if col in df.columns and not df[col].isna().all()]
    if available_gen_cols:
        df_gen = df.dropna(subset=available_gen_cols)
        x = np.arange(len(df_gen))
        width = 0.35
        
        for i, col in enumerate(available_gen_cols):
            ax.bar(x + i*width, df_gen[col], width, label=col.replace('_', ' ').title())
        
        ax.set_xlabel('Experiment')
        ax.set_ylabel('Score')
        ax.set_title('Generation Quality')
        ax.set_xticks(x + width/2)
        ax.set_xticklabels(df_gen['experiment_name'], rotation=45, ha='right')
        ax.legend()
    
    # 9. 综合性能雷达图 (选择3个最好的实验)
    ax = axes[2, 0]
    metrics_for_radar = ['denoising_mse_0.5', 'token_accuracy', 'isotropy', 'structure_improvement']
    available_radar = [col for col in metrics_for_radar if col in df.columns and not df[col].isna().all()]
    
    if len(available_radar) >= 3:
        # 选择前3个实验（按去噪性能）
        df_radar = df.dropna(subset=available_radar).head(3)
        
        # 标准化数据到0-1
        df_normalized = df_radar[available_radar].copy()
        for col in available_radar:
            if col == 'denoising_mse_0.5':  # MSE越小越好
                df_normalized[col] = 1 - (df_normalized[col] / df_normalized[col].max())
            else:  # 其他指标越大越好
                df_normalized[col] = df_normalized[col] / df_normalized[col].max()
        
        # 创建雷达图
        angles = np.linspace(0, 2 * np.pi, len(available_radar), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))
        
        for i, (idx, row) in enumerate(df_normalized.iterrows()):
            values = row.values.tolist()
            values += values[:1]  # 闭合多边形
            ax.plot(angles, values, 'o-', linewidth=2, label=df_radar.iloc[i]['experiment_name'])
            ax.fill(angles, values, alpha=0.25)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(available_radar)
        ax.set_ylim(0, 1)
        ax.set_title('Performance Radar Chart')
        ax.legend()
        ax.grid(True)
    
    # 10. 训练配置热图
    ax = axes[2, 1]
    config_cols = ['batch_size', 'learning_rate', 'gradient_accumulation']
    available_config = [col for col in config_cols if col in df.columns and not df[col].isna().all()]
    
    if available_config:
        df_config = df[['experiment_name'] + available_config].dropna()
        df_config_norm = df_config.copy()
        
        # 标准化配置参数
        for col in available_config:
            df_config_norm[col] = (df_config[col] - df_config[col].min()) / (df_config[col].max() - df_config[col].min())
        
        # 创建热图数据
        heatmap_data = df_config_norm[available_config].T
        heatmap_data.columns = df_config['experiment_name']
        
        sns.heatmap(heatmap_data, annot=True, cmap='viridis', ax=ax)
        ax.set_title('Training Configuration Heatmap')
        ax.set_xlabel('Experiments')
        ax.set_ylabel('Parameters (Normalized)')
    
    # 11-12. 保留空白或添加其他图表
    axes[2, 2].axis('off')
    axes[2, 3].axis('off')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图表
    fig_path = output_dir / f"comparison_plots_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Comparison plots saved to {fig_path}")


def generate_ranking_report(df: pd.DataFrame, output_dir: Path):
    """生成排名报告"""
    
    # 定义关键指标及其权重
    key_metrics = {
        'denoising_mse_0.5': {'weight': 0.3, 'lower_better': True},
        'token_accuracy': {'weight': 0.2, 'lower_better': False},
        'isotropy': {'weight': 0.15, 'lower_better': False},
        'structure_improvement': {'weight': 0.15, 'lower_better': False},
        'avg_vanishing_ratio': {'weight': 0.1, 'lower_better': True},
        'robustness_0.1': {'weight': 0.1, 'lower_better': True}
    }
    
    # 计算综合得分
    df_rank = df.copy()
    df_rank['composite_score'] = 0
    
    for metric, config in key_metrics.items():
        if metric in df.columns and not df[metric].isna().all():
            # 标准化指标到0-1
            values = df[metric].dropna()
            if len(values) > 0:
                if config['lower_better']:
                    normalized = 1 - (df[metric] - values.min()) / (values.max() - values.min())
                else:
                    normalized = (df[metric] - values.min()) / (values.max() - values.min())
                
                # 填充NaN值为0
                normalized = normalized.fillna(0)
                
                # 加权累加
                df_rank['composite_score'] += normalized * config['weight']
    
    # 按综合得分排序
    df_rank = df_rank.sort_values('composite_score', ascending=False)
    
    # 生成排名报告
    report_lines = []
    report_lines.append("# Stage 1 实验排名报告")
    report_lines.append(f"\n生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    report_lines.append("## 综合排名\n")
    for i, (idx, row) in enumerate(df_rank.iterrows(), 1):
        if not pd.isna(row['composite_score']):
            report_lines.append(f"{i}. **{row['experiment_name']}** - 得分: {row['composite_score']:.4f}")
            
            # 添加关键配置信息
            config_info = []
            if not pd.isna(row.get('batch_size')):
                config_info.append(f"batch_size={int(row['batch_size'])}")
            if not pd.isna(row.get('learning_rate')):
                config_info.append(f"lr={row['learning_rate']:.1e}")
            if not pd.isna(row.get('gradient_accumulation')):
                config_info.append(f"grad_acc={int(row['gradient_accumulation'])}")
            
            if config_info:
                report_lines.append(f"   配置: {', '.join(config_info)}")
            
            report_lines.append("")
    
    # 分类别排名
    report_lines.append("## 分类别排名\n")
    
    for metric, config in key_metrics.items():
        if metric in df.columns and not df[metric].isna().all():
            report_lines.append(f"### {metric.replace('_', ' ').title()}\n")
            
            df_metric = df.dropna(subset=[metric])
            df_metric = df_metric.sort_values(metric, ascending=config['lower_better'])
            
            for i, (idx, row) in enumerate(df_metric.iterrows(), 1):
                report_lines.append(f"{i}. {row['experiment_name']}: {row[metric]:.4f}")
            
            report_lines.append("")
    
    # 保存报告
    report_path = output_dir / f"ranking_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"Ranking report saved to {report_path}")
    
    return df_rank


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Batch evaluate Stage 1 experiments')
    parser.add_argument('--experiments-dir', type=str, default='./outputs', 
                       help='Directory containing experiment outputs')
    parser.add_argument('--output', type=str, default='./batch_evaluation_results', 
                       help='Output directory for comparison results')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--skip-evaluation', action='store_true', 
                       help='Skip evaluation and only generate comparison from existing results')
    
    args = parser.parse_args()
    
    # 发现实验
    print("Discovering completed experiments...")
    experiments = find_experiments(args.experiments_dir)
    
    if not experiments:
        print("No completed experiments found!")
        return
    
    print(f"Found {len(experiments)} experiments:")
    for exp in experiments:
        print(f"  - {exp['name']}")
    
    # 运行评估
    all_results = []
    
    if not args.skip_evaluation:
        print("\nRunning evaluations...")
        for experiment in experiments:
            result = run_single_evaluation(experiment, args.output)
            all_results.append(result)
    else:
        print("\nLoading existing evaluation results...")
        # 从现有结果文件加载
        output_base = Path(args.output)
        for experiment in experiments:
            exp_dir = output_base / experiment['name']
            if exp_dir.exists():
                # 查找最新的结果文件
                result_files = list(exp_dir.glob("evaluation_*.json"))
                if result_files:
                    latest_file = max(result_files, key=lambda x: x.stat().st_mtime)
                    with open(latest_file, 'r') as f:
                        result = json.load(f)
                    result['experiment_info'] = experiment
                    result['evaluation_success'] = True
                    all_results.append(result)
    
    # 创建对比报告
    print("\nGenerating comparison report...")
    df = create_comparison_report(all_results, args.output)
    
    print(f"\nBatch evaluation completed! Results saved to {args.output}")
    print(f"Evaluated {len([r for r in all_results if r.get('evaluation_success', False)])} experiments successfully.")


if __name__ == "__main__":
    main()