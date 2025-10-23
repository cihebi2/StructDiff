#!/usr/bin/env python3
"""
生成系统化的实验配置文件
创建12个并行实验（6 GPU × 2 tasks）进行全面的参数对比
"""

import yaml
import os
from pathlib import Path
from typing import Dict, List, Any
import itertools
from datetime import datetime


class ExperimentConfigGenerator:
    """实验配置生成器"""
    
    def __init__(self):
        self.base_config = self._load_base_config()
        
        # 定义实验参数网格
        self.experiment_grid = {
            'learning_rate': [1e-4, 2e-4, 5e-4, 1e-3],
            'batch_size': [16, 24, 32, 48],
            'noise_schedule': ['sqrt', 'linear'],
            'gradient_accumulation_steps': [1, 2, 4],
            'optimizer_type': ['AdamW', 'Adam'],
            'warmup_strategy': ['linear', 'cosine'],
            'use_amp': [True, False],
            'ema_decay': [0.999, 0.9999],
            'dropout': [0.1, 0.15, 0.2]
        }
        
        # GPU分配策略
        self.gpu_allocation = {
            0: [0, 1],    # GPU 0 和 1
            1: [2, 3],    # GPU 2 和 3  
            2: [4, 5],    # GPU 4 和 5
            3: [0, 2],    # 交叉分配
            4: [1, 3],    # 交叉分配
            5: [4, 5]     # 重复使用高性能GPU
        }
    
    def _load_base_config(self) -> Dict:
        """加载基础配置模板"""
        base_config_path = "configs/separated_training_production.yaml"
        
        if os.path.exists(base_config_path):
            with open(base_config_path, 'r') as f:
                return yaml.safe_load(f)
        else:
            # 如果基础配置不存在，创建默认配置
            return self._create_default_config()
    
    def _create_default_config(self) -> Dict:
        """创建默认配置"""
        return {
            'experiment': {
                'name': 'structdiff_stage1_baseline',
                'description': 'Stage 1 baseline training',
                'seed': 1000
            },
            'model': {
                'type': 'StructDiff',
                'sequence_encoder': {
                    'pretrained_model': 'facebook/esm2_t6_8M_UR50D',
                    'freeze_encoder': True,
                    'use_lora': False
                },
                'structure_encoder': {
                    'type': 'multi_scale',
                    'hidden_dim': 256,
                    'use_esmfold': False,
                    'use_cache': True,
                    'cache_dir': './structure_cache_gpu45'
                },
                'denoiser': {
                    'hidden_dim': 320,
                    'num_layers': 8,
                    'num_heads': 8,
                    'dropout': 0.1,
                    'use_cross_attention': True
                },
                'sequence_decoder': {
                    'hidden_dim': 320,
                    'num_layers': 4,
                    'vocab_size': 33,
                    'dropout': 0.1
                }
            },
            'diffusion': {
                'num_timesteps': 1000,
                'noise_schedule': 'sqrt',
                'beta_start': 0.0001,
                'beta_end': 0.02,
                'sampling_method': 'ddpm',
                'ddim_steps': 50
            },
            'separated_training': {
                'stage1': {
                    'epochs': 200,
                    'batch_size': 32,
                    'learning_rate': 1e-4,
                    'warmup_steps': 500,
                    'gradient_clip': 1.0,
                    'optimizer': {
                        'type': 'AdamW',
                        'weight_decay': 0.01,
                        'betas': [0.9, 0.999],
                        'eps': 1e-8
                    },
                    'scheduler': {
                        'type': 'cosine',
                        'eta_min': 1e-6
                    }
                }
            },
            'data': {
                'data_dir': './data/processed',
                'train_file': 'train.csv',
                'val_file': 'val.csv',
                'test_file': 'test.csv',
                'max_length': 50,
                'min_length': 5,
                'num_workers': 0,
                'pin_memory': True,
                'use_predicted_structures': True,
                'structure_cache_dir': './structure_cache_gpu45'
            },
            'training_enhancements': {
                'use_amp': True,
                'amp_dtype': 'float16',
                'use_ema': True,
                'ema_decay': 0.9999,
                'ema_update_every': 10,
                'gradient_accumulation_steps': 2,
                'save_every': 500,
                'validate_every': 500,
                'log_every': 100,
                'max_checkpoints': 5
            }
        }
    
    def generate_systematic_experiments(self, num_experiments: int = 12) -> List[Dict]:
        """
        生成系统化的实验配置
        
        Args:
            num_experiments: 实验数量
            
        Returns:
            配置字典列表
        """
        experiments = []
        
        # 设计实验策略：平衡探索不同参数组合
        strategies = [
            # 学习率探索实验
            {'focus': 'learning_rate', 'params': {
                'learning_rate': [5e-5, 1e-4, 2e-4, 5e-4],
                'batch_size': [32],
                'gradient_accumulation_steps': [2]
            }},
            
            # 批次大小探索实验  
            {'focus': 'batch_size', 'params': {
                'learning_rate': [1e-4],
                'batch_size': [16, 24, 32, 48],
                'gradient_accumulation_steps': [1, 2]
            }},
            
            # 优化策略探索实验
            {'focus': 'optimization', 'params': {
                'learning_rate': [1e-4, 2e-4],
                'optimizer_type': ['AdamW', 'Adam'],
                'warmup_strategy': ['linear', 'cosine'],
                'use_amp': [True, False]
            }},
            
            # 噪声调度探索实验
            {'focus': 'noise_schedule', 'params': {
                'noise_schedule': ['sqrt', 'linear'],
                'learning_rate': [1e-4, 2e-4],
                'batch_size': [24, 32]
            }}
        ]
        
        exp_count = 0
        
        for strategy in strategies:
            if exp_count >= num_experiments:
                break
            
            # 生成该策略下的参数组合
            param_keys = list(strategy['params'].keys())
            param_values = [strategy['params'][key] for key in param_keys]
            
            # 生成所有组合
            combinations = list(itertools.product(*param_values))
            
            # 限制每个策略的实验数量
            max_per_strategy = min(4, num_experiments - exp_count)
            selected_combinations = combinations[:max_per_strategy]
            
            for i, combination in enumerate(selected_combinations):
                if exp_count >= num_experiments:
                    break
                
                # 创建实验配置
                config = self._create_experiment_config(
                    strategy['focus'], 
                    dict(zip(param_keys, combination)),
                    exp_count
                )
                
                experiments.append(config)
                exp_count += 1
        
        return experiments
    
    def _create_experiment_config(self, focus: str, params: Dict, exp_id: int) -> Dict:
        """
        创建单个实验配置
        
        Args:
            focus: 实验重点
            params: 参数字典
            exp_id: 实验ID
            
        Returns:
            完整的配置字典
        """
        config = self._deep_copy_dict(self.base_config)
        
        # 设置实验信息
        config['experiment']['name'] = f"stage1_systematic_{focus}_{exp_id:02d}"
        config['experiment']['description'] = f"Systematic Stage 1 experiment focusing on {focus}"
        config['experiment']['seed'] = 2000 + exp_id
        
        # 分配GPU
        gpu_pair = self.gpu_allocation[exp_id % len(self.gpu_allocation)]
        config['resources'] = {
            'device': f"cuda:{gpu_pair[0]}",
            'available_gpus': gpu_pair,
            'gpu_memory_fraction': 0.9,
            'allow_growth': True,
            'num_threads': 8
        }
        
        # 应用参数
        stage1_config = config['separated_training']['stage1']
        
        # 学习率
        if 'learning_rate' in params:
            stage1_config['learning_rate'] = params['learning_rate']
            # 调整相关参数
            if params['learning_rate'] >= 5e-4:
                stage1_config['warmup_steps'] = 300  # 高学习率需要更少warmup
                stage1_config['scheduler']['eta_min'] = params['learning_rate'] / 100
            else:
                stage1_config['warmup_steps'] = 500
                stage1_config['scheduler']['eta_min'] = 1e-6
        
        # 批次大小
        if 'batch_size' in params:
            stage1_config['batch_size'] = params['batch_size']
            # 根据批次大小调整学习率
            if params['batch_size'] >= 48:
                stage1_config['learning_rate'] = min(stage1_config['learning_rate'] * 1.2, 1e-3)
        
        # 梯度累积
        if 'gradient_accumulation_steps' in params:
            config['training_enhancements']['gradient_accumulation_steps'] = params['gradient_accumulation_steps']
        
        # 噪声调度
        if 'noise_schedule' in params:
            config['diffusion']['noise_schedule'] = params['noise_schedule']
        
        # 优化器类型
        if 'optimizer_type' in params:
            stage1_config['optimizer']['type'] = params['optimizer_type']
            if params['optimizer_type'] == 'Adam':
                stage1_config['optimizer']['betas'] = [0.9, 0.99]
        
        # Warmup策略
        if 'warmup_strategy' in params:
            stage1_config['scheduler']['type'] = params['warmup_strategy']
        
        # 混合精度
        if 'use_amp' in params:
            config['training_enhancements']['use_amp'] = params['use_amp']
            if not params['use_amp']:
                config['training_enhancements']['amp_dtype'] = 'float32'
        
        # EMA衰减
        if 'ema_decay' in params:
            config['training_enhancements']['ema_decay'] = params['ema_decay']
        
        # Dropout
        if 'dropout' in params:
            config['model']['denoiser']['dropout'] = params['dropout']
            config['model']['sequence_decoder']['dropout'] = params['dropout']
        
        # 设置输出目录
        config['output'] = {
            'base_dir': f"./outputs/{config['experiment']['name']}",
            'checkpoint_dir': f"./outputs/{config['experiment']['name']}/checkpoints",
            'log_dir': f"./outputs/{config['experiment']['name']}/logs",
            'results_dir': f"./outputs/{config['experiment']['name']}/results",
            'save_model_config': True,
            'save_training_stats': True,
            'save_generated_samples': True
        }
        
        # 启用评估
        config['evaluation'] = {
            'enabled': True,
            'metrics': [
                'pseudo_perplexity',
                'information_entropy', 
                'novelty_ratio',
                'structure_plausibility',
                'activity_prediction'
            ],
            'generation': {
                'num_samples': 100,
                'guidance_scale': 2.0,
                'temperature': 1.0,
                'use_length_control': True
            },
            'evaluate_every': 10
        }
        
        # 监控设置
        config['monitoring'] = {
            'tensorboard': {
                'enabled': True,
                'log_dir': f"./outputs/{config['experiment']['name']}/tensorboard"
            }
        }
        
        return config
    
    def _deep_copy_dict(self, d: Dict) -> Dict:
        """深拷贝字典"""
        import copy
        return copy.deepcopy(d)
    
    def save_configs(self, experiments: List[Dict], output_dir: str = "./configs/systematic"):
        """
        保存实验配置到文件
        
        Args:
            experiments: 实验配置列表
            output_dir: 输出目录
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        config_paths = []
        
        for i, config in enumerate(experiments):
            # 生成配置文件名
            filename = f"{config['experiment']['name']}.yaml"
            file_path = output_path / filename
            
            # 保存配置
            with open(file_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, indent=2, allow_unicode=True)
            
            config_paths.append(str(file_path))
            print(f"Saved config: {file_path}")
        
        # 生成实验清单
        self._generate_experiment_manifest(experiments, config_paths, output_path)
        
        return config_paths
    
    def _generate_experiment_manifest(self, experiments: List[Dict], config_paths: List[str], output_dir: Path):
        """生成实验清单"""
        manifest = {
            'generation_time': datetime.now().isoformat(),
            'total_experiments': len(experiments),
            'experiments': []
        }
        
        for i, (exp, config_path) in enumerate(zip(experiments, config_paths)):
            exp_info = {
                'id': i,
                'name': exp['experiment']['name'],
                'description': exp['experiment']['description'],
                'config_path': config_path,
                'gpu_assignment': exp.get('resources', {}).get('available_gpus', []),
                'key_parameters': {
                    'learning_rate': exp['separated_training']['stage1']['learning_rate'],
                    'batch_size': exp['separated_training']['stage1']['batch_size'],
                    'gradient_accumulation': exp['training_enhancements']['gradient_accumulation_steps'],
                    'noise_schedule': exp['diffusion']['noise_schedule'],
                    'optimizer': exp['separated_training']['stage1']['optimizer']['type'],
                    'use_amp': exp['training_enhancements']['use_amp']
                }
            }
            manifest['experiments'].append(exp_info)
        
        # 保存清单
        manifest_path = output_dir / "experiment_manifest.json"
        import json
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        print(f"Experiment manifest saved to: {manifest_path}")
        
        # 生成启动脚本
        self._generate_launch_scripts(experiments, output_dir)
    
    def _generate_launch_scripts(self, experiments: List[Dict], output_dir: Path):
        """生成启动脚本"""
        
        # 生成单独的启动脚本
        individual_scripts = []
        
        for exp in experiments:
            script_name = f"start_{exp['experiment']['name']}.sh"
            script_path = output_dir / script_name
            
            # GPU设置
            gpu_ids = exp.get('resources', {}).get('available_gpus', [0])
            gpu_str = ','.join(map(str, gpu_ids))
            
            script_content = f"""#!/bin/bash
# 启动脚本：{exp['experiment']['name']}
# 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

export CUDA_VISIBLE_DEVICES={gpu_str}
export PYTHONPATH="${{PYTHONPATH}}:$(pwd)"

echo "Starting experiment: {exp['experiment']['name']}"
echo "GPU assignment: {gpu_ids}"
echo "Config: {script_name.replace('.sh', '.yaml')}"

python scripts/train_separated.py \\
    --config {output_dir}/{exp['experiment']['name']}.yaml \\
    --gpu {gpu_ids[0]} \\
    --output-dir ./outputs/{exp['experiment']['name']} \\
    2>&1 | tee logs/{exp['experiment']['name']}.log

echo "Experiment completed: {exp['experiment']['name']}"
"""
            
            with open(script_path, 'w') as f:
                f.write(script_content)
            
            # 设置执行权限
            os.chmod(script_path, 0o755)
            individual_scripts.append(script_name)
        
        # 生成批量启动脚本
        batch_script_path = output_dir / "start_all_experiments.sh"
        batch_content = f"""#!/bin/bash
# 批量启动所有系统化实验
# 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

echo "Starting {len(experiments)} systematic experiments..."

# 创建日志目录
mkdir -p logs

# 并行启动所有实验
"""
        
        for script_name in individual_scripts:
            batch_content += f"bash {output_dir}/{script_name} &\n"
        
        batch_content += """
# 等待所有后台任务完成
wait

echo "All experiments completed!"

# 运行批量评估
python scripts/batch_evaluate_experiments.py \\
    --experiments-dir ./outputs \\
    --output ./systematic_evaluation_results

echo "Evaluation completed!"
"""
        
        with open(batch_script_path, 'w') as f:
            f.write(batch_content)
        
        os.chmod(batch_script_path, 0o755)
        
        print(f"Launch scripts generated in: {output_dir}")
        print(f"  - Individual scripts: {len(individual_scripts)}")
        print(f"  - Batch script: start_all_experiments.sh")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate systematic experiment configurations')
    parser.add_argument('--num-experiments', type=int, default=12,
                       help='Number of experiments to generate')
    parser.add_argument('--output-dir', type=str, default='./configs/systematic',
                       help='Output directory for configurations')
    parser.add_argument('--base-config', type=str, 
                       default='configs/separated_training_production.yaml',
                       help='Base configuration file')
    
    args = parser.parse_args()
    
    # 创建生成器
    generator = ExperimentConfigGenerator()
    
    # 生成实验配置
    print(f"Generating {args.num_experiments} systematic experiments...")
    experiments = generator.generate_systematic_experiments(args.num_experiments)
    
    # 保存配置
    config_paths = generator.save_configs(experiments, args.output_dir)
    
    print(f"\nGenerated {len(experiments)} experiment configurations:")
    for exp in experiments:
        params = exp['separated_training']['stage1']
        enhancements = exp['training_enhancements']
        print(f"  - {exp['experiment']['name']}: "
              f"lr={params['learning_rate']:.1e}, "
              f"bs={params['batch_size']}, "
              f"acc={enhancements['gradient_accumulation_steps']}, "
              f"gpu={exp.get('resources', {}).get('available_gpus', [])}")
    
    print(f"\nConfigurations saved to: {args.output_dir}")
    print("Use start_all_experiments.sh to launch all experiments")


if __name__ == "__main__":
    main()