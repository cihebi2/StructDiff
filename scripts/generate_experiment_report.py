#!/usr/bin/env python3
"""
实验报告生成器
自动扫描所有实验输出并生成标准化报告
"""

import os
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import pandas as pd

class ExperimentReporter:
    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = Path(output_dir)
        self.experiments = []
        
    def scan_experiments(self):
        """扫描所有实验目录"""
        for exp_dir in self.output_dir.iterdir():
            if exp_dir.is_dir():
                exp_info = self._parse_experiment(exp_dir)
                if exp_info:
                    self.experiments.append(exp_info)
                    
    def _parse_experiment(self, exp_dir: Path) -> Optional[Dict]:
        """解析单个实验信息"""
        info = {
            'name': exp_dir.name,
            'path': str(exp_dir),
            'stage1': {},
            'stage2': {},
            'files': {}
        }
        
        # 读取训练摘要
        summary_file = exp_dir / 'training_summary.json'
        if summary_file.exists():
            with open(summary_file) as f:
                summary = json.load(f)
                info['stage1'] = summary.get('stage1', {})
                info['stage2'] = summary.get('stage2', {})
        
        # 检查关键文件
        info['files']['summary'] = summary_file.exists()
        info['files']['log'] = (exp_dir / 'training.log').exists()
        info['files']['checkpoint'] = any(exp_dir.glob('checkpoints/*.pth'))
        
        # 获取最新修改时间
        if (exp_dir / 'training.log').exists():
            info['last_modified'] = datetime.fromtimestamp(
                (exp_dir / 'training.log').stat().st_mtime
            ).strftime('%Y-%m-%d %H:%M')
        
        # 解析评估结果
        eval_files = list(exp_dir.glob('evaluation*.json'))
        if eval_files:
            info['evaluations'] = []
            for eval_file in eval_files:
                with open(eval_file) as f:
                    eval_data = json.load(f)
                    info['evaluations'].append({
                        'file': eval_file.name,
                        'metrics': eval_data.get('metrics', {})
                    })
                    
        return info if (info['stage1'] or info['stage2']) else None
    
    def generate_markdown_report(self) -> str:
        """生成Markdown格式报告"""
        report = []
        report.append("# 🔬 实验报告")
        report.append(f"\n**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"**实验总数**: {len(self.experiments)}\n")
        
        # Stage 1实验
        stage1_exps = [e for e in self.experiments if e['stage1'].get('final_loss')]
        if stage1_exps:
            report.append("## Stage 1 实验")
            report.append("\n| 实验名称 | 最终Loss | 轮次 | 最后更新 |")
            report.append("|---------|----------|------|----------|")
            
            stage1_exps.sort(key=lambda x: x['stage1'].get('final_loss', float('inf')))
            for exp in stage1_exps:
                report.append(
                    f"| {exp['name']} | "
                    f"{exp['stage1'].get('final_loss', 'N/A'):.4f} | "
                    f"{exp['stage1'].get('total_epochs', 0)} | "
                    f"{exp.get('last_modified', 'N/A')} |"
                )
        
        # Stage 2实验
        stage2_exps = [e for e in self.experiments if e['stage2'].get('final_loss')]
        if stage2_exps:
            report.append("\n## Stage 2 实验")
            report.append("\n| 实验名称 | 最终Loss | 轮次 | 最后更新 |")
            report.append("|---------|----------|------|----------|")
            
            stage2_exps.sort(key=lambda x: x['stage2'].get('final_loss', float('inf')))
            for exp in stage2_exps:
                report.append(
                    f"| {exp['name']} | "
                    f"{exp['stage2'].get('final_loss', 'N/A'):.4f} | "
                    f"{exp['stage2'].get('total_epochs', 0)} | "
                    f"{exp.get('last_modified', 'N/A')} |"
                )
        
        # 文件完整性
        report.append("\n## 文件完整性检查")
        report.append("\n| 实验名称 | 摘要 | 日志 | 检查点 |")
        report.append("|---------|------|------|--------|")
        
        for exp in self.experiments:
            report.append(
                f"| {exp['name']} | "
                f"{'✅' if exp['files']['summary'] else '❌'} | "
                f"{'✅' if exp['files']['log'] else '❌'} | "
                f"{'✅' if exp['files']['checkpoint'] else '❌'} |"
            )
        
        return '\n'.join(report)
    
    def generate_json_report(self) -> Dict:
        """生成JSON格式报告"""
        return {
            'generated_at': datetime.now().isoformat(),
            'total_experiments': len(self.experiments),
            'experiments': self.experiments
        }
    
    def save_report(self, output_file: str, format: str = 'markdown'):
        """保存报告到文件"""
        if format == 'markdown':
            content = self.generate_markdown_report()
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(content)
        elif format == 'json':
            content = self.generate_json_report()
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(content, f, indent=2, ensure_ascii=False)
        
        print(f"✅ 报告已生成: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='生成实验报告')
    parser.add_argument('--output-dir', default='outputs', help='实验输出目录')
    parser.add_argument('--report-file', default='experiment_report.md', help='报告输出文件')
    parser.add_argument('--format', choices=['markdown', 'json'], default='markdown', help='报告格式')
    
    args = parser.parse_args()
    
    # 生成报告
    reporter = ExperimentReporter(args.output_dir)
    reporter.scan_experiments()
    
    print(f"📊 扫描到 {len(reporter.experiments)} 个实验")
    
    # 保存报告
    reporter.save_report(args.report_file, args.format)
    
    # 同时生成两种格式
    if args.format == 'markdown':
        json_file = args.report_file.replace('.md', '.json')
        reporter.save_report(json_file, 'json')

if __name__ == "__main__":
    main()