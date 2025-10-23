#!/usr/bin/env python3
"""
Monitor script for systematic v2 training experiments
Tracks progress, extracts metrics, and generates real-time reports
"""

import os
import json
import time
import glob
from datetime import datetime
from pathlib import Path
import subprocess
import re

class SystematicTrainingMonitor:
    def __init__(self):
        self.experiments = [
            "exp_01_lr_1.5e-4",
            "exp_02_lr_2.5e-4",
            "exp_03_lr_3.5e-4",
            "exp_04_batch_48",
            "exp_05_batch_80",
            "exp_06_batch_112",
            "exp_07_sgd_momentum",
            "exp_08_adamw_amsgrad",
            "exp_09_radam",
            "exp_10_dropout_0.05",
            "exp_11_dropout_0.2",
            "exp_12_warmup_restarts"
        ]
        
        self.base_dir = Path("/home/qlyu/sequence/StructDiff-7.0.0")
        self.outputs_dir = self.base_dir / "outputs" / "systematic_v2"
        self.logs_dir = self.base_dir / "logs" / "systematic_v2"
        self.summary_file = self.base_dir / "docs" / "systematic_v2_monitor.md"
        
    def check_gpu_status(self):
        """Check GPU 5 utilization"""
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total", 
                 "--format=csv,noheader,nounits", "-i", "5"],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                parts = result.stdout.strip().split(", ")
                return {
                    "gpu_util": f"{parts[2]}%",
                    "memory_used": f"{parts[3]}MB",
                    "memory_total": f"{parts[4]}MB"
                }
        except:
            pass
        return {"gpu_util": "N/A", "memory_used": "N/A", "memory_total": "N/A"}
    
    def get_current_experiment(self):
        """Determine which experiment is currently running"""
        try:
            # Check for running python processes
            result = subprocess.run(
                ["ps", "aux"], capture_output=True, text=True
            )
            for line in result.stdout.split('\n'):
                if "train_separated.py" in line and "systematic_v2" in line:
                    for exp in self.experiments:
                        if exp in line:
                            return exp
        except:
            pass
        return None
    
    def extract_training_metrics(self, exp_name):
        """Extract training metrics from log file"""
        log_pattern = str(self.logs_dir / f"{exp_name}_*.log")
        log_files = glob.glob(log_pattern)
        
        if not log_files:
            return None
        
        latest_log = max(log_files, key=os.path.getctime)
        
        metrics = {
            "current_epoch": 0,
            "total_epochs": 100,
            "current_loss": None,
            "best_loss": None,
            "status": "pending"
        }
        
        try:
            with open(latest_log, 'r') as f:
                lines = f.readlines()
                
            # Extract current epoch and loss
            for line in reversed(lines[-100:]):
                # Look for epoch info
                epoch_match = re.search(r'Epoch (\d+)/(\d+)', line)
                if epoch_match:
                    metrics["current_epoch"] = int(epoch_match.group(1))
                    metrics["total_epochs"] = int(epoch_match.group(2))
                
                # Look for loss info
                loss_match = re.search(r'Loss[:\s]+([0-9.]+)', line)
                if loss_match:
                    metrics["current_loss"] = float(loss_match.group(1))
                
                # Check if completed
                if "训练完成" in line or "completed" in line.lower():
                    metrics["status"] = "completed"
                    break
            
            # If epochs > 0, mark as running
            if metrics["current_epoch"] > 0 and metrics["status"] == "pending":
                metrics["status"] = "running"
                
        except Exception as e:
            print(f"Error reading log for {exp_name}: {e}")
        
        return metrics
    
    def generate_report(self):
        """Generate monitoring report"""
        report = []
        report.append("# Systematic V2 Training Monitor")
        report.append(f"更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # GPU Status
        gpu_status = self.check_gpu_status()
        report.append("## GPU 5 状态")
        report.append(f"- 利用率: {gpu_status['gpu_util']}")
        report.append(f"- 内存: {gpu_status['memory_used']}/{gpu_status['memory_total']}")
        report.append("")
        
        # Current experiment
        current_exp = self.get_current_experiment()
        if current_exp:
            report.append(f"## 当前运行: {current_exp}")
        report.append("")
        
        # Experiments status table
        report.append("## 实验进度")
        report.append("| 实验 | 状态 | 当前轮次 | 当前损失 | 进度 |")
        report.append("|------|------|----------|----------|-------|")
        
        completed_count = 0
        for i, exp in enumerate(self.experiments, 1):
            metrics = self.extract_training_metrics(exp)
            
            if metrics:
                if metrics["status"] == "completed":
                    status = "✅ 完成"
                    completed_count += 1
                elif metrics["status"] == "running":
                    status = "🔄 运行中"
                else:
                    status = "⏸️ 等待"
                
                progress = f"{metrics['current_epoch']}/{metrics['total_epochs']}"
                progress_pct = (metrics['current_epoch'] / metrics['total_epochs'] * 100) if metrics['total_epochs'] > 0 else 0
                loss_str = f"{metrics['current_loss']:.4f}" if metrics['current_loss'] else "N/A"
                
                report.append(f"| {i:02d}_{exp} | {status} | {progress} | {loss_str} | {progress_pct:.1f}% |")
            else:
                report.append(f"| {i:02d}_{exp} | ⏸️ 等待 | 0/100 | N/A | 0% |")
        
        report.append("")
        report.append(f"## 总进度: {completed_count}/12 实验完成")
        
        # Save report
        with open(self.summary_file, 'w') as f:
            f.write('\n'.join(report))
        
        return '\n'.join(report)
    
    def monitor_loop(self, interval=60):
        """Main monitoring loop"""
        print("Starting Systematic V2 Training Monitor")
        print(f"Monitoring interval: {interval} seconds")
        print(f"Report file: {self.summary_file}")
        print("-" * 50)
        
        while True:
            try:
                report = self.generate_report()
                os.system('clear')  # Clear screen
                print(report)
                
                # Check if all experiments completed
                completed = sum(1 for exp in self.experiments 
                              if self.extract_training_metrics(exp) and 
                              self.extract_training_metrics(exp).get("status") == "completed")
                
                if completed >= 12:
                    print("\n✅ All experiments completed!")
                    break
                
                time.sleep(interval)
                
            except KeyboardInterrupt:
                print("\nMonitoring stopped by user")
                break
            except Exception as e:
                print(f"Error in monitoring loop: {e}")
                time.sleep(interval)

if __name__ == "__main__":
    monitor = SystematicTrainingMonitor()
    monitor.monitor_loop(interval=30)  # Update every 30 seconds