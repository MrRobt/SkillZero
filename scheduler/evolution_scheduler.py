#!/usr/bin/env python3
"""
SkillZero 自迭代进化调度器

管理多轮迭代的触发条件、课程配置、成本控制和退化检测。
"""

import json
import os
import time
from datetime import datetime
from typing import Dict, Optional, Tuple


class EvolutionScheduler:
    """自迭代进化调度器"""
    
    def __init__(self, 
                 state_file: str = None,
                 monthly_budget_hours: float = 40.0):
        """
        Args:
            state_file: 状态持久化文件路径
            monthly_budget_hours: 月度GPU预算 (小时)
        """
        if state_file is None:
            state_file = os.path.join(
                os.path.dirname(__file__), '..', 'evolution_state.json'
            )
        self.state_file = os.path.abspath(state_file)
        self.monthly_budget_hours = monthly_budget_hours
        self.state = self._load_state()
    
    def _load_state(self) -> dict:
        if os.path.exists(self.state_file):
            with open(self.state_file, encoding='utf-8') as f:
                return json.load(f)
        return {
            'current_iteration': 0,
            'iterations': [],
            'total_hours_used': 0.0,
            'best_success_rate': 0.0,
            'best_checkpoint': None,
            'baseline_metrics': {},
            'last_run': None,
        }
    
    def _save_state(self):
        self.state['last_run'] = datetime.now().isoformat()
        with open(self.state_file, 'w', encoding='utf-8') as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False, default=str)
    
    # =================== 迭代决策 ===================
    
    def should_start_new_iteration(self) -> Tuple[bool, str]:
        """判断是否应该启动新一轮迭代
        
        Returns:
            (should_start, reason)
        """
        iters = self.state['iterations']
        
        # 1. 上一轮未完成
        if iters and iters[-1].get('status') not in ('completed', 'failed'):
            return False, f"上一轮(iter#{iters[-1]['id']})尚未完成"
        
        # 2. 月度预算
        if self.state['total_hours_used'] >= self.monthly_budget_hours:
            return False, (
                f"月度预算已用完 "
                f"({self.state['total_hours_used']:.1f}/{self.monthly_budget_hours:.1f}h)"
            )
        
        # 3. 收敛检测
        if len(iters) >= 2:
            recent_rates = [
                i['success_rate'] for i in iters[-2:] 
                if 'success_rate' in i
            ]
            if len(recent_rates) == 2:
                improvement = recent_rates[1] - recent_rates[0]
                if abs(improvement) < 0.02:
                    return False, (
                        f"最近两轮提升<2% "
                        f"({recent_rates[0]:.1%}→{recent_rates[1]:.1%})，已收敛"
                    )
        
        # 4. 最大迭代次数
        if len(iters) >= 10:
            return False, "已达最大迭代次数(10轮)"
        
        return True, "可以启动新迭代"
    
    def get_iteration_config(self, iteration_id: int) -> dict:
        """根据迭代轮次返回训练配置
        
        策略:
        - Iter 1: 冷启动，完整课程[6,3,0]，180步
        - Iter 2: 技能发现，沿用[6,3,0]，120步
        - Iter 3: 环境扩展，简化课程[4,2,0]，100步
        - Iter N: 增量迭代，极简课程[2,0]，80步
        """
        configs = {
            1: {
                'total_steps': 180,
                'max_set_schedule': [6, 3, 0],
                'test_freq': 20,
                'skill_source': 'predefined',
                'model_path': 'Qwen/Qwen2.5-3B-Instruct',
                'train_data_size': 16,
                'val_data_size': 128,
                'lr': 1e-6,
                'description': '冷启动: 全技能课程学习',
            },
            2: {
                'total_steps': 120,
                'max_set_schedule': [6, 3, 0],
                'test_freq': 15,
                'skill_source': 'discovered',
                'model_path': self.state.get('best_checkpoint') or 'Qwen/Qwen2.5-3B-Instruct',
                'train_data_size': 16,
                'val_data_size': 64,
                'lr': 5e-7,
                'description': '技能发现: 新提炼技能+已内化技能',
            },
            3: {
                'total_steps': 100,
                'max_set_schedule': [4, 2, 0],
                'test_freq': 12,
                'skill_source': 'combined',
                'model_path': self.state.get('best_checkpoint'),
                'train_data_size': 16,
                'val_data_size': 64,
                'lr': 5e-7,
                'description': '环境扩展: 简化课程',
            },
        }
        
        default = {
            'total_steps': 80,
            'max_set_schedule': [2, 0],
            'test_freq': 10,
            'skill_source': 'incremental',
            'model_path': self.state.get('best_checkpoint'),
            'train_data_size': 16,
            'val_data_size': 64,
            'lr': 3e-7,
            'description': '增量迭代: 极简课程',
        }
        
        return configs.get(iteration_id, default)
    
    # =================== 结果记录 ===================
    
    def record_iteration_result(self, iteration_id: int, result: dict):
        """记录迭代结果"""
        result['id'] = iteration_id
        result['timestamp'] = datetime.now().isoformat()
        self.state['iterations'].append(result)
        self.state['current_iteration'] = iteration_id
        
        # 更新最佳结果
        sr = result.get('success_rate', 0)
        if sr > self.state['best_success_rate']:
            self.state['best_success_rate'] = sr
            self.state['best_checkpoint'] = result.get('checkpoint_path')
        
        # 更新基线指标
        if 'task_success_rates' in result:
            self.state['baseline_metrics'] = result['task_success_rates']
        
        # 更新GPU使用
        self.state['total_hours_used'] += result.get('hours_used', 0)
        
        self._save_state()
    
    # =================== 退化检测 ===================
    
    def check_degradation(self, current_success_rates: Dict[str, float],
                          threshold: float = 0.10) -> dict:
        """检查技能退化
        
        Args:
            current_success_rates: 当前各任务成功率
            threshold: 退化告警阈值
        
        Returns:
            {
                'has_degradation': bool,
                'degradations': {task: {'baseline': x, 'current': y, 'delta': z}},
                'needs_rollback': bool,
            }
        """
        baseline = self.state.get('baseline_metrics', {})
        if not baseline:
            return {'has_degradation': False, 'degradations': {}, 'needs_rollback': False}
        
        degradations = {}
        needs_rollback = False
        
        for task, baseline_rate in baseline.items():
            current_rate = current_success_rates.get(task, 0.0)
            delta = current_rate - baseline_rate
            if delta < -threshold:
                degradations[task] = {
                    'baseline': baseline_rate,
                    'current': current_rate,
                    'delta': delta,
                }
                if delta < -0.20:  # 严重退化
                    needs_rollback = True
        
        return {
            'has_degradation': len(degradations) > 0,
            'degradations': degradations,
            'needs_rollback': needs_rollback,
        }
    
    # =================== 报告 ===================
    
    def generate_report(self) -> str:
        """生成进化状态报告"""
        lines = [
            "=" * 60,
            "SkillZero 自迭代进化状态报告",
            f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 60,
            "",
            f"当前迭代轮次: {self.state['current_iteration']}",
            f"最佳成功率: {self.state['best_success_rate']:.1%}",
            f"最佳检查点: {self.state.get('best_checkpoint', 'N/A')}",
            f"GPU使用: {self.state['total_hours_used']:.1f}/{self.monthly_budget_hours:.1f}h",
            "",
        ]
        
        if self.state['iterations']:
            lines.append("迭代历史:")
            for it in self.state['iterations']:
                status = it.get('status', 'unknown')
                sr = it.get('success_rate', 0)
                hours = it.get('hours_used', 0)
                desc = it.get('description', '')
                lines.append(
                    f"  Iter#{it['id']}: SR={sr:.1%}, "
                    f"Time={hours:.1f}h, Status={status}"
                    + (f" ({desc})" if desc else "")
                )
        else:
            lines.append("尚无迭代历史")
        
        # 下一步建议
        should, reason = self.should_start_new_iteration()
        lines.append("")
        lines.append(f"下一步: {'启动新迭代' if should else '暂停'} ({reason})")
        
        return "\n".join(lines)


# =================== CLI ===================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='SkillZero自迭代调度器')
    parser.add_argument('--state-file', default=None, help='状态文件路径')
    parser.add_argument('--budget', type=float, default=40.0, help='月度GPU预算(小时)')
    sub = parser.add_subparsers(dest='command')
    
    sub.add_parser('report', help='查看进化状态报告')
    sub.add_parser('check', help='检查是否应启动新迭代')
    
    args = parser.parse_args()
    scheduler = EvolutionScheduler(
        state_file=args.state_file,
        monthly_budget_hours=args.budget,
    )
    
    if args.command == 'report':
        print(scheduler.generate_report())
    elif args.command == 'check':
        should, reason = scheduler.should_start_new_iteration()
        print(f"启动新迭代: {'是' if should else '否'}")
        print(f"原因: {reason}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
