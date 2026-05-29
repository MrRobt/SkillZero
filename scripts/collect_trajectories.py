#!/usr/bin/env python3
"""
SkillZero 自迭代进化 - 数据采集脚本
从 Hermes session DB 采集交互轨迹，转为 SkillZero parquet 格式
"""
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# 配置
OUTPUT_DIR = os.path.expanduser("~/data/verl-agent/hermes")
TRAIN_SIZE = 64
VAL_SIZE = 32

# Hermes技能映射 (任务类型 → 技能文件)
HERMES_SKILL_MAPPING = {
    "skill_files": {
        "general_skills": "general_skills.md",
        "coding": "coding.md",
        "debugging": "debugging.md",
        "deployment": "deployment.md",
        "code_review": "code_review.md",
    },
    "task_to_skill": {
        "coding": "coding",
        "code_review": "code_review",
        "debugging": "debugging",
        "deployment": "deployment",
        "refactoring": "coding",
        "testing": "coding",
    }
}


def classify_task(prompt_text: str) -> str:
    """根据prompt内容分类任务类型"""
    text = prompt_text.lower()
    if any(k in text for k in ['deploy', '部署', '发布', '上线', 'release']):
        return "deployment"
    if any(k in text for k in ['debug', 'fix', '修复', 'bug', '报错', '错误']):
        return "debugging"
    if any(k in text for k in ['review', '审查', '检查代码', 'code review']):
        return "code_review"
    if any(k in text for k in ['write', 'create', 'implement', '编写', '实现', '开发']):
        return "coding"
    # 默认
    return "coding"


def collect_from_session_db():
    """
    从 Hermes session DB 采集轨迹
    通过 hermes_tools.session_search 获取
    """
    try:
        from hermes_tools import session_search
    except ImportError:
        print("hermes_tools not available, using demo data")
        return generate_demo_data()
    
    # 查询最近一周的session
    sessions = session_search(limit=50)
    
    trajectories = []
    for session in sessions:
        messages = session.get('messages', [])
        if not messages:
            continue
        
        # 提取用户请求
        user_msg = ""
        for msg in messages:
            if msg.get('role') == 'user':
                user_msg = msg.get('content', '')
                break
        
        if not user_msg:
            continue
        
        # 分类任务
        task_type = classify_task(user_msg)
        
        # 判断成功/失败（简化: 有assistant响应=成功）
        success = any(m.get('role') == 'assistant' and m.get('content') for m in messages)
        
        trajectories.append({
            "data_source": "hermes-agent",
            "prompt": [{"role": "user", "content": user_msg}],
            "ability": "agent",
            "extra_info": {
                "split": "train",
                "index": len(trajectories),
                "skill_type": task_type,
                "reward": 1.0 if success else 0.0,
            }
        })
    
    return trajectories


def generate_demo_data():
    """生成演示数据（用于测试流水线）"""
    demo_tasks = [
        ("编写一个REST API端点处理用户注册", "coding"),
        ("修复数据库连接超时的问题", "debugging"),
        ("部署服务到生产环境", "deployment"),
        ("审查这段代码的安全漏洞", "code_review"),
        ("实现用户认证中间件", "coding"),
        ("调试内存泄漏问题", "debugging"),
        ("配置CI/CD流水线", "deployment"),
        ("重构这个模块提高可读性", "coding"),
        ("编写单元测试覆盖核心逻辑", "coding"),
        ("修复前端页面渲染异常", "debugging"),
    ]
    
    trajectories = []
    for i, (task, skill_type) in enumerate(demo_tasks * 10):  # 重复10次凑够数据
        trajectories.append({
            "data_source": "hermes-agent",
            "prompt": [{"role": "user", "content": task}],
            "ability": "agent",
            "extra_info": {
                "split": "train" if i < TRAIN_SIZE else "test",
                "index": i,
                "skill_type": skill_type,
                "reward": 1.0 if i % 3 != 0 else 0.0,  # ~67%成功率
            }
        })
    
    return trajectories[:TRAIN_SIZE + VAL_SIZE]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=== SkillZero 数据采集 ===")
    
    # 采集轨迹
    trajectories = collect_from_session_db()
    print(f"采集到 {len(trajectories)} 条轨迹")
    
    if not trajectories:
        print("无数据，退出")
        return
    
    # 分割训练/验证
    train_data = trajectories[:TRAIN_SIZE]
    val_data = trajectories[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE]
    
    print(f"训练集: {len(train_data)}, 验证集: {len(val_data)}")
    
    # 保存为parquet
    train_df = pd.DataFrame(train_data)
    val_df = pd.DataFrame(val_data)
    
    train_path = os.path.join(OUTPUT_DIR, "train.parquet")
    val_path = os.path.join(OUTPUT_DIR, "test.parquet")
    
    train_df.to_parquet(train_path)
    val_df.to_parquet(val_path)
    
    print(f"训练数据: {train_path}")
    print(f"验证数据: {val_path}")
    
    # 保存技能映射
    mapping_path = os.path.join(OUTPUT_DIR, "skill_mapping.json")
    with open(mapping_path, 'w') as f:
        json.dump(HERMES_SKILL_MAPPING, f, indent=2)
    print(f"技能映射: {mapping_path}")


if __name__ == "__main__":
    main()
