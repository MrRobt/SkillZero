#!/usr/bin/env python3
"""
SkillZero 自迭代进化 - 技能部署脚本
从 SkillZero 训练产出自动转换为 Hermes SKILL.md 格式
"""
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

# SkillZero技能目录 → Hermes技能目录映射
SKILLZERO_SKILLS_DIR = "/root/SkillZero/skills/hermes"
HERMES_SKILLS_DIR = os.path.expanduser(
    "~/AppData/Local/hermes/profiles/my-profile/skills"
)

# 技能分类映射
CATEGORY_MAP = {
    "coding": "software-development",
    "debugging": "software-development",
    "deployment": "devops",
    "code_review": "software-development",
    "general_skills": "software-development",
}


def parse_skillzero_md(filepath: str) -> dict:
    """解析 SkillZero ### SECTION ### 格式的技能文件"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    sections = {}
    parts = re.split(r'### (.+?) ###\s*\n', content)
    for i in range(1, len(parts), 2):
        key = parts[i].strip()
        value = parts[i + 1].strip() if i + 1 < len(parts) else ""
        sections[key] = value
    
    return sections


def convert_to_hermes_skill(name: str, sections: dict, delta_score: float = 0.0) -> str:
    """将 SkillZero 技能转换为 Hermes SKILL.md 格式"""
    
    # 确定分类
    category = CATEGORY_MAP.get(name, "software-development")
    
    # 提取触发词
    triggers = [name]
    for key in sections:
        words = re.findall(r'[a-z_]+', key.lower())
        triggers.extend(words[:3])
    triggers = list(dict.fromkeys(triggers))[:5]  # 去重取前5
    
    # 构建YAML frontmatter
    frontmatter = f"""---
name: {name}
description: "Auto-discovered skill from SkillZero training (Δ={delta_score:.3f})"
version: 1.0.{int(abs(delta_score) * 100)}
triggers:
{chr(10).join(f'  - {t}' for t in triggers)}
---"""
    
    # 构建正文
    body_parts = []
    for section_name, content in sections.items():
        body_parts.append(f"## {section_name}\n\n{content}")
    
    body = "\n\n".join(body_parts)
    
    return f"{frontmatter}\n\n# {name.replace('_', ' ').title()}\n\n{body}"


def deploy_skills(
    skill_mapping_path: str,
    skills_dir: str,
    delta_scores: dict = None,
    dry_run: bool = False
):
    """
    部署技能到 Hermes
    
    Args:
        skill_mapping_path: skill_mapping.json 路径
        skills_dir: SkillZero 技能文件目录
        delta_scores: 技能→Delta得分映射
        dry_run: 只打印不实际部署
    """
    if delta_scores is None:
        delta_scores = {}
    
    with open(skill_mapping_path, 'r') as f:
        mapping = json.load(f)
    
    skill_files = mapping.get("skill_files", {})
    
    deployed = []
    for name, rel_path in skill_files.items():
        filepath = os.path.join(skills_dir, rel_path)
        if not os.path.isfile(filepath):
            print(f"  SKIP {name}: 文件不存在 {filepath}")
            continue
        
        sections = parse_skillzero_md(filepath)
        delta = delta_scores.get(name, 0.0)
        
        # Delta < 0 的技能不部署
        if delta < 0:
            print(f"  SKIP {name}: Delta={delta:.3f} < 0 (技能退化)")
            continue
        
        hermes_content = convert_to_hermes_skill(name, sections, delta)
        
        if dry_run:
            print(f"  [DRY-RUN] {name}: Δ={delta:.3f}, {len(sections)} sections")
            print(f"    预览: {hermes_content[:100]}...")
        else:
            # 写入Hermes技能目录
            category = CATEGORY_MAP.get(name, "software-development")
            target_dir = os.path.join(HERMES_SKILLS_DIR, category, name)
            os.makedirs(target_dir, exist_ok=True)
            target_path = os.path.join(target_dir, "SKILL.md")
            
            with open(target_path, 'w', encoding='utf-8') as f:
                f.write(hermes_content)
            
            print(f"  DEPLOYED {name}: Δ={delta:.3f} → {target_path}")
        
        deployed.append(name)
    
    return deployed


def extract_delta_from_log(log_path: str) -> dict:
    """从训练日志中提取各技能的Delta得分"""
    deltas = {}
    
    if not os.path.isfile(log_path):
        return deltas
    
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            # 匹配 val/curriculum/delta/xxx_success_rate: value
            match = re.search(r'val/curriculum/delta/(\w+)_success_rate[:\s]+(-?[\d.]+)', line)
            if match:
                task = match.group(1)
                delta = float(match.group(2))
                deltas[task] = delta
    
    return deltas


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--skills-dir', default=SKILLZERO_SKILLS_DIR)
    parser.add_argument('--mapping', default=os.path.join(SKILLZERO_SKILLS_DIR, "skill_mapping.json"))
    parser.add_argument('--log', default=None, help="训练日志路径(提取Delta)")
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    
    print("=== SkillZero 技能部署 ===")
    
    # 提取Delta
    delta_scores = {}
    if args.log:
        delta_scores = extract_delta_from_log(args.log)
        print(f"Delta得分: {delta_scores}")
    
    # 部署
    deployed = deploy_skills(
        skill_mapping_path=args.mapping,
        skills_dir=args.skills_dir,
        delta_scores=delta_scores,
        dry_run=args.dry_run,
    )
    
    print(f"\n部署完成: {len(deployed)} 个技能 → {deployed}")


if __name__ == "__main__":
    main()
