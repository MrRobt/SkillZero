#!/usr/bin/env python3
"""
SkillZero → Hermes SKILL.md 技能格式转换器

将 SkillZero 的 ### SECTION ### 格式技能文件
转换为 Hermes Agent 的 SKILL.md 格式 (含YAML frontmatter)

双向转换:
  - SkillZeroToHermesConverter: SkillZero → Hermes
  - HermesToSkillZeroConverter: Hermes → SkillZero (用于新技能注入训练)
"""

import re
import os
import json
from pathlib import Path
from typing import Dict, List, Optional

try:
    import yaml
except ImportError:
    yaml = None


class SkillZeroToHermesConverter:
    """将 SkillZero 技能文件转换为 Hermes SKILL.md 格式"""
    
    def __init__(self, delta_scores: Dict[str, float] = None):
        """
        Args:
            delta_scores: 从训练日志提取的Δ指标
                         key=section_key (e.g. "TASK: pick_and_place")
                         value=delta (with_skill - without_skill成功率差)
        """
        self.delta_scores = delta_scores or {}
    
    def convert_skill_file(self, sz_path: str, output_dir: str) -> List[str]:
        """转换单个SkillZero技能文件为多个Hermes SKILL.md
        
        SkillZero的一个.md文件可能包含多个section (GENERAL SKILLS + 多个TASK)
        每个section输出一个独立的Hermes SKILL.md
        
        Args:
            sz_path: SkillZero技能文件路径
            output_dir: 输出目录
        
        Returns:
            生成的文件路径列表
        """
        sections = self._load_skill_file(sz_path)
        output_files = []
        
        for section_key, content in sections.items():
            hermes_md = self._convert_section(section_key, content)
            
            filename = self._section_to_filename(section_key)
            output_path = Path(output_dir) / f"{filename}.md"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(hermes_md, encoding='utf-8')
            output_files.append(str(output_path))
        
        return output_files
    
    def convert_all_skills(self, skill_mapping_file: str, output_dir: str) -> dict:
        """批量转换SkillZero技能到Hermes格式
        
        Args:
            skill_mapping_file: skills/alfworld/skill_mapping.json
            output_dir: Hermes技能输出目录
        
        Returns:
            转换结果 {skill_name: output_path}
        """
        with open(skill_mapping_file) as f:
            mapping = json.load(f)
        
        skill_dir = os.path.dirname(skill_mapping_file)
        result = {}
        
        for skill_name, rel_path in mapping.get('skill_files', {}).items():
            sz_path = os.path.join(skill_dir, rel_path)
            if not os.path.exists(sz_path):
                print(f"  SKIP: {sz_path} not found")
                continue
            outputs = self.convert_skill_file(sz_path, output_dir)
            result[skill_name] = outputs
            print(f"  转换: {skill_name} → {len(outputs)} file(s)")
        
        # 生成 Hermes 技能映射
        hermes_mapping = {
            'version': '1.0',
            'source': 'skillzero',
            'skills': {},
            'delta_scores': {},
        }
        for skill_name, paths in result.items():
            hermes_mapping['skills'][skill_name] = [
                os.path.basename(p) for p in paths
            ]
            # 添加delta分数
            for section_key, delta in self.delta_scores.items():
                if skill_name in section_key.lower():
                    hermes_mapping['delta_scores'][skill_name] = delta
        
        mapping_path = os.path.join(output_dir, 'skill_mapping_hermes.json')
        with open(mapping_path, 'w', encoding='utf-8') as f:
            json.dump(hermes_mapping, f, indent=2, ensure_ascii=False)
        
        return result
    
    def _convert_section(self, section_key: str, content: str) -> str:
        """将单个section转换为Hermes格式"""
        strategies = self._parse_strategies(content)
        
        task_name = section_key.replace("TASK: ", "").replace("GENERAL SKILLS", "general")
        delta = self.delta_scores.get(section_key, 0.0)
        
        # YAML frontmatter
        frontmatter = {
            'name': f"skillzero_{task_name}",
            'version': '1.0',
            'domain': 'embodied_agent',
            'trigger': self._infer_trigger(section_key),
            'delta_score': delta,
            'source': 'skillzero',
            'internalized': delta <= 0.05,
        }
        
        # Markdown body
        title = self._section_to_title(section_key)
        body_parts = [
            f"# {title}",
            "",
            "## When to Apply",
            self._infer_when_to_apply(section_key),
            "",
            "## Strategies",
            "",
        ]
        
        for strat in strategies:
            body_parts.append(
                f"{strat['number']}. **{strat['name']}**: {strat['description']}"
            )
            if strat.get('trigger'):
                body_parts.append(f"   - Trigger: {strat['trigger']}")
            body_parts.append("")
        
        # 组合
        if yaml:
            frontmatter_str = yaml.dump(
                frontmatter, allow_unicode=True, default_flow_style=False
            )
        else:
            # 简单YAML格式化 (无pyyaml依赖时)
            lines = []
            for k, v in frontmatter.items():
                if isinstance(v, bool):
                    lines.append(f"{k}: {'true' if v else 'false'}")
                elif isinstance(v, str):
                    lines.append(f'{k}: "{v}"')
                elif isinstance(v, float):
                    lines.append(f"{k}: {v}")
                else:
                    lines.append(f"{k}: {v}")
            frontmatter_str = "\n".join(lines) + "\n"
        
        return f"---\n{frontmatter_str}---\n\n" + "\n".join(body_parts)
    
    def _parse_strategies(self, content: str) -> List[Dict]:
        """解析SkillZero策略列表
        
        格式: "1. Strategy Name: Description. Apply this trigger."
        """
        strategies = []
        # 按行解析
        for line in content.strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            # 匹配编号策略
            match = re.match(
                r'(\d+)\.\s+([^:]+):\s+(.+?)(?:\.\s+Apply this\s+(.+?))?$', 
                line
            )
            if match:
                strategies.append({
                    'number': match.group(1),
                    'name': match.group(2).strip(),
                    'description': match.group(3).strip(),
                    'trigger': match.group(4).strip() if match.group(4) else None,
                })
        return strategies
    
    def _load_skill_file(self, filepath: str) -> Dict[str, str]:
        """加载SkillZero格式技能文件
        
        格式: ### SECTION_NAME ### 后跟内容，直到下一个 ### 或文件结尾
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        sections = {}
        parts = re.split(r'### (.+?) ###\s*\n', content)
        for i in range(1, len(parts), 2):
            key = parts[i].strip()
            value = parts[i + 1].strip() if i + 1 < len(parts) else ""
            sections[key] = value
        return sections
    
    def _section_to_filename(self, section_key: str) -> str:
        name = section_key.lower().replace("task: ", "").replace(" ", "_")
        return f"skillzero_{name}"
    
    def _section_to_title(self, section_key: str) -> str:
        if "GENERAL" in section_key:
            return "General Agent Strategies"
        task = section_key.replace("TASK: ", "")
        return f"{task.replace('_', ' ').title()} Strategy"
    
    def _infer_trigger(self, section_key: str) -> str:
        triggers = {
            "GENERAL SKILLS": "Any ALFWorld or embodied agent task",
            "TASK: pick_and_place": 'Tasks with "put X in/on Y" instructions',
            "TASK: pick_two_obj_and_place": 'Tasks with "put two X in/on Y" instructions',
            "TASK: look_at_obj_in_light": 'Tasks with "examine X under light" instructions',
            "TASK: clean": 'Tasks with "clean X and place" instructions',
            "TASK: heat": 'Tasks with "heat X and place" instructions',
            "TASK: cool": 'Tasks with "cool X and place" instructions',
            "TASK: direct_retrieval": "Direct fact lookup questions",
            "TASK: multi_hop_reasoning": "Multi-hop reasoning questions",
            "TASK: entity_attribute_lookup": "Entity attribute lookup questions",
            "TASK: compare": "Comparative questions",
        }
        return triggers.get(section_key, f"Tasks matching: {section_key}")
    
    def _infer_when_to_apply(self, section_key: str) -> str:
        if "GENERAL" in section_key:
            return "- Any ALFWorld task\n- New environments requiring systematic exploration"
        task = section_key.replace("TASK: ", "")
        return f"- ALFWorld {task.replace('_', ' ')} tasks\n- Similar embodied agent scenarios"


class HermesToSkillZeroConverter:
    """反向转换: Hermes SKILL.md → SkillZero格式 (用于新技能注入训练)"""
    
    def convert(self, hermes_md_path: str) -> str:
        """将Hermes SKILL.md转为SkillZero格式
        
        Args:
            hermes_md_path: Hermes SKILL.md文件路径
        
        Returns:
            SkillZero格式的技能文本
        """
        content = Path(hermes_md_path).read_text(encoding='utf-8')
        
        # 解析frontmatter
        task_name = 'general'
        if content.startswith('---'):
            parts = content.split('---', 2)
            if len(parts) >= 3:
                fm_text = parts[1]
                body = parts[2]
                if yaml:
                    meta = yaml.safe_load(fm_text) or {}
                else:
                    meta = {}
                task_name = meta.get('name', 'general').replace('skillzero_', '')
        else:
            body = content
        
        # 确定section key
        if task_name == 'general':
            section_key = "GENERAL SKILLS"
        else:
            section_key = f"TASK: {task_name}"
        
        # 提取策略
        strategies = []
        for line in body.strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            # 匹配: "1. **Name**: Description"
            match = re.match(
                r'(\d+)\.\s+\*\*(.+?)\*\*:\s*(.+?)(?:\s*-\s*Trigger:\s+(.+))?$', 
                line
            )
            if match:
                num, name, desc, trigger = match.groups()
                trigger_text = f" Apply this {trigger}." if trigger else ""
                strategies.append(f"{num}. {name}: {desc}{trigger_text}")
        
        # 组合SkillZero格式
        result = f"### {section_key} ###\n\n"
        if task_name == 'general':
            result += "Here are some useful general strategies for completing tasks in this environment:\n\n"
        else:
            result += f"For this {task_name.replace('_', ' ')} task, apply these specific strategies:\n\n"
        result += "\n\n".join(strategies)
        
        return result
    
    def convert_directory(self, hermes_dir: str, output_path: str):
        """批量转换Hermes技能目录到SkillZero格式
        
        Args:
            hermes_dir: Hermes技能目录
            output_path: 输出的SkillZero技能文件路径
        """
        all_sections = {}
        
        for fname in sorted(os.listdir(hermes_dir)):
            if not fname.endswith('.md') or fname.startswith('.'):
                continue
            fpath = os.path.join(hermes_dir, fname)
            try:
                sz_content = self.convert(fpath)
                # 解析section
                parts = re.split(r'### (.+?) ###\s*\n', sz_content)
                for i in range(1, len(parts), 2):
                    all_sections[parts[i].strip()] = parts[i + 1].strip()
            except Exception as e:
                print(f"  警告: 转换 {fname} 失败: {e}")
        
        # 合并所有section到一个文件
        output = []
        for key, content in all_sections.items():
            output.append(f"### {key} ###\n\n{content}\n\n")
        
        Path(output_path).write_text("\n".join(output), encoding='utf-8')
        print(f"  已输出: {output_path} ({len(all_sections)} sections)")


# =================== CLI ===================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='SkillZero ↔ Hermes 技能格式转换')
    sub = parser.add_subparsers(dest='command')
    
    # sz2hermes
    p1 = sub.add_parser('sz2hermes', help='SkillZero → Hermes')
    p1.add_argument('--mapping', default='skills/alfworld/skill_mapping.json',
                    help='SkillZero skill_mapping.json路径')
    p1.add_argument('--output', default='hermes_skills',
                    help='Hermes技能输出目录')
    p1.add_argument('--delta-scores', default=None,
                    help='Delta分数JSON文件路径')
    
    # hermes2sz
    p2 = sub.add_parser('hermes2sz', help='Hermes → SkillZero')
    p2.add_argument('--input-dir', required=True, help='Hermes技能目录')
    p2.add_argument('--output', required=True, help='SkillZero技能输出文件路径')
    
    args = parser.parse_args()
    
    if args.command == 'sz2hermes':
        delta_scores = {}
        if args.delta_scores and os.path.exists(args.delta_scores):
            with open(args.delta_scores) as f:
                delta_scores = json.load(f)
        
        converter = SkillZeroToHermesConverter(delta_scores=delta_scores)
        result = converter.convert_all_skills(args.mapping, args.output)
        print(f"\n转换完成: {len(result)} 个技能文件")
        
    elif args.command == 'hermes2sz':
        converter = HermesToSkillZeroConverter()
        converter.convert_directory(args.input_dir, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
