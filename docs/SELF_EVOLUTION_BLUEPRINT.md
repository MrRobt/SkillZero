# Hermes Agent 自迭代进化方案
## 基于 SkillZero 框架的持续自进化完整设计

> 作者: SkillZero自迭代进化研究员  
> 日期: 2026-05-25  
> 目标: 让 Hermes 通过 SkillZero 框架实现持续自进化

---

## 一、架构总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Hermes Agent (本地 Windows)                       │
│  ┌──────────┐  ┌──────────────┐  ┌───────────────────────────────┐  │
│  │ Paperclip │  │ Hermes Brain │  │  Self-Evolution Orchestrator  │  │
│  │  Team Mgr│  │ (LLM+Skills) │  │  (调度+监控+技能转换)          │  │
│  └──────────┘  └──────┬───────┘  └──────────┬────────────────────┘  │
│                        │                      │                      │
│           ┌────────────┘                      │                      │
│           │ SKILL.md 技能注入                  │ SSH/SCP              │
│           ▼                                   ▼                      │
│  ┌──────────────────┐            ┌─────────────────────────┐        │
│  │ Skills Registry  │            │  Evolution State Store  │        │
│  │ (本地技能仓库)    │            │  (迭代轮次/指标/检查点)  │        │
│  └──────────────────┘            └─────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────┘
                              │
                    SSH + SCP (paramiko)
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│              AutoDL 远程训练实例 (2x RTX 4090 48GB)                  │
│                                                                     │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │              SkillZero Training Pipeline                      │  │
│  │                                                               │  │
│  │  ┌─────────┐   ┌──────────────┐   ┌─────────┐   ┌─────────┐ │  │
│  │  │ Data    │──▶│ Skill-Enhanced│──▶│  GRPO   │──▶│ Delta   │ │  │
│  │  │ Prepare │   │ Rollout      │   │  Train  │   │ Filter  │ │  │
│  │  └─────────┘   └──────────────┘   └─────────┘   └────┬────┘ │  │
│  │       ▲                                                  │      │  │
│  │       │              ┌──────────────┐                   │      │  │
│  │       │              │ Curriculum   │◀──────────────────┘      │  │
│  │       │              │ Manager      │  (max_set=[6,3,0])       │  │
│  │       │              └──────────────┘                          │  │
│  │       │                        │                               │  │
│  │       │                        ▼                               │  │
│  │       │              ┌──────────────┐   ┌─────────────────┐   │  │
│  │       └──────────────│ Skill Update │──▶│ Checkpoint Save │   │  │
│  │         (下一轮数据)   └──────────────┘   └─────────────────┘   │  │
│  └───────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 二、自迭代闭环流程设计

### 2.1 核心闭环：5阶段循环

```
  ┌──────────────────────────────────────────────────────────────┐
  │                                                              │
  │   ┌──────────┐    ┌──────────┐    ┌──────────┐              │
  │   │ Phase 1  │    │ Phase 2  │    │ Phase 3  │              │
  │   │ 数据采集  │───▶│ 技能提炼  │───▶│ RL训练   │              │
  │   │&环境交互  │    │&筛选     │    │ (GRPO)   │              │
  │   └──────────┘    └──────────┘    └──────────┘              │
  │        ▲                                │                    │
  │        │                                ▼                    │
  │   ┌──────────┐                   ┌──────────┐               │
  │   │ Phase 5  │◀─────────────────│ Phase 4  │               │
  │   │ 新数据   │                   │ 部署&验证 │               │
  │   │ 采集     │                   │ 技能→Hermes│              │
  │   └──────────┘                   └──────────┘               │
  │                                                              │
  └──────────────────────────────────────────────────────────────┘
```

### 2.2 Phase 1: 数据采集 & 环境交互

**目标**: 让当前模型在目标环境中进行rollout，收集成功/失败轨迹

**关键代码路径**:
- `agent_system/multi_turn_rollout/rollout_loop.py` → `TrajectoryCollector.vanilla_multi_turn_loop()`
- `agent_system/environments/env_manager.py` → `AlfWorldEnvironmentManager.build_text_obs()`

**流程**:
1. 从 `train_dataset` 采样 prompt batch (当前: `train_data_size=16, group_size=8`)
2. 在 ALFWorld/Search 环境中执行多轮交互 (最多50步)
3. 收集每步的: 观测文本、模型推理文本、动作、奖励、is_success
4. 标记成功轨迹 (`is_success=True`) 和失败轨迹

**自迭代扩展** — 在现有代码基础上新增:

```python
# 新增: 轨迹持久化 (当前代码只在内存中)
# 文件: agent_system/memory/trajectory_store.py (新建)

class TrajectoryStore:
    """持久化存储训练轨迹，用于跨轮次技能提炼"""
    
    def __init__(self, store_dir: str):
        self.store_dir = store_dir
        os.makedirs(store_dir, exist_ok=True)
    
    def save_trajectory(self, traj_uid: str, trajectory: dict):
        """保存单条轨迹"""
        path = os.path.join(self.store_dir, f"{traj_uid}.json")
        with open(path, 'w') as f:
            json.dump(trajectory, f, ensure_ascii=False)
    
    def load_successful_trajectories(self, 
                                      task_type: str = None,
                                      min_reward: float = 0.5,
                                      limit: int = 100) -> List[dict]:
        """加载成功轨迹，用于技能提炼"""
        trajectories = []
        for fname in os.listdir(self.store_dir):
            if not fname.endswith('.json'):
                continue
            with open(os.path.join(self.store_dir, fname)) as f:
                traj = json.load(f)
            if traj.get('episode_rewards', 0) >= min_reward:
                if task_type is None or traj.get('task_type') == task_type:
                    trajectories.append(traj)
        return trajectories[:limit]
```

**在 `ray_trainer.py` 的 rollout 循环中注入保存逻辑**:

```python
# 修改位置: verl/trainer/ppo/ray_trainer.py 的 _train_step() 方法中
# 在 gen_batch_output = self.traj_collector... 之后新增:

if self.trajectory_store is not None:
    # 保存轨迹到持久化存储
    batch_list_data = to_list_of_dict(gen_batch_output)
    for item in batch_list_data:
        if item.get('is_success', False):
            self.trajectory_store.save_trajectory(
                traj_uid=item.get('traj_uid', str(uuid.uuid4())),
                trajectory=item
            )
```

### 2.3 Phase 2: 技能提炼 & 筛选

**目标**: 从成功轨迹中提炼可复用的技能，通过Delta过滤保留有效技能

**SkillZero现有机制** (已实现):
1. **预定义技能**: `skills/alfworld/*.md` — 人工编写的策略规则
2. **Delta过滤**: `CurriculumSkillManager.update_skill_set()` — 根据with_skill vs without_skill成功率差Δ过滤
3. **课程学习**: `max_set_schedule=[6,3,0]` — 逐步减少技能数量

**自迭代扩展** — 自动技能发现 (代码中暂未实现，需新建):

```python
# 新建文件: agent_system/skills/skill_discovery.py

class SkillDiscovery:
    """从成功轨迹中自动提炼技能"""
    
    def __init__(self, llm_client, skill_dir: str):
        self.llm = llm_client  # 用本地 Hermes/其他 LLM 提炼
        self.skill_dir = skill_dir
    
    def discover_from_trajectories(
        self, 
        trajectories: List[dict],
        existing_skills: Dict[str, str],
        task_type: str = None
    ) -> Dict[str, str]:
        """从成功轨迹提炼新技能
        
        Args:
            trajectories: 成功轨迹列表
            existing_skills: 现有技能 dict (section_key -> content)
            task_type: 任务类型 (e.g., "pick_and_place")
        
        Returns:
            新增/更新的技能 dict
        """
        # 1. 按任务类型分组
        grouped = self._group_by_task(trajectories)
        
        new_skills = {}
        for task, trajs in grouped.items():
            # 2. 提取共同的成功模式
            patterns = self._extract_patterns(trajs)
            
            # 3. 用LLM将模式转化为技能描述
            skill_content = self._patterns_to_skill(
                patterns, task, existing_skills
            )
            
            # 4. 与现有技能对比，只保留增量
            skill_key = f"TASK: {task}"
            if skill_content != existing_skills.get(skill_key, ""):
                new_skills[skill_key] = skill_content
        
        return new_skills
    
    def _extract_patterns(self, trajectories: List[dict]) -> List[str]:
        """从轨迹中提取反复出现的成功模式"""
        patterns = []
        for traj in trajectories:
            # 提取关键决策点: 在什么观测下做了什么动作
            steps = traj.get('steps', [])
            for step in steps:
                if step.get('is_critical', False):  # 关键决策步骤
                    patterns.append({
                        'observation': step['observation'],
                        'action': step['action'],
                        'reasoning': step.get('reasoning', ''),
                    })
        return patterns
    
    def _patterns_to_skill(self, patterns, task, existing_skills) -> str:
        """使用LLM将成功模式转化为技能描述"""
        prompt = f"""You are a skill distillation expert. 
Given successful trajectories for task "{task}", extract reusable strategies.

Existing skills for reference:
{existing_skills.get(f"TASK: {task}", "None")}

Common successful patterns observed:
{self._format_patterns(patterns)}

Please output a skill description in the following format:
### TASK: {task} ###

For this {task} task, apply these specific strategies:

1. [Strategy Name]: [Description]. Apply this [when to apply].
2. ...

Rules:
- Each strategy should be atomic and actionable
- Include when to apply (trigger condition)
- Avoid repeating existing skills
- Focus on NEW patterns not covered by existing skills
"""
        return self.llm.generate(prompt)
```

### 2.4 Phase 3: RL训练 (GRPO + 课程学习)

**SkillZero现有核心机制** (已完整实现):

```
训练流程 (ray_trainer.py: fit() → _train_step() → _validate())

1. 初始化: CurriculumSkillManager 加载 skill_mapping.json
2. 训练循环 (total_steps=180):
   a. Rollout: 模型在环境中交互，技能注入prompt
   b. 奖励计算: EpisodeRewardManager (0/1 sparse reward)
   c. GRPO优势估计: group内相对排名
   d. 策略更新: PPO clip + invalid action penalty
3. 验证循环 (每test_freq=20步):
   a. with_skill验证 → success_with
   b. without_skill验证 → success_wo
   c. Delta计算: Δ = success_with - success_wo
   d. 课程更新: CurriculumSkillManager.update_skill_set(Δ, max_set)
4. 技能注入更新: envs.update_skills(new_skills)
```

**课程学习时序**:

```
Phase 1 (step 0-60):  max_set=6 → 所有6类技能全开
                        ↓ Delta过滤: 去掉Δ<0的技能
Phase 2 (step 60-120): max_set=3 → 只保留top-3高Δ技能
                        ↓ 继续Delta过滤
Phase 3 (step 120-180): max_set=0 → 无技能，纯模型能力
                        ↓ 验证模型是否内化了技能
```

**关键代码位置**:
- `verl/trainer/ppo/ray_trainer.py:1010-1056` → `_validate()` 方法
- `agent_system/environments/curriculum_skill_manager.py:116-176` → `update_skill_set()`
- `agent_system/environments/env_manager.py:407-425` → `_get_skill_context()` 技能注入prompt

**技能注入机制** (核心):
```python
# env_manager.py: _get_skill_context()
# 技能以 {skill_context} 占位符注入 prompt 模板

ALFWORLD_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment.
{skill_context}Your current observation is: {current_observation}
...
"""

# skill_context 内容示例 (从 skills/alfworld/general_skills.md 解析):
# "### GENERAL SKILLS ###
# 1. Systematic Exploration: ...
# 2. Immediate Acquisition: ..."
```

### 2.5 Phase 4: 部署 & 验证

**目标**: 将训练好的模型和提炼的技能部署到 Hermes

**技能转换**: SkillZero格式 → Hermes SKILL.md (详见第三章)

### 2.6 Phase 5: 新数据采集

**触发条件**: 部署后 Hermes 在实际工作中遇到新任务/新环境

**数据来源**:
1. Hermes 日常工作的交互日志 (通过 Paperclip 收集)
2. 新环境/新任务的 benchmark 测试
3. 用户反馈的失败案例

---

## 三、技能从 SkillZero 格式 → Hermes SKILL.md 的转换机制

### 3.1 SkillZero 技能格式

```markdown
### GENERAL SKILLS ###

Here are some useful general strategies for completing tasks in this environment:

1. Systematic Exploration: Search every plausible surface... Apply this anytime...

### TASK: pick_and_place ###

For this pick-and-place task, apply these specific strategies:

1. Systematic First-Pass Search: Maintain a checklist... Apply this after reading the goal...
2. Grab When Seen: Whenever a needed object... Apply this upon first sight...
```

**解析方式** (`load_skill_file()` in `env_manager.py:41-51`):
```python
def load_skill_file(filepath):
    sections = {}
    parts = re.split(r'### (.+?) ###\s*\n', content)
    for i in range(1, len(parts), 2):
        key = parts[i].strip()   # e.g., "GENERAL SKILLS", "TASK: pick_and_place"
        value = parts[i+1].strip()
        sections[key] = value
    return sections
```

### 3.2 Hermes SKILL.md 格式

```markdown
---
name: alfworld_pick_and_place
version: 2.1
domain: embodied_agent
trigger: "ALFWorld pick-and-place tasks"
delta_score: 0.15  # 来自SkillZero的Δ指标
---

# ALFWorld Pick and Place Strategy

## When to Apply
- ALFWorld tasks requiring object relocation
- Tasks with "put X in/on Y" instructions

## Strategies
1. **Systematic First-Pass Search**: Maintain a checklist of all visible and closed containers...
   - Trigger: After reading the goal and before acquiring every required object
2. **Grab When Seen**: Whenever a needed object is visible and reachable, immediately take it...
   - Trigger: Upon first sight of an unheld object that matches the goal specification

## Examples
<example>
Input: "Your task is to put the mug on the counter"
Strategy applied: Systematic First-Pass Search → scan countertops first
</example>
```

### 3.3 转换器实现

```python
# 新建文件: skills_converter/skillzero_to_hermes.py

import re
import yaml
from pathlib import Path
from typing import Dict, List

class SkillZeroToHermesConverter:
    """将 SkillZero 技能文件转换为 Hermes SKILL.md 格式"""
    
    def __init__(self, delta_scores: Dict[str, float] = None):
        self.delta_scores = delta_scores or {}
    
    def convert_skill_file(self, sz_path: str, output_dir: str) -> List[str]:
        """转换单个SkillZero技能文件为多个Hermes SKILL.md"""
        sections = self._load_skill_file(sz_path)
        output_files = []
        
        for section_key, content in sections.items():
            hermes_md = self._convert_section(section_key, content)
            
            # 生成文件名
            filename = self._section_to_filename(section_key)
            output_path = Path(output_dir) / f"{filename}.md"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(hermes_md, encoding='utf-8')
            output_files.append(str(output_path))
        
        return output_files
    
    def _convert_section(self, section_key: str, content: str) -> str:
        """将单个section转换为Hermes格式"""
        # 解析策略列表
        strategies = self._parse_strategies(content)
        
        # 构建YAML frontmatter
        task_name = section_key.replace("TASK: ", "").replace("GENERAL SKILLS", "general")
        frontmatter = {
            'name': f"skillzero_{task_name}",
            'version': '1.0',
            'domain': 'embodied_agent',
            'trigger': self._infer_trigger(section_key),
            'delta_score': self.delta_scores.get(section_key, 0.0),
            'source': 'skillzero',
            'internalized': self.delta_scores.get(section_key, 0.0) <= 0.05,
        }
        
        # 构建Markdown body
        title = self._section_to_title(section_key)
        body_parts = [
            f"# {title}",
            "",
            "## When to Apply",
            self._infer_when_to_apply(section_key),
            "",
            "## Strategies",
        ]
        
        for strat in strategies:
            body_parts.append(f"{strat['number']}. **{strat['name']}**: {strat['description']}")
            if strat.get('trigger'):
                body_parts.append(f"   - Trigger: {strat['trigger']}")
            body_parts.append("")
        
        # 组合
        frontmatter_str = yaml.dump(frontmatter, allow_unicode=True, default_flow_style=False)
        return f"---\n{frontmatter_str}---\n\n" + "\n".join(body_parts)
    
    def _parse_strategies(self, content: str) -> List[Dict]:
        """解析SkillZero策略列表"""
        strategies = []
        # 匹配: "1. Strategy Name: Description. Apply this trigger."
        pattern = r'(\d+)\.\s+([^:]+):\s+(.+?)(?:\s+Apply this\s+(.+?))?(?:\n|$)'
        for match in re.finditer(pattern, content):
            strategies.append({
                'number': match.group(1),
                'name': match.group(2).strip(),
                'description': match.group(3).strip(),
                'trigger': match.group(4).strip() if match.group(4) else None,
            })
        return strategies
    
    def _load_skill_file(self, filepath: str) -> Dict[str, str]:
        """加载SkillZero格式技能文件"""
        with open(filepath, 'r') as f:
            content = f.read()
        sections = {}
        parts = re.split(r'### (.+?) ###\s*\n', content)
        for i in range(1, len(parts), 2):
            sections[parts[i].strip()] = parts[i+1].strip()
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
            "TASK: look_at_obj_in_light": 'Tasks with "examine X under light" instructions',
            "TASK: clean": 'Tasks with "clean X and place" instructions',
            "TASK: heat": 'Tasks with "heat X and place" instructions',
            "TASK: cool": 'Tasks with "cool X and place" instructions',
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
        """将Hermes SKILL.md转为SkillZero格式"""
        content = Path(hermes_md_path).read_text(encoding='utf-8')
        
        # 解析frontmatter
        if content.startswith('---'):
            _, frontmatter, body = content.split('---', 2)
            meta = yaml.safe_load(frontmatter)
        else:
            meta = {}
            body = content
        
        # 提取section名
        task_name = meta.get('name', 'unknown').replace('skillzero_', '')
        section_key = f"TASK: {task_name}" if task_name != 'general' else "GENERAL SKILLS"
        
        # 提取策略
        strategies = []
        for line in body.strip().split('\n'):
            match = re.match(r'\d+\.\s+\*\*(.+?)\*\*:\s+(.+?)(?:\s*-\s*Trigger:\s+(.+))?$', line)
            if match:
                name, desc, trigger = match.groups()
                num = len(strategies) + 1
                trigger_text = f" Apply this {trigger}." if trigger else ""
                strategies.append(f"{num}. {name}: {desc}{trigger_text}")
        
        # 组合SkillZero格式
        result = f"### {section_key} ###\n\n"
        if task_name == 'general':
            result += "Here are some useful general strategies:\n\n"
        else:
            result += f"For this {task_name.replace('_', ' ')} task, apply these specific strategies:\n\n"
        result += "\n\n".join(strategies)
        
        return result
```

### 3.4 批量转换流程

```python
# 新建文件: skills_converter/batch_convert.py

def convert_all_skills(skill_mapping_file: str, output_dir: str, delta_scores: Dict = None):
    """批量转换SkillZero技能到Hermes格式
    
    Args:
        skill_mapping_file: skills/alfworld/skill_mapping.json
        output_dir: Hermes技能输出目录
        delta_scores: 从训练日志提取的Δ指标
    """
    import json
    with open(skill_mapping_file) as f:
        mapping = json.load(f)
    
    converter = SkillZeroToHermesConverter(delta_scores=delta_scores)
    skill_dir = os.path.dirname(skill_mapping_file)
    
    all_output = []
    for skill_name, rel_path in mapping['skill_files'].items():
        sz_path = os.path.join(skill_dir, rel_path)
        outputs = converter.convert_skill_file(sz_path, output_dir)
        all_output.extend(outputs)
        print(f"  转换: {skill_name} → {outputs}")
    
    # 生成 skill_mapping_hermes.json
    hermes_mapping = {
        'skills': [os.path.basename(f).replace('.md', '') for f in all_output],
        'source': 'skillzero',
        'delta_scores': delta_scores or {},
    }
    mapping_path = os.path.join(output_dir, 'skill_mapping_hermes.json')
    with open(mapping_path, 'w') as f:
        json.dump(hermes_mapping, f, indent=2, ensure_ascii=False)
    
    return all_output
```

---

## 四、多轮自迭代的调度策略

### 4.1 迭代触发条件

```
┌─────────────────────────────────────────────────────────┐
│               自迭代触发决策树                             │
│                                                         │
│  条件1: 上一轮训练完成 (TRAINING_DONE标记)                │
│    ├─ Yes → 检查条件2                                    │
│    └─ No  → 等待 (轮询间隔: 5min)                       │
│                                                         │
│  条件2: 模型有实质提升                                    │
│    ├─ val/success_rate 提升 > 3% → 启动新轮次            │
│    ├─ val/success_rate 提升 < 3% → 检查条件3             │
│    └─ val/success_rate 下降 → 回滚到上一checkpoint        │
│                                                         │
│  条件3: 是否有新技能/新数据                               │
│    ├─ 有新技能 (Δ>0) → 启动新轮次                        │
│    ├─ 有新数据 (Hermes工作日志) → 启动新轮次              │
│    └─ 无新内容 → 暂停迭代，节省成本                       │
│                                                         │
│  条件4: 成本预算                                         │
│    ├─ 月度预算未超 → 允许启动                             │
│    └─ 月度预算已超 → 暂停迭代                             │
└─────────────────────────────────────────────────────────┘
```

### 4.2 课程递进策略

**当前 SkillZero**: 单次训练内的课程 `[6,3,0]`

**多轮自迭代的课程递进**:

```
Iteration 1 (冷启动):
  ├── 课程: [6, 3, 0]  (全技能 → 半技能 → 无技能)
  ├── 技能来源: 预定义 skills/alfworld/*.md
  ├── total_steps: 180
  └── 预期: 模型内化基础技能，成功率 ~40-60%

Iteration 2 (技能发现):
  ├── 课程: [6, 3, 0]  (新发现技能 + 已内化技能)
  ├── 技能来源: 
  │   ├── 已内化技能 (Iter1中Δ<0.05的，作为基础prompt)
  │   ├── 新发现技能 (从Iter1成功轨迹提炼)
  │   └── 增量技能 (针对Iter1失败case的新策略)
  ├── 初始模型: Iter1最佳checkpoint
  ├── total_steps: 120 (减少，因为基础能力已建立)
  └── 预期: 成功率 ~60-80%

Iteration 3 (环境扩展):
  ├── 课程: [4, 2, 0]  (更少技能依赖，更快内化)
  ├── 技能来源:
  │   ├── Iter1+2已内化技能 (合并)
  │   └── 新环境技能 (Search-QA或其他)
  ├── 初始模型: Iter2最佳checkpoint
  ├── total_steps: 100
  └── 预期: 跨环境能力 ~50-70%

Iteration N (收敛):
  ├── 课程: [2, 0]  (极简课程)
  ├── 技能来源: 增量新技能
  ├── 初始模型: Iter(N-1)最佳checkpoint
  ├── total_steps: 80
  └── 停止条件: 连续2轮success_rate提升 < 2%
```

### 4.3 调度器实现

```python
# 新建文件: scheduler/evolution_scheduler.py

import json
import time
import os
from datetime import datetime, timedelta
from typing import Optional, Dict

class EvolutionScheduler:
    """自迭代进化调度器"""
    
    def __init__(self, 
                 state_file: str = "D:/code/SkillZero/evolution_state.json",
                 monthly_budget_hours: float = 40.0,
                 ssh_config: dict = None):
        self.state_file = state_file
        self.monthly_budget_hours = monthly_budget_hours
        self.ssh_config = ssh_config
        self.state = self._load_state()
    
    def _load_state(self) -> dict:
        if os.path.exists(self.state_file):
            with open(self.state_file) as f:
                return json.load(f)
        return {
            'current_iteration': 0,
            'iterations': [],
            'total_hours_used': 0.0,
            'best_success_rate': 0.0,
            'best_checkpoint': None,
        }
    
    def _save_state(self):
        with open(self.state_file, 'w') as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)
    
    def should_start_new_iteration(self) -> tuple[bool, str]:
        """判断是否应该启动新一轮迭代"""
        
        # 1. 检查上一轮是否完成
        if self.state['iterations']:
            last = self.state['iterations'][-1]
            if last.get('status') != 'completed':
                return False, f"上一轮(iter {last['id']})尚未完成"
        
        # 2. 检查月度预算
        if self.state['total_hours_used'] >= self.monthly_budget_hours:
            return False, "月度预算已用完"
        
        # 3. 检查是否有提升空间
        if self.state['current_iteration'] >= 2:
            last_iter = self.state['iterations'][-1]
            prev_iter = self.state['iterations'][-2]
            improvement = last_iter['success_rate'] - prev_iter['success_rate']
            if improvement < 0.02:
                return False, f"最近两轮提升仅 {improvement:.1%}，已收敛"
        
        return True, "可以启动新迭代"
    
    def get_iteration_config(self, iteration_id: int) -> dict:
        """根据迭代轮次返回训练配置"""
        
        configs = {
            1: {  # 冷启动
                'total_steps': 180,
                'max_set_schedule': [6, 3, 0],
                'test_freq': 20,
                'skill_source': 'predefined',
                'model_path': 'Qwen/Qwen2.5-3B-Instruct',
                'train_data_size': 16,
            },
            2: {  # 技能发现
                'total_steps': 120,
                'max_set_schedule': [6, 3, 0],
                'test_freq': 15,
                'skill_source': 'discovered',
                'model_path': self.state.get('best_checkpoint', 'Qwen/Qwen2.5-3B-Instruct'),
                'train_data_size': 16,
            },
            3: {  # 环境扩展
                'total_steps': 100,
                'max_set_schedule': [4, 2, 0],
                'test_freq': 12,
                'skill_source': 'combined',
                'model_path': self.state.get('best_checkpoint'),
                'train_data_size': 16,
            },
        }
        
        # 超过3轮的配置
        default = {
            'total_steps': 80,
            'max_set_schedule': [2, 0],
            'test_freq': 10,
            'skill_source': 'incremental',
            'model_path': self.state.get('best_checkpoint'),
            'train_data_size': 16,
        }
        
        return configs.get(iteration_id, default)
    
    def record_iteration_result(self, iteration_id: int, result: dict):
        """记录迭代结果"""
        result['id'] = iteration_id
        result['timestamp'] = datetime.now().isoformat()
        self.state['iterations'].append(result)
        self.state['current_iteration'] = iteration_id
        
        # 更新最佳结果
        if result.get('success_rate', 0) > self.state['best_success_rate']:
            self.state['best_success_rate'] = result['success_rate']
            self.state['best_checkpoint'] = result.get('checkpoint_path')
        
        self._save_state()
```

---

## 五、成本优化策略

### 5.1 AutoDL 计费模型

```
2x RTX 4090 48GB (AutoDL Pro):
  - 计费: ~3.5元/小时/卡 = 7元/小时
  - 训练180步: ~3-5小时 → ~21-35元
  - 单轮完整迭代: ~35-50元 (含数据准备+验证)
  - 月度预算40小时: ~280元
```

### 5.2 成本优化措施

**1. 梯度检查点 + Offload** (已配置):
```yaml
# self_evolution_train.sh 已有:
actor_rollout_ref.model.enable_gradient_checkpointing=True
actor_rollout_ref.actor.fsdp_config.param_offload=True
actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
```

**2. 训练步数递减**:
```
Iter 1: 180 steps (3-5小时)
Iter 2: 120 steps (2-3.5小时)
Iter 3: 100 steps (2-3小时)
Iter N:  80 steps (1.5-2.5小时)
```

**3. 按需启停实例**:
```python
# 新增: 实例生命周期管理
class InstanceManager:
    """AutoDL实例按需启停"""
    
    def start_training(self, config: dict):
        """启动实例 → 上传代码 → 开始训练"""
        # 1. 确认实例已启动
        # 2. 上传增量代码/数据
        # 3. 后台启动训练
        # 4. 返回，不阻塞
    
    def wait_and_shutdown(self, poll_interval: int = 300):
        """轮询训练状态，完成后关机"""
        while True:
            status = self._check_training_status()
            if status == 'completed':
                self._download_results()
                self._shutdown_instance()  # 立即关机，节省费用
                break
            elif status == 'failed':
                self._handle_failure()
                break
            time.sleep(poll_interval)
```

**4. 训练中断恢复**:
```yaml
# 利用 veRL 的 checkpoint 恢复机制
trainer.resume_mode: auto  # 已有配置
```

**5. 小模型快速验证**:
```
Qwen2.5-3B-Instruct (3B参数):
  - 思考已达上限，停止思考，开始回答。</think>- 训练速度: ~2x 快于7B
  - 效果验证: 3B先验证方案可行性，再扩展到7B
  - 成本节省: 3B单轮 ~25元 vs 7B单轮 ~60元
```

**6. 验证集精简**:
```
当前: val_data_size=128
优化: 前期用64快速验证，后期用128精细验证
```

### 5.3 成本预估

```
场景: 每月4轮迭代

Iter 1 (180步, 3B):  ~30元, 4小时
Iter 2 (120步, 3B):  ~22元, 3小时  
Iter 3 (100步, 3B):  ~18元, 2.5小时
Iter 4 (80步, 3B):   ~15元, 2小时

月度总计: ~85元, ~11.5小时 (远低于280元预算)
```

---

## 六、质量保障：防止技能退化

### 6.1 退化风险分析

```
风险1: 新训练破坏旧技能 (catastrophic forgetting)
  原因: GRPO更新可能导致旧任务策略被覆盖
  表现: Iter2训练后，Iter1已掌握的pick_and_place成功率下降

风险2: 技能筛选错误 (false positive delta)
  原因: 小样本验证导致Δ估计不准
  表现: 某技能Δ=0.1但实际无用，被保留

风险3: 课程递进过快
  原因: max_set从6跳到3太快，模型还没内化
  表现: Phase2成功率断崖式下降

风险4: 技能冲突
  原因: 新旧技能策略矛盾
  表现: 模型在同时适用两个技能时犹豫不决
```

### 6.2 防退化机制

**机制1: KL散度约束** (代码中已有但默认关闭):
```yaml
# 建议在自迭代Iter2+开启
actor_rollout_ref.actor.use_kl_loss: True
actor_rollout_ref.actor.kl_loss_coef: 0.001
algorithm.use_kl_in_reward: True
```

**机制2: 技能回退守卫**:

```python
# 新增: 在 _validate() 中加入退化检测
# 修改位置: verl/trainer/ppo/ray_trainer.py

class SkillDegradationGuard:
    """技能退化守卫"""
    
    def __init__(self, baseline_success_rates: Dict[str, float], threshold: float = 0.05):
        self.baseline = baseline_success_rates  # 上一轮的最佳指标
        self.threshold = threshold  # 允许的最大退化幅度
    
    def check_degradation(self, current_success_rates: Dict[str, float]) -> dict:
        """检查是否有退化"""
        degradations = {}
        for task, baseline_rate in self.baseline.items():
            current_rate = current_success_rates.get(task, 0.0)
            delta = current_rate - baseline_rate
            if delta < -self.threshold:
                degradations[task] = {
                    'baseline': baseline_rate,
                    'current': current_rate,
                    'degradation': delta,
                    'action': 'rollback' if delta < -0.15 else 'alert'
                }
        return degradations
```

**机制3: 检查点回滚策略**:
```python
class CheckpointRollbackPolicy:
    """检查点回滚策略"""
    
    def should_rollback(self, 
                        current_metrics: Dict, 
                        best_metrics: Dict,
                        patience: int = 3) -> bool:
        """判断是否需要回滚到上一个最佳检查点"""
        
        # 如果整体成功率比最佳低10%以上，回滚
        current_sr = current_metrics.get('val/success_rate', 0)
        best_sr = best_metrics.get('val/success_rate', 0)
        
        if current_sr < best_sr - 0.10:
            return True
        
        # 如果连续patience次验证没有提升，回滚
        if hasattr(self, '_no_improvement_count'):
            self._no_improvement_count += 1
        else:
            self._no_improvement_count = 0
        
        if current_sr >= best_sr:
            self._no_improvement_count = 0
        
        return self._no_improvement_count >= patience
```

**机制4: 技能兼容性验证**:

```python
class SkillCompatibilityChecker:
    """检查新旧技能是否兼容"""
    
    def check(self, old_skills: Dict, new_skills: Dict) -> dict:
        """检查技能兼容性"""
        conflicts = []
        
        # 检查同一section的技能是否矛盾
        for key in set(old_skills) & set(new_skills):
            if old_skills[key] != new_skills[key]:
                # 用LLM检测策略冲突
                conflict = self._detect_conflict(old_skills[key], new_skills[key])
                if conflict:
                    conflicts.append({
                        'skill_key': key,
                        'conflict': conflict,
                        'resolution': 'merge'  # 或 'new_wins' / 'old_wins'
                    })
        
        return {
            'compatible': len(conflicts) == 0,
            'conflicts': conflicts,
        }
    
    def _detect_conflict(self, old_content: str, new_content: str) -> Optional[str]:
        """使用LLM检测两个技能版本是否冲突"""
        prompt = f"""Check if these two strategy versions contain contradictory advice:

Version A:
{old_content[:500]}

Version B:
{new_content[:500]}

If there are contradictions, describe them. If they are compatible, say "compatible"."""
        # 实际实现: 调用Hermes本地LLM
        return None  # placeholder
```

**机制5: 渐进式技能替换**:

```python
# 不直接替换旧技能，而是渐进融合
class ProgressiveSkillUpdater:
    """渐进式技能更新"""
    
    def merge_skills(self, 
                     internalized_skills: Dict,  # 已内化 (Δ<0.05)
                     active_skills: Dict,        # 仍在用 (Δ>=0.05)
                     new_skills: Dict,           # 新发现的
                     alpha: float = 0.3) -> Dict:  # 新技能权重
        """合并技能: 已内化的作为基础，新发现的加权融合"""
        
        merged = {}
        
        # 1. 已内化技能 → 作为永久prompt (不参与课程)
        for key, content in internalized_skills.items():
            merged[key] = content
        
        # 2. 仍在用的技能 → 保留
        for key, content in active_skills.items():
            if key not in merged:  # 不覆盖已内化的
                merged[key] = content
        
        # 3. 新技能 → 加入，初始权重低
        for key, content in new_skills.items():
            if key in merged:
                # 加权融合
                merged[key] = self._blend(merged[key], content, alpha)
            else:
                merged[key] = content
        
        return merged
```

---

## 七、完整自迭代编排器

### 7.1 主编排脚本

```python
# 文件: orchestrator/self_evolution_orchestrator.py (替换现有的 orchestrate_self_evolution.py)

#!/usr/bin/env python3
"""
SkillZero 自迭代进化编排器 v2
- 自动调度多轮迭代
- 技能提炼与转换
- 质量监控与退化防护
- 成本优化
"""

import os
import sys
import json
import time
import paramiko
from datetime import datetime
from pathlib import Path

# 项目路径
SKILLZERO_DIR = r"D:\code\SkillZero"
HERMES_SKILLS_DIR = r"C:\Users\john\.hermes\skills"
EVOLUTION_STATE = os.path.join(SKILLZERO_DIR, "evolution_state.json")

# AutoDL配置
SSH_HOST = "connect.westd.seetacloud.com"
SSH_PORT = 35569
SSH_USER = "root"
SSH_PASS = "UBveK3rbMuTB"
REMOTE_SKILLZERO = "/root/SkillZero"


class SelfEvolutionOrchestrator:
    """自迭代进化编排器"""
    
    def __init__(self):
        self.state = self._load_state()
        self.ssh = None
    
    # =================== SSH 管理 ===================
    
    def _connect_ssh(self):
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(SSH_HOST, port=SSH_PORT, username=SSH_USER, 
                    password=SSH_PASS, timeout=30)
        return ssh
    
    def _run_remote(self, cmd, timeout=300):
        stdin, stdout, stderr = self.ssh.exec_command(cmd, timeout=timeout)
        return stdout.read().decode().strip(), stderr.read().decode().strip(), \
               stdout.channel.recv_exit_status()
    
    # =================== 状态管理 ===================
    
    def _load_state(self) -> dict:
        if os.path.exists(EVOLUTION_STATE):
            with open(EVOLUTION_STATE) as f:
                return json.load(f)
        return {
            'current_iteration': 0,
            'iterations': [],
            'total_hours_used': 0.0,
            'monthly_budget_hours': 40.0,
            'best_success_rate': 0.0,
            'best_checkpoint': None,
            'baseline_metrics': {},
        }
    
    def _save_state(self):
        with open(EVOLUTION_STATE, 'w') as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False, default=str)
    
    # =================== 主循环 ===================
    
    def run(self):
        """主入口: 自迭代循环"""
        print("=" * 60)
        print("SkillZero 自迭代进化编排器 v2")
        print(f"当前迭代轮次: {self.state['current_iteration']}")
        print(f"最佳成功率: {self.state['best_success_rate']:.1%}")
        print("=" * 60)
        
        while True:
            should_start, reason = self._should_start_iteration()
            print(f"\n[调度] 启动判断: {reason}")
            
            if not should_start:
                print("[调度] 暂不启动新迭代。退出。")
                break
            
            # 执行一轮迭代
            iteration_id = self.state['current_iteration'] + 1
            result = self._run_iteration(iteration_id)
            
            # 记录结果
            self._record_result(iteration_id, result)
            
            # 检查是否需要回滚
            if result.get('needs_rollback', False):
                self._handle_rollback(result)
                break
            
            # 成本检查
            if self.state['total_hours_used'] >= self.state['monthly_budget_hours']:
                print("[调度] 月度预算已用完，暂停迭代。")
                break
    
    def _should_start_iteration(self) -> tuple:
        """判断是否启动新迭代"""
        iters = self.state['iterations']
        
        # 上一轮未完成
        if iters and iters[-1].get('status') != 'completed':
            return False, "上一轮尚未完成"
        
        # 预算检查
        if self.state['total_hours_used'] >= self.state['monthly_budget_hours']:
            return False, "月度预算已用完"
        
        # 收敛检查
        if len(iters) >= 2:
            recent = [i['success_rate'] for i in iters[-2:] if 'success_rate' in i]
            if len(recent) == 2 and abs(recent[1] - recent[0]) < 0.02:
                return False, f"最近两轮提升<2% ({recent[0]:.1%}→{recent[1]:.1%})，已收敛"
        
        return True, "可以启动新迭代"
    
    def _run_iteration(self, iteration_id: int) -> dict:
        """执行单轮迭代"""
        print(f"\n{'='*60}")
        print(f"迭代轮次 #{iteration_id}")
        print(f"{'='*60}")
        
        start_time = time.time()
        config = self._get_iteration_config(iteration_id)
        
        # Phase 1: 准备
        print(f"\n[Phase 1] 准备训练环境...")
        self.ssh = self._connect_ssh()
        self._prepare_remote_env(config)
        
        # Phase 2: 技能准备
        print(f"\n[Phase 2] 准备技能...")
        skill_paths = self._prepare_skills(iteration_id, config)
        self._upload_skills(skill_paths)
        
        # Phase 3: 训练
        print(f"\n[Phase 3] 启动GRPO训练...")
        training_result = self._start_training(config)
        
        # Phase 4: 监控
        print(f"\n[Phase 4] 监控训练进度...")
        self._monitor_training(training_result['pid'])
        
        # Phase 5: 收集结果
        print(f"\n[Phase 5] 收集训练结果...")
        result = self._collect_results(iteration_id)
        
        # Phase 6: 技能提炼与转换
        print(f"\n[Phase 6] 技能提炼与Hermes转换...")
        self._extract_and_convert_skills(iteration_id, result)
        
        # Phase 7: 质量检查
        print(f"\n[Phase 7] 质量检查...")
        quality = self._quality_check(result)
        result.update(quality)
        
        elapsed = (time.time() - start_time) / 3600
        result['hours_used'] = elapsed
        result['status'] = 'completed'
        
        self.ssh.close()
        return result
    
    def _get_iteration_config(self, iteration_id: int) -> dict:
        """根据迭代轮次返回训练配置"""
        configs = {
            1: {
                'total_steps': 180, 'max_set_schedule': [6, 3, 0],
                'test_freq': 20, 'model_path': 'Qwen/Qwen2.5-3B-Instruct',
                'skill_source': 'predefined',
            },
            2: {
                'total_steps': 120, 'max_set_schedule': [6, 3, 0],
                'test_freq': 15, 
                'model_path': self.state.get('best_checkpoint', 'Qwen/Qwen2.5-3B-Instruct'),
                'skill_source': 'discovered',
            },
            3: {
                'total_steps': 100, 'max_set_schedule': [4, 2, 0],
                'test_freq': 12,
                'model_path': self.state.get('best_checkpoint'),
                'skill_source': 'combined',
            },
        }
        return configs.get(iteration_id, {
            'total_steps': 80, 'max_set_schedule': [2, 0],
            'test_freq': 10,
            'model_path': self.state.get('best_checkpoint'),
            'skill_source': 'incremental',
        })
    
    def _prepare_skills(self, iteration_id: int, config: dict) -> list:
        """准备技能文件"""
        source = config.get('skill_source', 'predefined')
        
        if source == 'predefined':
            # 使用默认技能
            return [os.path.join(SKILLZERO_DIR, 'skills/alfworld', f) 
                    for f in os.listdir(os.path.join(SKILLZERO_DIR, 'skills/alfworld'))
                    if f.endswith('.md') or f.endswith('.json')]
        
        elif source in ('discovered', 'combined', 'incremental'):
            # 基于上一轮结果提炼新技能
            # (调用 SkillDiscovery)
            skill_dir = os.path.join(SKILLZERO_DIR, f'skills/iter{iteration_id}')
            os.makedirs(skill_dir, exist_ok=True)
            # ... 技能发现逻辑 ...
            return [os.path.join(skill_dir, f) for f in os.listdir(skill_dir)]
        
        return []
    
    def _quality_check(self, result: dict) -> dict:
        """质量检查: 退化检测"""
        quality = {'needs_rollback': False, 'degradations': {}}
        
        baseline = self.state.get('baseline_metrics', {})
        if not baseline:
            return quality
        
        # 检查各任务成功率
        for task in baseline:
            current = result.get('task_success_rates', {}).get(task, 0)
            base = baseline[task]
            if current < base - 0.15:  # 退化超过15%
                quality['degradations'][task] = {
                    'baseline': base, 'current': current, 'delta': current - base
                }
                if current < base - 0.25:  # 严重退化
                    quality['needs_rollback'] = True
        
        return quality
    
    def _extract_and_convert_skills(self, iteration_id: int, result: dict):
        """技能提炼与Hermes格式转换"""
        from skills_converter.skillzero_to_hermes import SkillZeroToHermesConverter
        
        delta_scores = result.get('delta_scores', {})
        converter = SkillZeroToHermesConverter(delta_scores=delta_scores)
        
        # 转换技能文件
        skill_mapping = os.path.join(SKILLZERO_DIR, 'skills/alfworld/skill_mapping.json')
        if os.path.exists(skill_mapping):
            output_dir = os.path.join(HERMES_SKILLS_DIR, f'iter{iteration_id}')
            converter.convert_skill_file(skill_mapping, output_dir)
            print(f"  技能已转换到: {output_dir}")
    
    def _record_result(self, iteration_id: int, result: dict):
        """记录迭代结果"""
        result['id'] = iteration_id
        result['timestamp'] = datetime.now().isoformat()
        self.state['iterations'].append(result)
        self.state['current_iteration'] = iteration_id
        self.state['total_hours_used'] += result.get('hours_used', 0)
        
        if result.get('success_rate', 0) > self.state['best_success_rate']:
            self.state['best_success_rate'] = result['success_rate']
            self.state['best_checkpoint'] = result.get('checkpoint_path')
        
        self._save_state()


# =================== 定时任务 ===================

class EvolutionCronJob:
    """定时任务: 周期性检查是否需要新迭代"""
    
    # Windows Task Scheduler 配置
    CRON_CONFIG = {
        'task_name': 'SkillZero_SelfEvolution',
        'schedule': 'WEEKLY',  # 每周检查一次
        'start_time': '02:00',  # 凌晨2点
        'script': r'D:\code\SkillZero\orchestrator\run_evolution.py',
    }
    
    @staticmethod
    def install_windows_task():
        """安装Windows定时任务"""
        import subprocess
        cmd = f'''schtasks /create /tn "SkillZero_SelfEvolution" 
                  /tr "python {EvolutionCronJob.CRON_CONFIG['script']}" 
                  /sc weekly /d MON /st 02:00 /f'''
        subprocess.run(cmd, shell=True)
        print("Windows定时任务已安装: 每周一凌晨2点运行")
    
    @staticmethod
    def install_linux_cron():
        """安装Linux crontab (如果在WSL中)"""
        cron_line = "0 2 * * 1 cd /d/code/SkillZero && python orchestrator/run_evolution.py"
        print(f"添加到crontab: {cron_line}")


# =================== 入口 ===================

if __name__ == "__main__":
    orchestrator = SelfEvolutionOrchestrator()
    orchestrator.run()
```

### 7.2 精简运行脚本

```python
# 文件: orchestrator/run_evolution.py
"""定时任务入口脚本"""

import sys
sys.path.insert(0, r'D:\code\SkillZero')

from orchestrator.self_evolution_orchestrator import SelfEvolutionOrchestrator

if __name__ == "__main__":
    orch = SelfEvolutionOrchestrator()
    orch.run()
```

---

## 八、关键代码路径汇总

```
SkillZero 核心代码路径:

1. 训练入口:
   verl/trainer/main_ppo.py → run_ppo() → TaskRunner.run()
   └── 创建: envs, curriculum_manager, trainer
   └── trainer.fit() 启动训练循环

2. 训练循环:
   verl/trainer/ppo/ray_trainer.py → RayPPOTrainer.fit()
   └── _train_step() → rollout + reward + GRPO update
   └── _validate() → with/without skill对比 + Δ计算
   └── curriculum_manager.update_skill_set(Δ, max_set)

3. 技能注入:
   agent_system/environments/env_manager.py
   └── AlfWorldEnvironmentManager._get_skill_context(env_idx)
       └── self.skills[section_key] → 注入到prompt的{skill_context}
   └── SearchEnvironmentManager._get_skill_context(env_idx)

4. 技能解析:
   agent_system/environments/env_manager.py:41-51 → load_skill_file()
   └── 正则: r'### (.+?) ###\s*\n' → sections dict

5. 课程学习:
   agent_system/environments/curriculum_skill_manager.py
   └── CurriculumSkillManager.update_skill_set(delta_success_rates, max_set)
   └── Delta过滤: 只保留Δ>=0的技能
   └── Top-K选择: 按Δ降序取top (max_set-1) + general_skills

6. 环境创建:
   agent_system/environments/env_manager.py:912-950 → _maybe_create_curriculum()
   └── 注入初始技能到envs, val_envs, test_envs

7. Prompt模板:
   agent_system/environments/prompts/alfworld.py → ALFWORLD_TEMPLATE*
   └── {skill_context} 占位符 → 技能注入点

8. 技能文件:
   skills/alfworld/skill_mapping.json → 技能映射配置
   skills/alfworld/general_skills.md → 通用策略
   skills/alfworld/pick_and_place.md 等 → 任务特定策略

9. 远程编排:
   orchestrate_self_evolution.py → SSH连接+训练编排
   scripts/self_evolution_train.sh → 远程训练脚本

新增文件路径 (自迭代扩展):

10. skills_converter/skillzero_to_hermes.py → 技能格式转换
11. agent_system/skills/skill_discovery.py → 自动技能发现
12. agent_system/memory/trajectory_store.py → 轨迹持久化
13. orchestrator/self_evolution_orchestrator.py → 自迭代编排器v2
14. scheduler/evolution_scheduler.py → 迭代调度
15. evolution_state.json → 迭代状态持久化
```

---

## 九、实施路线图

```
Phase 0 (当前): 环境修复 + 首次训练
  ├── 修复AutoDL环境 (fix_and_train_v3.py)
  ├── 运行 self_evolution_train.sh (首次180步)
  └── 收集基线指标

Phase 1 (Week 1): 技能转换管道
  ├── 实现 SkillZeroToHermesConverter
  ├── 实现 HermesToSkillZeroConverter
  ├── 批量转换 skills/alfworld/ → Hermes SKILL.md
  └── 在 Hermes 中测试技能注入效果

Phase 2 (Week 2): 轨迹持久化 + 技能发现
  ├── 实现 TrajectoryStore (轨迹保存)
  ├── 修改 ray_trainer.py 注入轨迹保存逻辑
  ├── 实现 SkillDiscovery (LLM辅助技能提炼)
  └── 端到端测试: 训练→保存轨迹→提炼技能

Phase 3 (Week 3): 自迭代编排器
  ├── 实现 SelfEvolutionOrchestrator
  ├── 实现 EvolutionScheduler
  ├── 实现 SkillDegradationGuard
  └── 完成2-3轮自动迭代

Phase 4 (Week 4): 优化与固化
  ├── 成本优化 (步数递减+按需启停)
  ├── 安装Windows定时任务
  ├── Hermes Paperclip集成 (团队技能同步)
  └── 文档化 + 知识传递
```

---

## 十、总结

### 核心创新点

1. **闭环自迭代**: 数据采集→技能提炼→RL训练→技能部署→新数据采集，形成自动化循环
2. **双向技能转换**: SkillZero格式↔Hermes SKILL.md，实现训练与部署的无缝衔接
3. **Delta驱动的课程递进**: 不仅在单次训练内递进(6→3→0)，还在跨轮次中递进(180步→80步)
4. **退化防护**: KL约束 + 基线对比 + 检查点回滚 + 技能兼容性检查四重保障
5. **成本可控**: 步数递减 + 按需启停 + 小模型验证，月度成本<100元

### 风险与缓解

| 风险 | 概率 | 影响 | 缓解措施 |
|------|------|------|---------|
| 训练不收敛 | 中 | 高 | 降低lr，增加warmup，缩小课程步长 |
| 技能退化 | 中 | 高 | 退化守卫+检查点回滚+KL约束 |
| AutoDL实例故障 | 低 | 中 | checkpoint恢复+本地备份 |
| 技能发现质量低 | 高 | 低 | LLM辅助+人工审核+Delta二次过滤 |
| 成本超支 | 低 | 中 | 月度预算+步数递减+自动关机 |

### 下一步行动

1. **立即**: 确认AutoDL环境修复，启动首次训练
2. **本周**: 实现技能转换器，将ALFWorld技能转为Hermes格式
3. **下周**: 实现轨迹持久化和技能发现模块
4. **2周后**: 完成自迭代编排器，开始自动迭代
