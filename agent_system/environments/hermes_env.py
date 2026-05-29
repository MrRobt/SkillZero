
# Hermes Environment for verl GRPO training
# Reads prompts from parquet data, computes rewards from response format

import re
import json
import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from collections import defaultdict

# Known Hermes tools
HERMES_TOOLS = {
    "terminal", "read_file", "write_file", "patch", "search_files",
    "web_search", "browse_url", "execute_code", "send_message",
    "delegate_task", "vision_analyze", "skill_manage", "skill_view",
    "skills_list", "memory", "todo", "clarify", "cronjob", "process",
    "text_to_speech", "session_search"
}


def compute_hermes_reward(response: str, expected_tool: str = None, expected_args: dict = None) -> float:
    """
    Compute reward for a Hermes tool call response.
    
    Reward structure (total 1.0):
    - <think> tags present: +0.2
    - <tool_call> tags present: +0.2
    - Valid JSON in tool_call: +0.15
    - Known tool name: +0.1
    - Arguments is dict: +0.1
    - Correct tool name: +0.15
    - Matching arguments: +0.1
    """
    score = 0.0
    
    # 1. Has <think> tags (0.2)
    has_think = bool(re.search(r".*?", response, re.DOTALL))
    if has_think:
        score += 0.2
    
    # 2. Has <tool_call> tags (0.2)
    has_tool_call = bool(re.search(r".*?", response, re.DOTALL))
    if has_tool_call:
        score += 0.2
    
    if not has_tool_call:
        return min(score, 1.0)
    
    # 3. Parse tool call JSON (0.15)
    tool_call_match = re.search(r".*?", response, re.DOTALL)
    if tool_call_match:
        tool_call_str = tool_call_match.group(1).strip()
        try:
            tool_call = json.loads(tool_call_str)
            score += 0.15
            
            tool_name = tool_call.get("name", "")
            tool_args = tool_call.get("arguments", {})
            
            # 4. Known tool (0.1)
            if tool_name in HERMES_TOOLS:
                score += 0.1
            
            # 5. Valid arguments (0.1)
            if isinstance(tool_args, dict):
                score += 0.1
            
            # 6. Correct tool name (0.15)
            if expected_tool and tool_name == expected_tool:
                score += 0.15
            
            # 7. Arguments match (0.1)
            if expected_args and isinstance(tool_args, dict):
                if tool_args == expected_args:
                    score += 0.1
                else:
                    # Partial credit: same keys
                    if isinstance(expected_args, dict):
                        expected_keys = set(expected_args.keys())
                        actual_keys = set(tool_args.keys())
                        if expected_keys == actual_keys:
                            score += 0.05
                            
        except json.JSONDecodeError:
            pass
    
    return min(score, 1.0)


def hermes_projection(text_actions: List[str]) -> Tuple[List[str], List[int]]:
    """
    Extract tool calls from model responses.
    
    Returns:
        actions: List of extracted action strings (the raw response)
        valids: List of validity flags (1 if valid tool call, 0 otherwise)
    """
    actions = []
    valids = []
    
    for text in text_actions:
        actions.append(text)
        
        # Check if response has valid tool_call format
        has_tool_call = bool(re.search(r".*?", text, re.DOTALL))
        if not has_tool_call:
            valids.append(0)
            continue
        
        tool_call_match = re.search(r".*?", text, re.DOTALL)
        if not tool_call_match:
            valids.append(0)
            continue
        
        try:
            tool_call = json.loads(tool_call_match.group(1).strip())
            tool_name = tool_call.get("name", "")
            tool_args = tool_call.get("arguments", {})
            
            # Valid if: known tool + args is dict
            if tool_name in HERMES_TOOLS and isinstance(tool_args, dict):
                valids.append(1)
            else:
                valids.append(0)
        except json.JSONDecodeError:
            valids.append(0)
    
    return actions, valids


class HermesEnvironmentManager:
    """
    Environment manager for Hermes tool-calling GRPO training.
    
    Reads prompts from parquet data, computes rewards from response format.
    Single-step episodes (no multi-turn interaction).
    """
    
    def __init__(self, prompts: List[List[Dict]], data_sources: List[str],
                 expected_tools: List[str] = None, expected_args_list: List[dict] = None,
                 config=None):
        """
        Args:
            prompts: List of chat message lists (each is a conversation)
            data_sources: List of data source strings
            expected_tools: List of expected tool names (for reward computation)
            expected_args_list: List of expected arguments dicts (for reward computation)
            config: Optional config
        """
        self.prompts = prompts
        self.data_sources = data_sources
        self.expected_tools = expected_tools or [None] * len(prompts)
        self.expected_args_list = expected_args_list or [None] * len(prompts)
        self.config = config
        self.batch_size = len(prompts)
        self.current_idx = 0
        self.active_masks = [True] * self.batch_size
        
        # For OCR compatibility (not used but required by interface)
        self.ocr_tool = None
        self.ocr_time = 0
    
    def reset(self, **kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        """Reset environment and return initial observations."""
        self.current_idx = 0
        self.active_masks = [True] * self.batch_size
        
        # Build text observations from prompts
        text_obs = []
        for i, messages in enumerate(self.prompts):
            # Convert messages to a single prompt string
            # Use the last user message as the observation
            user_msg = ""
            for msg in reversed(messages):
                if isinstance(msg, dict) and msg.get("role") == "user":
                    user_msg = msg.get("content", "")
                    break
            text_obs.append(user_msg)
        
        infos = [{"data_source": ds} for ds in self.data_sources]
        
        return {'text': text_obs, 'image': None, 'anchor': text_obs}, infos
    
    def step(self, text_actions: List[str]) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, List[Dict]]:
        """
        Process model responses and compute rewards.
        
        Args:
            text_actions: List of model response strings
            
        Returns:
            observations: Next observations (empty for single-step)
            rewards: Reward values
            dones: Done flags (all True for single-step)
            infos: Additional info
        """
        # Compute rewards
        rewards = []
        for i, action in enumerate(text_actions):
            expected_tool = self.expected_tools[i] if i < len(self.expected_tools) else None
            expected_args = self.expected_args_list[i] if i < len(self.expected_args_list) else None
            reward = compute_hermes_reward(action, expected_tool, expected_args)
            rewards.append(reward)
        
        rewards = np.array(rewards, dtype=np.float32)
        dones = np.array([True] * len(text_actions))  # Single-step episodes
        
        # Extract validity
        _, valids = hermes_projection(text_actions)
        
        infos = []
        for i in range(len(text_actions)):
            infos.append({
                "data_source": self.data_sources[i] if i < len(self.data_sources) else "hermes_tool",
                "is_action_valid": np.array(valids[i]),
                "episode_rewards": rewards[i],
                "episode_lengths": 1,  # Single-step
            })
        
        # Empty observations for next step (episodes are done)
        empty_obs = [''] * len(text_actions)
        
        return {'text': empty_obs, 'image': None, 'anchor': empty_obs}, rewards, dones, infos
    
    # Compatibility methods for verl interface
    def set_use_skill(self, use_skill):
        pass
    
    def update_skills(self, skills):
        pass
    
    @property
    def get_admissible_commands(self):
        """Compatibility with ALFWorld interface."""
        return None
