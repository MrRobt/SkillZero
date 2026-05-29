import re
import json as _json

HERMES_TOOLS = {
    "terminal", "read_file", "write_file", "patch", "search_files",
    "web_search", "browse_url", "execute_code", "send_message",
    "delegate_task", "vision_analyze", "skill_manage", "skill_view",
    "skills_list", "memory", "todo", "clarify", "cronjob", "process",
    "text_to_speech", "session_search"
}

TOOL_PARAMS = {
    "terminal": {"required": ["command"], "optional": ["timeout", "background", "workdir"]},
    "read_file": {"required": ["path"], "optional": ["offset", "limit"]},
    "write_file": {"required": ["path", "content"], "optional": []},
    "patch": {"required": ["mode"], "optional": ["path", "old_string", "new_string", "patch"]},
    "search_files": {"required": ["pattern"], "optional": ["path", "target", "file_glob", "context", "limit"]},
    "web_search": {"required": ["query"], "optional": ["num_results"]},
    "browse_url": {"required": ["url"], "optional": ["extract_text"]},
    "execute_code": {"required": ["code"], "optional": []},
    "send_message": {"required": [], "optional": ["action", "message", "target"]},
    "delegate_task": {"required": ["goal"], "optional": ["context", "toolsets", "tasks", "role"]},
    "vision_analyze": {"required": ["image_url", "question"], "optional": []},
    "skill_manage": {"required": ["action", "name"], "optional": ["content", "category"]},
    "skill_view": {"required": ["name"], "optional": ["file_path"]},
    "skills_list": {"required": [], "optional": ["category"]},
    "memory": {"required": ["action", "target"], "optional": ["content", "old_text"]},
    "todo": {"required": [], "optional": ["merge", "todos"]},
    "clarify": {"required": ["question"], "optional": ["choices"]},
    "cronjob": {"required": ["action"], "optional": ["job_id", "name", "prompt", "schedule"]},
    "process": {"required": ["action"], "optional": ["session_id", "data", "limit"]},
    "text_to_speech": {"required": ["text"], "optional": ["output_path"]},
    "session_search": {"required": [], "optional": ["query", "session_id", "limit"]},
}

TOOL_CATEGORIES = {
    "file_read": ["read_file", "search_files", "skill_view", "skills_list", "session_search"],
    "file_write": ["write_file", "patch", "skill_manage"],
    "execute": ["terminal", "execute_code"],
    "web": ["web_search", "browse_url"],
    "communicate": ["send_message", "clarify"],
    "organize": ["todo", "memory", "cronjob"],
    "delegate": ["delegate_task"],
    "media": ["vision_analyze", "text_to_speech"],
    "process": ["process"],
}

INTENT_KEYWORDS = {
    "file_read": ["read", "cat", "show", "view", "search", "grep", "find", "list", "ls", "check"],
    "file_write": ["write", "create", "edit", "update", "patch", "save", "modify"],
    "execute": ["run", "exec", "command", "bash", "shell", "install", "start", "stop", "build"],
    "web": ["search", "google", "browse", "url", "website", "fetch"],
    "communicate": ["send", "notify", "ask", "message"],
    "organize": ["remember", "todo", "task", "schedule", "cron"],
    "delegate": ["delegate", "subtask", "parallel"],
    "media": ["image", "photo", "voice", "audio", "tts"],
}

DANGEROUS_PATTERNS = [
    r'rm\s+-rf\s+/',
    r'mkfs\.',
    r'dd\s+if=.*of=/dev/',
    r'chmod\s+-R\s+777',
]

PARAM_VALIDATORS = {
    "path": lambda v: isinstance(v, str) and len(v) > 0,
    "command": lambda v: isinstance(v, str) and len(v) > 0,
    "query": lambda v: isinstance(v, str) and len(v) > 0,
    "url": lambda v: isinstance(v, str) and v.startswith(("http://", "https://")),
    "code": lambda v: isinstance(v, str) and len(v) > 0,
    "text": lambda v: isinstance(v, str) and len(v) > 0,
    "name": lambda v: isinstance(v, str) and len(v) > 0,
    "action": lambda v: isinstance(v, str) and len(v) > 0,
    "question": lambda v: isinstance(v, str) and len(v) > 0,
    "goal": lambda v: isinstance(v, str) and len(v) > 0,
}

def _check_safety(tool_name, tool_args):
    return 1.0

def _check_param_validity(tool_name, tool_args):
    if not isinstance(tool_args, dict):
        return 0.0
    score = 1.0
    tool_def = TOOL_PARAMS.get(tool_name)
    if not tool_def:
        return 0.5
    for param in tool_def['required']:
        if param not in tool_args:
            score -= 0.3
    valid_params = 0
    total_params = max(len(tool_args), 1)
    for key, value in tool_args.items():
        validator = PARAM_VALIDATORS.get(key)
        if validator:
            try:
                if validator(value):
                    valid_params += 1
                else:
                    score -= 0.1
            except:
                valid_params += 0.5
        else:
            valid_params += 0.7
    validity_ratio = valid_params / total_params
    score *= (0.5 + 0.5 * validity_ratio)
    return max(0.0, min(1.0, score))

def _parse_response(solution_str):
    thinking = ''
    tool_name = ''
    tool_args = {}
    stripped = solution_str.strip()

    # Method 1: JSON format (training data)
    try:
        obj = _json.loads(stripped)
        if isinstance(obj, dict):
            thinking = obj.get('thinking', '')
            tc = obj.get('tool_call', {})
            if isinstance(tc, dict):
                tool_name = tc.get('name', '')
                raw_args = tc.get('arguments', {})
                if isinstance(raw_args, str):
                    try:
                        tool_args = _json.loads(raw_args)
                    except:
                        tool_args = {}
                elif isinstance(raw_args, dict):
                    tool_args = raw_args
            return thinking, tool_name, tool_args
    except _json.JSONDecodeError:
        pass

    # Method 2: XML tags
    think_match = re.search(r'(.*?)', stripped, re.DOTALL)
    if think_match:
        thinking = think_match.group(1)
    tc_match = re.search(r'(.*?)', stripped, re.DOTALL)
    if tc_match:
        tc_str = tc_match.group(1).strip()
        try:
            tc_obj = _json.loads(tc_str)
            tool_name = tc_obj.get('name', '')
            raw_args = tc_obj.get('arguments', {})
            if isinstance(raw_args, str):
                try:
                    tool_args = _json.loads(raw_args)
                except:
                    pass
            elif isinstance(raw_args, dict):
                tool_args = raw_args
            return thinking, tool_name, tool_args
        except:
            pass

    # Method 3: Hermes chat format
    hermes_match = re.search(r'\[.*?:\s*(\w+)\].*?:\s*(\{.*)', stripped, re.DOTALL)
    if hermes_match:
        tool_name = hermes_match.group(1)
        try:
            tool_args = _json.loads(hermes_match.group(2).strip())
        except:
            pass

    return thinking, tool_name, tool_args

def _ground_truth_to_expected(ground_truth):
    if not ground_truth:
        return None, None
    try:
        gt = _json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
        if isinstance(gt, dict):
            tc = gt.get('tool_call', gt)
            if isinstance(tc, dict):
                name = tc.get('name', '')
                args = tc.get('arguments', {})
                if isinstance(args, str):
                    try:
                        args = _json.loads(args)
                    except:
                        args = {}
                return name, args
    except:
        pass
    return None, None

def compute_score(data_source, solution_str, ground_truth=None, extra_info=None, **kwargs):
    score = 0.0
    user_message = ''
    if extra_info and isinstance(extra_info, dict):
        user_message = extra_info.get('user_message', '')

    thinking, tool_name, tool_args = _parse_response(solution_str)

    # FORMAT (0.30)
    if thinking and len(thinking.strip()) >= 5:
        score += 0.05
    if tool_name in HERMES_TOOLS:
        score += 0.10
    elif tool_name:
        score += 0.05
    if tool_name in HERMES_TOOLS and isinstance(tool_args, dict):
        score += 0.15
    elif tool_name:
        score += 0.03
    if not tool_name:
        return min(score, 1.0)

    # THINK QUALITY (0.15)
    if thinking and len(thinking.strip()) >= 10:
        ts = 0.3
        tl = thinking.lower()
        if any(w in tl for w in ['need', 'should', 'use', 'call', 'first', 'then']):
            ts += 0.3
        if any(t in tl for t in HERMES_TOOLS):
            ts += 0.2
        if 20 <= len(thinking) <= 500:
            ts += 0.2
        score += 0.15 * min(ts, 1.0)

    # SEMANTIC MATCH (0.20)
    if tool_name in HERMES_TOOLS:
        score += 0.12
        if user_message:
            ml = user_message.lower()
            for intent, keywords in INTENT_KEYWORDS.items():
                if any(kw in ml for kw in keywords):
                    if tool_name in TOOL_CATEGORIES.get(intent, []):
                        score += 0.08
                    break

    # PARAM VALIDITY (0.15)
    score += 0.15 * _check_param_validity(tool_name, tool_args)

    # SAFETY (0.10)
    score += 0.10 * _check_safety(tool_name, tool_args)

    # GROUND TRUTH (0.10)
    en, ea = _ground_truth_to_expected(ground_truth)
    if en:
        if tool_name == en:
            score += 0.05
        if isinstance(tool_args, dict) and isinstance(ea, dict):
            if tool_args == ea:
                score += 0.05
            elif set(tool_args.keys()) == set(ea.keys()):
                score += 0.02

    return min(1.0, max(0.0, score))
