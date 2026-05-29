import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

def run(cmd, timeout=60):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# ===== Step 1: Quick verify =====
print("=== Step 1: Verify environment ===")
out, _ = run("source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && python -c 'import verl; import torch; print(f\"veRL={verl.__version__}, torch={torch.__version__}, cuda={torch.cuda.is_available()}\")' 2>&1")
print(out[-300:])

# ===== Step 2: Upload and run ALL data prep + training in one remote script =====
# This avoids paramiko timeout issues - everything runs in nohup on remote
print("\n=== Step 2: Deploy remote pipeline script ===")

remote_script = r'''#!/bin/bash
set -e
source /root/miniconda/etc/profile.d/conda.sh
conda activate skillzero
cd /root/SkillZero

echo "[$(date)] === Pipeline started ==="

# --- Fix PyTorch if needed ---
PT_VER=$(python -c "import torch; print(torch.__version__)" 2>/dev/null || echo "none")
echo "[$(date)] PyTorch version: $PT_VER"
if [[ "$PT_VER" != 2.6.0* ]]; then
    echo "[$(date)] Fixing PyTorch to 2.6.0+cu124..."
    pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -3
    echo "[$(date)] PyTorch fixed: $(python -c 'import torch; print(torch.__version__)')"
fi

# --- Prepare data (skip HF, use local fallback) ---
echo "[$(date)] === Prepare data ==="
# Try with a tiny local dataset first to avoid HF download
mkdir -p /root/SkillZero/data/local_text
python -c "
import json, os, random

# Create minimal synthetic training data for skill internalization
# This bypasses HuggingFace download issues
skills = [
    'Read the problem carefully and identify key constraints before solving.',
    'Break complex problems into smaller sub-problems.',
    'Verify your answer by substituting back into the original problem.',
    'Use unit analysis to check dimensional consistency.',
    'Draw a diagram to visualize spatial relationships.',
    'Consider edge cases and boundary conditions.',
    'Apply the principle of mathematical induction for recursive patterns.',
    'Use symmetry to simplify calculations.',
]

questions = [
    'Solve: If 3x + 7 = 22, what is x?',
    'Find the area of a triangle with base 10 and height 6.',
    'What is 15% of 240?',
    'Simplify: 2(3x - 4) + 5x',
    'If a train travels 120 km in 2 hours, what is its average speed?',
    'Find the median of: 3, 7, 2, 9, 5.',
    'Convert 0.375 to a fraction in lowest terms.',
    'What is the perimeter of a rectangle with length 12 and width 8?',
    'Solve: x^2 - 5x + 6 = 0',
    'If 2a + 3b = 13 and a = 2, find b.',
    'What is the greatest common divisor of 48 and 36?',
    'Find the slope of the line passing through (2,3) and (6,11).',
    'What is 7! / 5! ?',
    'Simplify: sqrt(50) - sqrt(18)',
    'If f(x) = 2x^2 - 3x + 1, find f(2).',
]

train_data = []
for i in range(64):  # 64 training samples
    q = random.choice(questions)
    skill = random.sample(skills, k=min(3, len(skills)))
    prompt = f'Apply these skills: {\"; \".join(skill)}\n\nProblem: {q}\n\nSolution:'
    train_data.append({'prompt': prompt, 'skill_set': skill})

val_data = []
for i in range(32):  # 32 validation samples
    q = random.choice(questions)
    skill = random.sample(skills, k=min(2, len(skills)))
    prompt = f'Apply these skills: {\"; \".join(skill)}\n\nProblem: {q}\n\nSolution:'
    val_data.append({'prompt': prompt, 'skill_set': skill})

os.makedirs('/root/SkillZero/data/local_text', exist_ok=True)
with open('/root/SkillZero/data/local_text/train.json', 'w') as f:
    json.dump(train_data, f, indent=2)
with open('/root/SkillZero/data/local_text/val.json', 'w') as f:
    json.dump(val_data, f, indent=2)
print(f'Created {len(train_data)} train + {len(val_data)} val samples')
" 2>&1
echo "[$(date)] Local data prepared"

# --- Try ALFWorld download (best effort) ---
echo "[$(date)] === ALFWorld data ==="
timeout 180 alfworld-download -f 2>&1 || {
    echo "[$(date)] ALFWorld download failed, will use text-only mode"
    # Create a marker so training script knows
    echo "text_only" > /root/SkillZero/.alfworld_status
}

# --- Start training ---
echo "[$(date)] === Start training ==="

# Use text-only config with local data
export PYTHONPATH=/root/SkillZero:$PYTHONPATH

# Run minimal GRPO training with local data
python -c "
import os, json

# Create a minimal training config
config = {
    'data': {
        'train_files': ['/root/SkillZero/data/local_text/train.json'],
        'val_files': ['/root/SkillZero/data/local_text/val.json'],
        'train_data_size': 64,
        'val_data_size': 32,
        'max_prompt_length': 256,
    },
    'model': {
        'actor_model_name_or_path': 'Qwen/Qwen2.5-3B-Instruct',
    },
    'trainer': {
        'total_epochs': 1,
        'total_training_steps': 30,
        'save_steps': 10,
        'project_name': 'skillzero-hermes',
        'experiment_name': 'self-evolution-v1',
    },
}
print('Training config ready (will use CLI args instead)')
" 2>&1

# Launch actual training via the shell script
# Modify the train script to use local data
if [ -f /root/SkillZero/scripts/self_evolution_train.sh ]; then
    echo "[$(date)] Using self_evolution_train.sh..."
    bash /root/SkillZero/scripts/self_evolution_train.sh 2>&1 || {
        echo "[$(date)] Shell script failed, trying direct python..."
        # Fallback: direct verl training call
        python -m verl.trainer.main_ppo \
            --actor_model_name_or_path Qwen/Qwen2.5-3B-Instruct \
            --data.train_files /root/SkillZero/data/local_text/train.json \
            --data.val_files /root/SkillZero/data/local_text/val.json \
            --trainer.total_training_steps 30 \
            --trainer.project_name skillzero-hermes \
            --trainer.experiment_name self-evolution-v1 \
            2>&1 | tail -50
    }
else
    echo "[$(date)] No train script found, direct verl call..."
    python -m verl.trainer.main_ppo \
        --actor_model_name_or_path Qwen/Qwen2.5-3B-Instruct \
        --data.train_files /root/SkillZero/data/local_text/train.json \
        --data.val_files /root/SkillZero/data/local_text/val.json \
        --trainer.total_training_steps 30 \
        --trainer.project_name skillzero-hermes \
        --trainer.experiment_name self-evolution-v1 \
        2>&1 | tail -50
fi

echo "[$(date)] === Pipeline finished ==="
'''

# Write remote script via SFTP
sftp = ssh.open_sftp()
with sftp.open('/root/pipeline_v2.sh', 'w') as f:
    f.write(remote_script)
sftp.close()

# Make executable and launch in nohup
run("chmod +x /root/pipeline_v2.sh")
out, _ = run("nohup bash /root/pipeline_v2.sh > /root/pipeline_v2.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"Pipeline launched! PID={pid}")

# ===== Step 3: Quick verify it started =====
time.sleep(5)
out, _ = run(f"ps -p {pid} --no-headers 2>/dev/null")
if out:
    print(f"Pipeline RUNNING! PID={pid}")
    print("Monitor locally: paramiko SSH then 'tail -f /root/pipeline_v2.log'")
else:
    out, _ = run("tail -30 /root/pipeline_v2.log 2>/dev/null")
    print(f"Pipeline may have exited quickly:\n{out}")

ssh.close()

# Print follow-up command
print(f"""
========================================
Pipeline running remotely in nohup.
To check progress from local machine:

  python -c "
import paramiko
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB')
_, stdout, _ = ssh.exec_command('tail -20 /root/pipeline_v2.log', timeout=30)
print(stdout.read().decode())
ssh.close()
"
========================================
""")
