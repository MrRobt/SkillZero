import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

def run(cmd, timeout=60):
    _, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# Create the final training script with all fixes applied
training_script = r'''#!/bin/bash
# ============================================================
# SkillZero 自迭代训练脚本 v4 (最终修复版)
# 修复: 去掉conda run, 修正Hydra参数名, 启用学术代理
# ============================================================
set -e

# Enable academic proxy for any model downloads
source /etc/network_turbo 2>/dev/null || true

source /root/miniconda/etc/profile.d/conda.sh
conda activate skillzero
cd /root/SkillZero

LOG_DIR="/root/SkillZero/log"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/self_evolution_v4_$(date +%Y%m%d_%H%M%S).log"

echo "============================================" | tee "$LOG"
echo "SkillZero GRPO Training v4" | tee -a "$LOG"
echo "Time: $(date)" | tee -a "$LOG"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)" | tee -a "$LOG"
echo "============================================" | tee -a "$LOG"

# ---- Verify environment ----
echo "" | tee -a "$LOG"
echo "[Step 0] Environment check..." | tee -a "$LOG"
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
print(f'GPU count: {torch.cuda.device_count()}')
for i in range(torch.cuda.device_count()):
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)}, {torch.cuda.get_device_properties(i).total_mem / 1024**3:.1f} GB')
try:
    import verl
    print(f'veRL: {verl.__version__}')
except: print('veRL: not found')
try:
    import alfworld
    print('ALFWorld: installed')
except: print('ALFWorld: not found')
print('Environment OK')
" | tee -a "$LOG"

# ---- Verify parquet data exists ----
echo "" | tee -a "$LOG"
echo "[Step 1] Verify data..." | tee -a "$LOG"
if [ ! -f "$HOME/data/verl-agent/text/train.parquet" ]; then
    echo "Creating parquet data..." | tee -a "$LOG"
    python3 << 'PYEOF'
import os, pandas as pd

train_size = 16
val_size = 256

def make_item(idx, split):
    return {
        "data_source": "text",
        "prompt": [{"role": "user", "content": ""}],
        "ability": "agent",
        "extra_info": {"split": split, "index": idx}
    }

out_dir = os.path.expanduser("~/data/verl-agent/text")
os.makedirs(out_dir, exist_ok=True)

pd.DataFrame([make_item(i, "train") for i in range(train_size)]).to_parquet(os.path.join(out_dir, "train.parquet"))
pd.DataFrame([make_item(i, "test") for i in range(val_size)]).to_parquet(os.path.join(out_dir, "test.parquet"))
print(f"Created: train={train_size}, test={val_size}")
PYEOF
fi
ls -la ~/data/verl-agent/text/ | tee -a "$LOG"

# ---- Verify ALFWorld data ----
echo "" | tee -a "$LOG"
echo "[Step 2] ALFWorld data check..." | tee -a "$LOG"
if [ -d "/root/.cache/alfworld" ]; then
    echo "ALFWorld data: FOUND" | tee -a "$LOG"
    find /root/.cache/alfworld -type f | head -5 | tee -a "$LOG"
else
    echo "ALFWorld data: NOT FOUND - downloading..." | tee -a "$LOG"
    source /etc/network_turbo 2>/dev/null || true
    timeout 300 alfworld-download -f 2>&1 | tail -5 | tee -a "$LOG"
fi

# ---- Launch SkillZero GRPO Training ----
echo "" | tee -a "$LOG"
echo "[Step 3] Starting SkillZero GRPO Training..." | tee -a "$LOG"
echo "Model: Qwen2.5-3B-Instruct, 2xGPU, text mode" | tee -a "$LOG"
echo "Algorithm: GRPO + Curriculum Learning [6,3,0]" | tee -a "$LOG"

export USE_SKILL=True
export SKILL_DIR="/root/SkillZero/skills/alfworld"
export HIGHLIGHT_CONFIGS='[Observation]:0,0,255;[Action]:255,0,0'

# Training parameters (optimized for 2x RTX 4090 48GB)
num_cpus_per_env_worker=0.1
train_data_size=16
val_data_size=128
group_size=8

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$HOME/data/verl-agent/text/train.parquet \
    data.val_files=$HOME/data/verl-agent/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=5120 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=False \
    data.truncation=right \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-3B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.max_model_len=4096 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.do_sample=True \
    actor_rollout_ref.rollout.n=$group_size \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    env.env_name=alfworld/AlfredTWEnv \
    env.use_skill=True \
    env.curriculum_learning.enable=True \
    env.curriculum_learning.max_set_schedule=[6,3,0] \
    env.curriculum_learning.skill_mapping_file=$SKILL_DIR/skill_mapping.json \
    env.seed=0 \
    env.max_steps=50 \
    env.history_length=50 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    ocr.use_ocr=False \
    trainer.critic_warmup=0 \
    trainer.logger='[console]' \
    trainer.project_name=SkillZero_alfworld \
    trainer.experiment_name=skillzero_text_3b_2gpu_v4 \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_training_steps=180 \
    2>&1 | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "============================================" | tee -a "$LOG"
echo "Training COMPLETED at $(date)" | tee -a "$LOG"
echo "Log: $LOG" | tee -a "$LOG"
echo "============================================" | tee -a "$LOG"

# Mark completion
echo "COMPLETED at $(date)" > /root/SkillZero/TRAINING_DONE
'''

# Upload script
sftp = ssh.open_sftp()
with sftp.open('/root/train_v4.sh', 'w') as f:
    f.write(training_script)
sftp.close()

run("chmod +x /root/train_v4.sh")

# Kill any previous pipeline
run("pkill -f pipeline_v3 2>/dev/null; pkill -f 'verl.trainer' 2>/dev/null", timeout=10)

# Launch in nohup
out, _ = run("nohup bash /root/train_v4.sh > /root/train_v4_stdout.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"Training v4 launched! PID={pid}")

time.sleep(10)

# Check if still running
out, _ = run(f"ps -p {pid} --no-headers 2>/dev/null")
if out:
    print(f"Process RUNNING! PID={pid}")
else:
    # Check early log
    out, _ = run("tail -30 /root/train_v4_stdout.log 2>/dev/null; echo ---; tail -30 /root/SkillZero/log/self_evolution_v4_*.log 2>/dev/null | tail -30")
    print(f"Process may have exited:\n{out}")

# Quick GPU check
gpu, _ = run("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null")
print(f"\nGPU status:\n{gpu}")

ssh.close()
