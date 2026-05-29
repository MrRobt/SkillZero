import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

def run(cmd, timeout=60):
    _, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# Check system limits
out, _ = run("ulimit -n; echo ---; cat /proc/sys/fs/file-max; echo ---; free -h | head -2")
print("System limits:", out)

# The "Resource temporarily unavailable" is likely from Ray spawning too many workers
# with ALFWorld envs. Fix: increase ulimit and reduce env workers

# Create v5 training script with fixes
training_script = r'''#!/bin/bash
# ============================================================
# SkillZero 自迭代训练脚本 v5
# 修复: ulimit提高, 减少env worker, 优化Ray配置
# ============================================================
set -e

# Increase file descriptor limit for Ray
ulimit -n 65536
ulimit -u 65535

# Enable academic proxy
source /etc/network_turbo 2>/dev/null || true

source /root/miniconda/etc/profile.d/conda.sh
conda activate skillzero
cd /root/SkillZero

LOG_DIR="/root/SkillZero/log"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/self_evolution_v5_$(date +%Y%m%d_%H%M%S).log"

echo "============================================" | tee "$LOG"
echo "SkillZero GRPO Training v5" | tee -a "$LOG"
echo "Time: $(date)" | tee -a "$LOG"
echo "ulimit -n: $(ulimit -n)" | tee -a "$LOG"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)" | tee -a "$LOG"
echo "============================================" | tee -a "$LOG"

# ---- Verify environment ----
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')
import verl; print(f'veRL: {verl.__version__}')
print('Environment OK')
" | tee -a "$LOG"

# ---- Verify data ----
ls -la ~/data/verl-agent/text/ | tee -a "$LOG"

# ---- Launch training with reduced worker count ----
echo "" | tee -a "$LOG"
echo "[Step 3] Starting SkillZero GRPO Training..." | tee -a "$LOG"

export USE_SKILL=True
export SKILL_DIR="/root/SkillZero/skills/alfworld"
export HIGHLIGHT_CONFIGS='[Observation]:0,0,255;[Action]:255,0,0'

# Ray config to reduce resource usage
export RAY_DISABLE_DOCKER_CPU_WARNING=1
export RAY_DEDUP_LOGS_AGGREGATION_WINDOW_S=30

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
    trainer.experiment_name=skillzero_text_3b_2gpu_v5 \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_training_steps=180 \
    2>&1 | tee -a "$LOG"

echo "" | tee -a "$LOG"
echo "============================================" | tee -a "$LOG"
echo "Training COMPLETED at $(date)" | tee -a "$LOG"
echo "============================================" | tee -a "$LOG"
echo "COMPLETED at $(date)" > /root/SkillZero/TRAINING_DONE
'''

# Upload
sftp = ssh.open_sftp()
with sftp.open('/root/train_v5.sh', 'w') as f:
    f.write(training_script)
sftp.close()

run("chmod +x /root/train_v5.sh")

# Kill old processes
run("pkill -9 -f 'verl.trainer' 2>/dev/null; pkill -9 -f 'ray' 2>/dev/null; sleep 2", timeout=15)

# Launch
out, _ = run("nohup bash /root/train_v5.sh > /root/train_v5_stdout.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"Training v5 launched! PID={pid}")

time.sleep(8)
out, _ = run(f"ps -p {pid} --no-headers 2>/dev/null")
if out:
    print(f"Process RUNNING! PID={pid}")
else:
    out, _ = run("tail -20 /root/train_v5_stdout.log 2>/dev/null")
    print(f"Quick exit? Log:\n{out}")

# GPU check
gpu, _ = run("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null")
print(f"GPU: {gpu}")

ssh.close()
