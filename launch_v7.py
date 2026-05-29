import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30, banner_timeout=30)

def run(cmd, timeout=60):
    _, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# Kill old processes
run("pkill -9 -f verl 2>/dev/null; pkill -9 -f ray 2>/dev/null; ray stop --force 2>/dev/null", timeout=15)

# Upload a comprehensive fix+train script that runs entirely in nohup
script = """#!/bin/bash
# === SkillZero Complete Fix + Train v7 ===
# Fixes: vLLM compat, Ray workers, ulimit

ulimit -n 65536 2>/dev/null || true
source /etc/network_turbo 2>/dev/null || true
source /root/miniconda/etc/profile.d/conda.sh
conda activate skillzero

LOG="/root/train_v7.log"
echo "[$(date)] Starting v7 pipeline" > $LOG

# Step 1: Fix vLLM compatibility with PyTorch 2.6
echo "[$(date)] Upgrading vLLM for PyTorch 2.6 compatibility..." >> $LOG
pip install vllm==0.8.5 --no-deps -q 2>&1 >> $LOG || true
# If 0.8.5 doesn't work with verl, try installing with deps
pip install vllm==0.8.5 -q 2>&1 | tail -5 >> $LOG

# Verify vLLM
python3 -c "import vllm; print(f'vLLM: {vllm.__version__}')" 2>&1 >> $LOG

# Step 2: If vLLM still broken, try alternative approach - downgrade PyTorch
PYTORCH_OK=$(python3 -c "
try:
    import vllm
    from vllm import LLM
    print('OK')
except Exception as e:
    print(f'FAIL: {e}')
" 2>&1)
echo "[$(date)] vLLM check: $PYTORCH_OK" >> $LOG

if echo "$PYTORCH_OK" | grep -q FAIL; then
    echo "[$(date)] vLLM incompatible, trying PyTorch 2.5.1+cu124..." >> $LOG
    pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124 -q 2>&1 | tail -3 >> $LOG
    python3 -c "import torch; print(f'PyTorch: {torch.__version__}')" 2>&1 >> $LOG
    pip install vllm==0.6.6 -q 2>&1 | tail -5 >> $LOG
    python3 -c "import vllm; print(f'vLLM: {vllm.__version__}')" 2>&1 >> $LOG
fi

# Step 3: Verify all imports
echo "[$(date)] Verifying all imports..." >> $LOG
python3 -c "
import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')
import vllm; print(f'vLLM: {vllm.__version__}')
import verl; print(f'veRL: {verl.__version__}')
import alfworld; print('ALFWorld: OK')
print('ALL IMPORTS OK')
" 2>&1 >> $LOG

# Step 4: Start training
echo "[$(date)] Starting training..." >> $LOG

export USE_SKILL=True
export SKILL_DIR="/root/SkillZero/skills/alfworld"
export HIGHLIGHT_CONFIGS='[Observation]:0,0,255;[Action]:255,0,0'
export RAY_DISABLE_DOCKER_CPU_WARNING=1

cd /root/SkillZero

python3 -m verl.trainer.main_ppo \\
    algorithm.adv_estimator=grpo \\
    data.train_files=$HOME/data/verl-agent/text/train.parquet \\
    data.val_files=$HOME/data/verl-agent/text/test.parquet \\
    data.train_batch_size=16 \\
    data.val_batch_size=16 \\
    data.max_prompt_length=5120 \\
    data.max_response_length=512 \\
    data.filter_overlong_prompts=False \\
    data.truncation=right \\
    data.return_raw_chat=True \\
    actor_rollout_ref.model.path=Qwen/Qwen2.5-3B-Instruct \\
    actor_rollout_ref.actor.optim.lr=1e-6 \\
    actor_rollout_ref.model.use_remove_padding=True \\
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \\
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \\
    actor_rollout_ref.actor.use_kl_loss=False \\
    actor_rollout_ref.model.enable_gradient_checkpointing=True \\
    actor_rollout_ref.actor.fsdp_config.param_offload=True \\
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \\
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \\
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \\
    actor_rollout_ref.rollout.name=vllm \\
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \\
    actor_rollout_ref.rollout.enforce_eager=True \\
    actor_rollout_ref.rollout.free_cache_engine=True \\
    actor_rollout_ref.rollout.enable_chunked_prefill=False \\
    actor_rollout_ref.rollout.max_model_len=4096 \\
    actor_rollout_ref.rollout.temperature=1.0 \\
    actor_rollout_ref.rollout.do_sample=True \\
    actor_rollout_ref.rollout.n=8 \\
    actor_rollout_ref.actor.use_invalid_action_penalty=True \\
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \\
    algorithm.use_kl_in_reward=False \\
    env.env_name=alfworld/AlfredTWEnv \\
    env.use_skill=True \\
    env.curriculum_learning.enable=True \\
    env.curriculum_learning.max_set_schedule=[6,3,0] \\
    env.curriculum_learning.skill_mapping_file=$SKILL_DIR/skill_mapping.json \\
    env.seed=0 \\
    env.max_steps=50 \\
    env.history_length=50 \\
    env.rollout.n=8 \\
    env.resources_per_worker.num_cpus=1.0 \\
    ocr.use_ocr=False \\
    trainer.critic_warmup=0 \\
    trainer.logger='[console]' \\
    trainer.project_name=SkillZero_alfworld \\
    trainer.experiment_name=skillzero_v7 \\
    trainer.n_gpus_per_node=2 \\
    trainer.nnodes=1 \\
    trainer.save_freq=20 \\
    trainer.test_freq=20 \\
    trainer.total_training_steps=180 \\
    2>&1 >> $LOG

echo "[$(date)] DONE" >> $LOG
echo "COMPLETED at $(date)" > /root/SkillZero/TRAINING_DONE
"""

sftp = ssh.open_sftp()
with sftp.open('/root/train_v7.sh', 'w') as f:
    f.write(script)
sftp.close()

run("chmod +x /root/train_v7.sh")

# Launch in nohup
out, _ = run("nohup bash /root/train_v7.sh > /root/train_v7_nohup.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"v7 pipeline launched! PID={pid}")

time.sleep(5)
out, _ = run(f"ps -p {pid} --no-headers 2>/dev/null")
print(f"Running: {bool(out)}")

# vLLM upgrade will take time, check after 5 minutes
print("vLLM upgrade + training init running in background.")
print("Check: python -c \"import paramiko; ... ssh.exec_command('tail -20 /root/train_v7.log')\"")

ssh.close()
