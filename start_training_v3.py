import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

def run(cmd, timeout=60):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# Write the complete pipeline script that creates data + launches training
# Everything runs in nohup to avoid paramiko timeouts
pipeline_script = r'''#!/bin/bash
set -e
source /root/miniconda/etc/profile.d/conda.sh
conda activate skillzero
cd /root/SkillZero

LOG="/root/pipeline_v3.log"
exec > >(tee "$LOG") 2>&1

echo "[$(date)] ========== Pipeline v3 Started =========="

# ---- Step 1: Fix PyTorch if needed ----
PT_VER=$(python3 -c "import torch; print(torch.__version__)" 2>/dev/null || echo "none")
echo "[$(date)] PyTorch: $PT_VER, CUDA: $(python3 -c 'import torch; print(torch.cuda.is_available())')"

if [[ "$PT_VER" != 2.6.0* ]]; then
    echo "[$(date)] Fixing PyTorch..."
    pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 -q 2>&1 | tail -3
fi

# ---- Step 2: Create parquet data (bypass HuggingFace) ----
echo "[$(date)] Creating parquet data (bypass HuggingFace)..."

python3 << 'PYEOF'
import os
import pandas as pd

# Create text-mode parquet matching the format SkillZero expects
# The geometry3k data is ONLY used for modality/size indication, not actual training content
# Real training data comes from ALFWorld environment interaction

train_size = 16
val_size = 256

def make_item(idx, split):
    return {
        "data_source": "text",
        "prompt": [{"role": "user", "content": ""}],
        "ability": "agent",
        "extra_info": {"split": split, "index": idx}
    }

train_data = [make_item(i, "train") for i in range(train_size)]
val_data = [make_item(i, "test") for i in range(val_size)]

# Write parquet files
out_dir = os.path.expanduser("~/data/verl-agent/text")
os.makedirs(out_dir, exist_ok=True)

pd.DataFrame(train_data).to_parquet(os.path.join(out_dir, "train.parquet"))
pd.DataFrame(val_data).to_parquet(os.path.join(out_dir, "test.parquet"))

print(f"Created train.parquet ({train_size} rows) and test.parquet ({val_size} rows) in {out_dir}")
PYEOF

echo "[$(date)] Parquet data created"

# Verify
ls -la ~/data/verl-agent/text/

# ---- Step 3: Download ALFWorld data ----
echo "[$(date)] Downloading ALFWorld data..."
timeout 300 alfworld-download -f 2>&1 || echo "[$(date)] ALFWorld download may have issues, trying to continue"

# Check if ALFWorld data exists
if [ -d ~/alfworld_data ] || [ -d /root/alfworld_data ]; then
    echo "[$(date)] ALFWorld data found"
else
    echo "[$(date)] WARNING: ALFWorld data not found, training may fail"
fi

# ---- Step 4: Launch SkillZero training ----
echo "[$(date)] Starting SkillZero GRPO training..."

export USE_SKILL=True
export SKILL_DIR="/root/SkillZero/skills/alfworld"
export HIGHLIGHT_CONFIGS='[Observation]:0,0,255;[Action]:255,0,0'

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
    actor_rollout_ref.rollout.enable_chunkedprefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.max_model_len=4096 \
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
    trainer.experiment_name=skillzero_text_3b_2gpu \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_training_steps=180

echo ""
echo "[$(date)] ========== Training COMPLETED =========="

# ---- Step 5: Collect results ----
echo "[$(date)] Collecting training results..."
LATEST_CKPT=$(ls -td /root/SkillZero/checkpoints/SkillZero_alfworld/*/actor 2>/dev/null | head -1)
if [ -n "$LATEST_CKPT" ]; then
    echo "Latest checkpoint: $LATEST_CKPT"
    ls -la "$LATEST_CKPT/"
else
    echo "WARNING: No checkpoint found"
fi

echo "COMPLETED at $(date)" > /root/SkillZero/TRAINING_DONE
echo "[$(date)] ========== Pipeline v3 FINISHED =========="
'''

# Upload and launch
sftp = ssh.open_sftp()
with sftp.open('/root/pipeline_v3.sh', 'w') as f:
    f.write(pipeline_script)
sftp.close()

run("chmod +x /root/pipeline_v3.sh")
out, _ = run("nohup bash /root/pipeline_v3.sh > /dev/null 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"Pipeline v3 launched! PID={pid}")

time.sleep(3)
out, _ = run(f"ps -p {pid} --no-headers 2>/dev/null")
if out:
    print(f"Pipeline RUNNING! PID={pid}")
else:
    # Maybe it exited fast, check log
    out, _ = run("head -30 /root/pipeline_v3.log 2>/dev/null")
    print(f"Early exit? Log:\n{out}")

ssh.close()
