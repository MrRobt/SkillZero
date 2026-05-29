#!/usr/bin/env bash
# ============================================================
# SkillZero 自迭代训练 - Hermes数据版
# 适配: 2x RTX 4090 48GB (AutoDL Pro)
# 模型: Qwen2.5-3B-Instruct
# 数据: Hermes Agent 交互轨迹
# 技能: Hermes技能 (coding/debugging/deployment/code_review)
# ============================================================

set -e
cd /root/SkillZero

LOG_DIR="/root/SkillZero/log"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/hermes_iteration_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$MASTER_LOG") 2>&1

echo "============================================"
echo "SkillZero 自迭代训练 (Hermes数据)"
echo "时间: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "============================================"

# ---- Step 0: 环境验证 ----
echo ""
echo "[Step 0] 环境验证..."
source /root/miniconda/etc/profile.d/conda.sh
conda activate skillzero

python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
print(f'GPUs: {torch.cuda.device_count()}')
try: import vllm; print(f'vLLM: {vllm.__version__}')
except: print('vLLM: MISSING')
try: import flash_attn; print(f'FlashAttn: {flash_attn.__version__}')
except: print('FlashAttn: MISSING')
from verl.trainer.main_ppo import main; print('veRL: OK')
"

# ---- Step 1: 数据准备 ----
echo ""
echo "[Step 1] 数据准备..."

# 检查Hermes数据是否存在
if [ -f "$HOME/data/verl-agent/hermes/train.parquet" ]; then
    echo "使用Hermes数据: $HOME/data/verl-agent/hermes/"
    DATA_DIR="$HOME/data/verl-agent/hermes"
    MODE="hermes"
else
    echo "Hermes数据不存在，使用ALFWorld基准数据"
    # 准备ALFWorld数据
    python -m examples.data_preprocess.prepare --mode text --train_data_size 16 --val_data_size 128
    DATA_DIR="$HOME/data/verl-agent/text"
    MODE="alfworld"
fi

# ---- Step 2: 技能配置 ----
echo ""
echo "[Step 2] 技能配置..."

if [ "$MODE" = "hermes" ]; then
    # Hermes技能
    export SKILL_DIR="/root/SkillZero/skills/hermes"
    export USE_SKILL=True
    
    # 检查技能映射文件
    if [ ! -f "$SKILL_DIR/skill_mapping.json" ]; then
        echo "创建默认Hermes技能映射..."
        mkdir -p "$SKILL_DIR"
        cat > "$SKILL_DIR/skill_mapping.json" << 'EOF'
{
  "skill_files": {
    "general_skills": "general_skills.md",
    "coding": "coding.md",
    "debugging": "debugging.md",
    "deployment": "deployment.md",
    "code_review": "code_review.md"
  },
  "task_to_skill": {
    "coding": "coding",
    "code_review": "code_review",
    "debugging": "debugging",
    "deployment": "deployment",
    "refactoring": "coding",
    "testing": "coding"
  }
}
EOF
    fi
else
    # ALFWorld技能
    export SKILL_DIR="/root/SkillZero/skills/alfworld"
    export USE_SKILL=True
fi

export HIGHLIGHT_CONFIGS='[Observation]:0,0,255;[Action]:255,0,0'

# ---- Step 3: 启动训练 ----
echo ""
echo "[Step 3] 启动SkillZero GRPO训练..."
echo "模式: $MODE"
echo "数据: $DATA_DIR"
echo "技能: $SKILL_DIR"
echo "预计训练时间: 3-5小时"

EXP_LOG_NAME="skillzero_${MODE}_3b_2gpu_iter$(date +%Y%m%d)"
export LOG_PATH="/root/SkillZero/log/$EXP_LOG_NAME.log"

num_cpus_per_env_worker=0.1
train_data_size=16
val_data_size=128
group_size=8

# 如果是hermes数据，用hermes的env和skill配置
if [ "$MODE" = "hermes" ]; then
    # Hermes暂时复用alfworld环境(后续替换)
    ENV_NAME="alfworld/AlfredTWEnv"
    MAX_PROMPT=5120
else
    ENV_NAME="alfworld/AlfredTWEnv"
    MAX_PROMPT=5120
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$DATA_DIR/train.parquet \
    data.val_files=$DATA_DIR/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=$MAX_PROMPT \
    data.max_response_length=512 \
    data.filter_overlong_prompts=False \
    data.truncation='right' \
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
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.max_model_len=4096 \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    env.env_name=$ENV_NAME \
    env.use_skill=$USE_SKILL \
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
    trainer.project_name='SkillZero_hermes' \
    trainer.experiment_name=$EXP_LOG_NAME \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_training_steps=180

echo ""
echo "[Step 3] 训练完成!"

# ---- Step 4: 收集结果 ----
echo ""
echo "[Step 4] 收集训练结果..."

# 查找checkpoint
LATEST_CKPT=$(ls -td /root/SkillZero/checkpoints/SkillZero_hermes/$EXP_LOG_NAME/*/actor 2>/dev/null | head -1)
if [ -n "$LATEST_CKPT" ]; then
    echo "Checkpoint: $LATEST_CKPT"
else
    echo "WARNING: 未找到checkpoint"
fi

# 提取Delta得分
echo ""
echo "=== Delta得分 ==="
grep -oP 'val/curriculum/delta/\w+_success_rate[^,}]*' "$LOG_PATH" | tail -20 || echo "无delta数据"

# ---- Step 5: 自动关机(节省费用) ----
echo ""
echo "============================================"
echo "SkillZero 自迭代训练完成!"
echo "时间: $(date)"
echo "主日志: $MASTER_LOG"
echo "训练日志: $LOG_PATH"
echo "============================================"

echo "COMPLETED at $(date)" > /root/SkillZero/log/TRAINING_DONE

# 5分钟后自动关机(留时间下载checkpoint)
echo ""
echo "5分钟后自动关机(节省费用)..."
nohup bash -c 'sleep 300 && shutdown' > /dev/null 2>&1 &
echo "如需保持运行: shutdown -c"
