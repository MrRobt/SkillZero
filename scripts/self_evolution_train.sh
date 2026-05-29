#!/usr/bin/env bash
# ============================================================
# SkillZero 自迭代训练脚本
# 适配: 2x RTX 4090 48GB (AutoDL Pro)
# 模型: Qwen2.5-3B-Instruct (文本模式, 节省显存)
# 环境: ALFWorld (SkillZero基准)
# ============================================================

set -e
cd /root/SkillZero

# ---- 日志 ----
LOG_DIR="/root/SkillZero/log"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/self_evolution_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$MASTER_LOG") 2>&1

echo "============================================"
echo "SkillZero 自迭代训练启动"
echo "时间: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "============================================"

# ---- Step 0: 环境验证 ----
echo ""
echo "[Step 0] 环境验证..."
conda run -n skillzero --no-banner python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}, {torch.cuda.get_device_properties(i).total_mem / 1024**3:.1f} GB')

try:
    import vllm
    print(f'vLLM: {vllm.__version__}')
except ImportError:
    print('WARNING: vLLM not installed')

try:
    import flash_attn
    print(f'Flash Attention: {flash_attn.__version__}')
except ImportError:
    print('WARNING: Flash Attention not installed')

try:
    import alfworld
    print(f'ALFWorld: installed')
except ImportError:
    print('WARNING: ALFWorld not installed')

try:
    from verl.trainer.main_ppo import main
    print('veRL/SkillZero: installed')
except ImportError:
    print('WARNING: veRL/SkillZero not installed')

print('Environment check DONE')
"

# ---- Step 1: 下载ALFWorld数据 ----
echo ""
echo "[Step 1] 准备ALFWorld训练数据..."
conda run -n skillzero --no-banner alfworld-download -f 2>/dev/null || echo "ALFWorld data may already exist"

# 准备 parquet 数据 (文本模式, 更节省显存)
conda run -n skillzero --no-banner python -m examples.data_preprocess.prepare \
    --mode text \
    --train_data_size 16 \
    --val_data_size 128

echo "数据准备完成: $HOME/data/verl-agent/text/"

# ---- Step 2: SkillZero ALFWorld训练 (2 GPU适配) ----
echo ""
echo "[Step 2] 启动SkillZero GRPO训练 (ALFWorld, 3B, 2xGPU)..."
echo "预计训练时间: 3-5小时"

EXP_LOG_NAME="skillzero_alfworld_text_3b_2gpu"
export LOG_PATH="/root/SkillZero/log/$EXP_LOG_NAME.log"

# 技能配置
export USE_SKILL=True
export SKILL_DIR="/root/SkillZero/skills/alfworld"
export HIGHLIGHT_CONFIGS='[Observation]:0,0,255;[Action]:255,0,0'

num_cpus_per_env_worker=0.1
train_data_size=16
val_data_size=128
group_size=8

conda run -n skillzero --no-banner python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$HOME/data/verl-agent/text/train.parquet \
    data.val_files=$HOME/data/verl-agent/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=5120 \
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
    trainer.project_name='SkillZero_alfworld' \
    trainer.experiment_name=$EXP_LOG_NAME \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_training_steps=180

echo ""
echo "[Step 2] 训练完成!"

# ---- Step 3: 收集训练结果 ----
echo ""
echo "[Step 3] 收集训练结果..."

# 查找最新checkpoint
LATEST_CKPT=$(ls -td /root/SkillZero/checkpoints/SkillZero_alfworld/$EXP_LOG_NAME/*/actor 2>/dev/null | head -1)
if [ -n "$LATEST_CKPT" ]; then
    echo "最新checkpoint: $LATEST_CKPT"
    echo "Checkpoint内容:"
    ls -la "$LATEST_CKPT/"
else
    echo "WARNING: 未找到训练checkpoint"
fi

# 提取训练日志中的关键指标
echo ""
echo "=== 训练摘要 ==="
if [ -f "$LOG_PATH" ]; then
    echo "Reward趋势 (最后10条):"
    grep -oP 'reward[^,}]*' "$LOG_PATH" | tail -10 || echo "无reward数据"
    echo ""
    echo "Skill命中率:"
    grep -oP 'skill_hit_rate[^,}]*' "$LOG_PATH" | tail -10 || echo "无skill_hit_rate数据"
fi

# ---- Step 4: 生成Hermes技能报告 ----
echo ""
echo "[Step 4] 生成技能提炼报告..."

REPORT_FILE="/root/SkillZero/log/skill_report_$(date +%Y%m%d_%H%M%S).md"
cat > "$REPORT_FILE" << 'REPORT_EOF'
# SkillZero 自迭代训练报告

## 训练配置
- 模型: Qwen2.5-3B-Instruct
- 环境: ALFWorld (text mode)
- 算法: GRPO + SkillZero 课程学习
- 课程: [6, 3, 0] (从6个技能辅助到独立完成)
- GPU: 2x RTX 4090 48GB

## 技能使用情况
REPORT_EOF

# 追加实际技能文件内容
echo "" >> "$REPORT_FILE"
echo "## ALFWorld技能列表" >> "$REPORT_FILE"
echo "" >> "$REPORT_FILE"
for skill_file in /root/SkillZero/skills/alfworld/*.md; do
    if [ -f "$skill_file" ]; then
        echo "### $(basename $skill_file)" >> "$REPORT_FILE"
        head -20 "$skill_file" >> "$REPORT_FILE"
        echo "" >> "$REPORT_FILE"
        echo "...(truncated)" >> "$REPORT_FILE"
        echo "" >> "$REPORT_FILE"
    fi
done

# 追加训练指标
echo "## 训练指标" >> "$REPORT_FILE"
echo "详见日志: $LOG_PATH" >> "$REPORT_FILE"

echo "技能报告已保存: $REPORT_FILE"

# ---- Step 5: 写完成标记 ----
echo ""
echo "============================================"
echo "SkillZero 自迭代训练完成!"
echo "时间: $(date)"
echo "主日志: $MASTER_LOG"
echo "训练日志: $LOG_PATH"
echo "技能报告: $REPORT_FILE"
echo "============================================"

# 写完成标记文件 (供远程监控检测)
echo "COMPLETED at $(date)" > /root/SkillZero/log/TRAINING_DONE
