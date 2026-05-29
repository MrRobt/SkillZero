import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30, banner_timeout=30)

def run(cmd, timeout=60):
    _, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# Kill all old processes
run("pkill -9 -f verl 2>/dev/null; pkill -9 -f ray 2>/dev/null; ray stop --force 2>/dev/null", timeout=15)

# Create a complete rebuild script that runs in nohup
# Key insight: SkillZero needs Python 3.10, not 3.12
rebuild_script = """#!/bin/bash
# === Rebuild SkillZero environment with Python 3.10 ===
source /etc/network_turbo 2>/dev/null || true

LOG="/root/rebuild.log"
echo "[$(date)] Rebuild started" > $LOG

# Step 1: Create new conda env with Python 3.10
echo "[$(date)] Creating conda env with Python 3.10..." >> $LOG
source /root/miniconda/etc/profile.d/conda.sh
conda remove -n skillzero --all -y 2>&1 | tail -3 >> $LOG
conda create -n skillzero python=3.10 -y 2>&1 | tail -5 >> $LOG
conda activate skillzero

echo "[$(date)] Python: $(python3 --version)" >> $LOG

# Step 2: Install PyTorch 2.6 + vLLM 0.8.5.post1 (official versions)
echo "[$(date)] Installing PyTorch + vLLM..." >> $LOG
pip install --no-cache-dir "vllm==0.8.5.post1" "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0" 2>&1 | tail -5 >> $LOG

# Step 3: Install basic packages (from official script)
echo "[$(date)] Installing basic packages..." >> $LOG
pip install "transformers[hf_xet]>=4.51.0" accelerate datasets peft hf-transfer \\
    "numpy<2.0.0" "pyarrow>=15.0.0" pandas \\
    "ray[default]" codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11 \\
    pytest py-spy pyext pre-commit ruff 2>&1 | tail -5 >> $LOG

pip install "nvidia-ml-py>=12.560.30" "fastapi[standard]>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1" 2>&1 | tail -3 >> $LOG

# Step 4: Install veRL/SkillZero
echo "[$(date)] Installing veRL..." >> $LOG
cd /root/SkillZero
pip install -e . 2>&1 | tail -5 >> $LOG

# Step 5: Install ALFWorld
echo "[$(date)] Installing ALFWorld..." >> $LOG
pip install alfworld 2>&1 | tail -3 >> $LOG

# Step 6: Try installing FlashAttention (best effort, Python 3.10 wheel)
echo "[$(date)] Installing FlashAttention..." >> $LOG
pip install flash-attn --no-build-isolation 2>&1 | tail -5 >> $LOG || echo "FlashAttn install failed (non-critical for text mode)" >> $LOG

# Step 7: Verify everything
echo "[$(date)] Verifying..." >> $LOG
python3 -c "
import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')
import vllm; print(f'vLLM: {vllm.__version__}')
import verl; print(f'veRL: {verl.__version__}')
import alfworld; print('ALFWorld: OK')
try:
    import flash_attn; print(f'FlashAttention: {flash_attn.__version__}')
except: print('FlashAttention: not installed (OK for text mode)')
print('ALL IMPORTS OK')
" 2>&1 >> $LOG

echo "[$(date)] Rebuild COMPLETE" >> $LOG
echo "REBUILD_DONE" > /root/REBUILD_STATUS
"""

sftp = ssh.open_sftp()
with sftp.open('/root/rebuild_env.sh', 'w') as f:
    f.write(rebuild_script)
sftp.close()

run("chmod +x /root/rebuild_env.sh")

# Launch in nohup (this will take 10-20 minutes)
out, _ = run("nohup bash /root/rebuild_env.sh > /root/rebuild_nohup.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"Rebuild launched! PID={pid}")
print("Python 3.10 + vLLM 0.8.5.post1 + PyTorch 2.6.0")
print("This will take 10-20 minutes...")

ssh.close()
