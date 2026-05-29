import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30, banner_timeout=30)

def run(cmd, timeout=60):
    _, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# Install Miniforge which has working conda + Python 3.10 support
rebuild_script = """#!/bin/bash
source /etc/network_turbo 2>/dev/null || true

LOG="/root/rebuild7.log"
echo "[$(date)] Rebuild v7 (Miniforge) started" > $LOG

# Step 1: Install Miniforge
echo "[$(date)] Installing Miniforge..." >> $LOG
wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /tmp/miniforge.sh 2>&1 >> $LOG
bash /tmp/miniforge.sh -b -p /root/miniforge 2>&1 | tail -5 >> $LOG

# Step 2: Create env with Python 3.10
echo "[$(date)] Creating Python 3.10 env..." >> $LOG
source /root/miniforge/etc/profile.d/conda.sh
conda create -n skillzero python=3.10 -y 2>&1 | tail -5 >> $LOG

# Step 3: Find exact paths
PY=/root/miniforge/envs/skillzero/bin/python3
PIP=/root/miniforge/envs/skillzero/bin/pip3

echo "[$(date)] Python: $($PY --version)" >> $LOG

# Ensure pip
$PY -m ensurepip --upgrade 2>&1 | tail -3 >> $LOG

echo "[$(date)] Pip: $($PIP --version 2>&1 | head -1)" >> $LOG

# Step 4: Install all packages
echo "[$(date)] Installing PyTorch + vLLM..." >> $LOG
$PIP install --no-cache-dir "vllm==0.8.5.post1" "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0" 2>&1 | tail -5 >> $LOG

echo "[$(date)] Installing basic packages..." >> $LOG
$PIP install "transformers>=4.51.0" accelerate datasets peft hf-transfer \
    "numpy<2.0.0" "pyarrow>=15.0.0" pandas \
    "ray[default]" codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11 \
    pytest pre-commit ruff 2>&1 | tail -5 >> $LOG

$PIP install "nvidia-ml-py>=12.560.30" "fastapi>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1" 2>&1 | tail -3 >> $LOG

echo "[$(date)] Installing veRL..." >> $LOG
cd /root/SkillZero
$PIP install -e . 2>&1 | tail -5 >> $LOG

echo "[$(date)] Installing ALFWorld..." >> $LOG
$PIP install alfworld 2>&1 | tail -3 >> $LOG

echo "[$(date)] Installing FlashAttention..." >> $LOG
$PIP install flash-attn --no-build-isolation 2>&1 | tail -5 >> $LOG || echo "FlashAttn failed (non-critical)" >> $LOG

# ALFWorld data
echo "[$(date)] Downloading ALFWorld data..." >> $LOG
/root/miniforge/envs/skillzero/bin/alfworld-download -f 2>&1 | tail -5 >> $LOG || echo "ALFWorld data may need separate download" >> $LOG

# Verify
echo "[$(date)] Verifying..." >> $LOG
$PY -c "
import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')
import vllm; print(f'vLLM: {vllm.__version__}')
import verl; print(f'veRL: {verl.__version__}')
import alfworld; print('ALFWorld: OK')
try:
    import flash_attn; print(f'FlashAttention: {flash_attn.__version__}')
except: print('FlashAttention: not installed (OK for text mode)')
print('ALL IMPORTS OK')
" 2>&1 >> $LOG

echo "[$(date)] Rebuild v7 COMPLETE" >> $LOG
echo "REBUILD7_DONE" > /root/REBUILD_STATUS
"""

sftp = ssh.open_sftp()
with sftp.open('/root/rebuild7.sh', 'w') as f:
    f.write(rebuild_script)
sftp.close()

run("chmod +x /root/rebuild7.sh")

# Kill any running rebuild
run("pkill -f rebuild 2>/dev/null; pkill -f ray 2>/dev/null", timeout=10)

out, _ = run("nohup bash /root/rebuild7.sh > /root/rebuild7_nohup.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"Rebuild v7 (Miniforge) launched! PID={pid}")
print("Miniforge = fresh conda with working plugins, Python 3.10 support")
print("This will take 15-20 minutes (download + install)...")

ssh.close()
