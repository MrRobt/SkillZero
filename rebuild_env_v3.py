import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30, banner_timeout=30)

def run(cmd, timeout=60):
    _, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# First, check what conda envs exist
out, _ = run("source /root/miniconda/etc/profile.d/conda.sh && conda env list 2>&1")
print("Conda envs:", out)

# Use direct path approach instead of conda run
rebuild_script = """#!/bin/bash
source /etc/network_turbo 2>/dev/null || true

LOG="/root/rebuild3.log"
echo "[$(date)] Rebuild v3 started" > $LOG

# Setup conda
source /root/miniconda/etc/profile.d/conda.sh

# Remove old env
conda remove -n skillzero --all -y 2>&1 | tail -3 >> $LOG

# Create fresh env with Python 3.10
echo "[$(date)] Creating Python 3.10 env..." >> $LOG
conda create -n skillzero python=3.10 -y 2>&1 | tail -5 >> $LOG

# Find the python path
PY=/root/miniconda/envs/skillzero/bin/python3
PIP=/root/miniconda/envs/skillzero/bin/pip3

echo "[$(date)] Python: $($PY --version)" >> $LOG
echo "[$(date)] Pip: $($PIP --version 2>&1 | head -1)" >> $LOG

# If pip missing, install it
if ! command -v $PIP &> /dev/null; then
    $PY -m ensurepip 2>&1 | tail -3 >> $LOG
fi

# Install everything using the direct pip path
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

echo "[$(date)] Rebuild v3 COMPLETE" >> $LOG
echo "REBUILD3_DONE" > /root/REBUILD_STATUS
"""

sftp = ssh.open_sftp()
with sftp.open('/root/rebuild3.sh', 'w') as f:
    f.write(rebuild_script)
sftp.close()

run("chmod +x /root/rebuild3.sh")
out, _ = run("nohup bash /root/rebuild3.sh > /root/rebuild3_nohup.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"Rebuild v3 launched! PID={pid}")
print("Using direct /root/miniconda/envs/skillzero/bin/pip3 path")

ssh.close()
