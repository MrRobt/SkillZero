import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30, banner_timeout=30)

def run(cmd, timeout=60):
    _, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# Check what Python versions are available on the system
out, _ = run("which python3.10 2>/dev/null; python3.10 --version 2>/dev/null; ls /usr/bin/python3* 2>/dev/null; echo ---; which python3 2>/dev/null; python3 --version 2>/dev/null")
print("Available Pythons:", out)

# Use deadsnakes PPA to install Python 3.10 if not available, then use venv
rebuild_script = """#!/bin/bash
source /etc/network_turbo 2>/dev/null || true

LOG="/root/rebuild4.log"
echo "[$(date)] Rebuild v4 (venv approach) started" > $LOG

# Install Python 3.10 if not available
if ! command -v python3.10 &> /dev/null; then
    echo "[$(date)] Installing Python 3.10..." >> $LOG
    apt-get update -qq 2>&1 | tail -3 >> $LOG
    apt-get install -y -qq software-properties-common 2>&1 | tail -3 >> $LOG
    add-apt-repository -y ppa:deadsnakes/ppa 2>&1 | tail -3 >> $LOG
    apt-get update -qq 2>&1 | tail -3 >> $LOG
    apt-get install -y -qq python3.10 python3.10-venv python3.10-dev 2>&1 | tail -5 >> $LOG
fi

echo "[$(date)] Python3.10: $(python3.10 --version)" >> $LOG

# Create venv
echo "[$(date)] Creating venv..." >> $LOG
python3.10 -m venv /root/skillzero_env
source /root/skillzero_env/bin/activate

echo "[$(date)] Python: $(python3 --version), Pip: $(pip3 --version)" >> $LOG

# Install everything
echo "[$(date)] Installing PyTorch + vLLM..." >> $LOG
pip3 install --no-cache-dir "vllm==0.8.5.post1" "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0" 2>&1 | tail -5 >> $LOG

echo "[$(date)] Installing basic packages..." >> $LOG
pip3 install "transformers>=4.51.0" accelerate datasets peft hf-transfer \
    "numpy<2.0.0" "pyarrow>=15.0.0" pandas \
    "ray[default]" codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11 \
    pytest pre-commit ruff 2>&1 | tail -5 >> $LOG

pip3 install "nvidia-ml-py>=12.560.30" "fastapi>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1" 2>&1 | tail -3 >> $LOG

echo "[$(date)] Installing veRL..." >> $LOG
cd /root/SkillZero
pip3 install -e . 2>&1 | tail -5 >> $LOG

echo "[$(date)] Installing ALFWorld..." >> $LOG
pip3 install alfworld 2>&1 | tail -3 >> $LOG

echo "[$(date)] Installing FlashAttention..." >> $LOG
pip3 install flash-attn --no-build-isolation 2>&1 | tail -5 >> $LOG || echo "FlashAttn failed (non-critical)" >> $LOG

# Download ALFWorld data
echo "[$(date)] Downloading ALFWorld data..." >> $LOG
alfworld-download -f 2>&1 | tail -5 >> $LOG || echo "ALFWorld download issue" >> $LOG

# Verify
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

echo "[$(date)] Rebuild v4 COMPLETE" >> $LOG
echo "REBUILD4_DONE" > /root/REBUILD_STATUS
"""

sftp = ssh.open_sftp()
with sftp.open('/root/rebuild4.sh', 'w') as f:
    f.write(rebuild_script)
sftp.close()

run("chmod +x /root/rebuild4.sh")
out, _ = run("nohup bash /root/rebuild4.sh > /root/rebuild4_nohup.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"Rebuild v4 launched! PID={pid}")
print("Using Python 3.10 venv (no conda)")

ssh.close()
