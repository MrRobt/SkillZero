import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30, banner_timeout=30)

def run(cmd, timeout=60):
    _, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# Fix: use conda run -n skillzero for all pip commands, or source the conda.sh properly
rebuild_script = """#!/bin/bash
source /etc/network_turbo 2>/dev/null || true

LOG="/root/rebuild2.log"
echo "[$(date)] Rebuild v2 started" > $LOG

# Setup conda properly
source /root/miniconda/etc/profile.d/conda.sh

# Remove old env and create fresh one with Python 3.10
echo "[$(date)] Creating conda env with Python 3.10..." >> $LOG
conda remove -n skillzero --all -y 2>&1 | tail -3 >> $LOG
conda create -n skillzero python=3.10 -y 2>&1 | tail -5 >> $LOG

# Verify Python version
echo "[$(date)] Python: $(conda run -n skillzero python3 --version)" >> $LOG

# Ensure pip exists
conda run -n skillzero python3 -m ensurepip 2>&1 | tail -3 >> $LOG

# Step 2: Install PyTorch 2.6 + vLLM 0.8.5.post1
echo "[$(date)] Installing PyTorch + vLLM..." >> $LOG
conda run -n skillzero pip install --no-cache-dir "vllm==0.8.5.post1" "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0" 2>&1 | tail -5 >> $LOG

# Step 3: Install basic packages
echo "[$(date)] Installing basic packages..." >> $LOG
conda run -n skillzero pip install "transformers>=4.51.0" accelerate datasets peft hf-transfer \
    "numpy<2.0.0" "pyarrow>=15.0.0" pandas \
    "ray[default]" codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11 \
    pytest pre-commit ruff 2>&1 | tail -5 >> $LOG

conda run -n skillzero pip install "nvidia-ml-py>=12.560.30" "fastapi>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1" 2>&1 | tail -3 >> $LOG

# Step 4: Install veRL/SkillZero
echo "[$(date)] Installing veRL..." >> $LOG
cd /root/SkillZero
conda run -n skillzero pip install -e . 2>&1 | tail -5 >> $LOG

# Step 5: Install ALFWorld
echo "[$(date)] Installing ALFWorld..." >> $LOG
conda run -n skillzero pip install alfworld 2>&1 | tail -3 >> $LOG

# Step 6: FlashAttention (best effort)
echo "[$(date)] Installing FlashAttention..." >> $LOG
conda run -n skillzero pip install flash-attn --no-build-isolation 2>&1 | tail -5 >> $LOG || echo "FlashAttn failed (non-critical)" >> $LOG

# Step 7: Verify
echo "[$(date)] Verifying all imports..." >> $LOG
conda run -n skillzero python3 -c "
import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')
import vllm; print(f'vLLM: {vllm.__version__}')
import verl; print(f'veRL: {verl.__version__}')
import alfworld; print('ALFWorld: OK')
try:
    import flash_attn; print(f'FlashAttention: {flash_attn.__version__}')
except: print('FlashAttention: not installed (OK for text mode)')
print('ALL IMPORTS OK')
" 2>&1 >> $LOG

echo "[$(date)] Rebuild v2 COMPLETE" >> $LOG
echo "REBUILD2_DONE" > /root/REBUILD_STATUS
"""

sftp = ssh.open_sftp()
with sftp.open('/root/rebuild2.sh', 'w') as f:
    f.write(rebuild_script)
sftp.close()

run("chmod +x /root/rebuild2.sh")
out, _ = run("nohup bash /root/rebuild2.sh > /root/rebuild2_nohup.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"Rebuild v2 launched! PID={pid}")
print("Using conda run -n skillzero for all pip commands")
print("This will take 10-15 minutes...")

ssh.close()
