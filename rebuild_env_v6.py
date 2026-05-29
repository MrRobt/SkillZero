import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30, banner_timeout=30)

def run(cmd, timeout=60):
    _, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# Use miniconda base Python 3.13 + venv
# vLLM latest (0.8.5+) should work with Python 3.13
rebuild_script = """#!/bin/bash
source /etc/network_turbo 2>/dev/null || true

LOG="/root/rebuild6.log"
echo "[$(date)] Rebuild v6 (Python 3.13 venv) started" > $LOG

# Use miniconda's Python 3.13
SYS_PY=/root/miniconda/bin/python3
echo "[$(date)] System Python: $($SYS_PY --version)" >> $LOG

# Create venv
rm -rf /root/skillzero_env
$SYS_PY -m venv /root/skillzero_env

# Absolute paths
PY=/root/skillzero_env/bin/python3
PIP=/root/skillzero_env/bin/pip3

# Ensure pip
$PY -m ensurepip --upgrade 2>&1 | tail -3 >> $LOG

echo "[$(date)] Venv Python: $($PY --version)" >> $LOG
echo "[$(date)] Venv Pip: $($PIP --version 2>&1 | head -1)" >> $LOG

# Install PyTorch + vLLM
echo "[$(date)] Installing PyTorch + vLLM..." >> $LOG
$PIP install --no-cache-dir "vllm==0.8.5.post1" "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0" 2>&1 | tail -5 >> $LOG

# If vLLM 0.8.5 doesn't support Python 3.13, try latest
if [ $? -ne 0 ]; then
    echo "[$(date)] vLLM 0.8.5 failed, trying latest..." >> $LOG
    $PIP install --no-cache-dir "vllm" "torch==2.6.0" 2>&1 | tail -5 >> $LOG
fi

# Basic packages
echo "[$(date)] Installing basic packages..." >> $LOG
$PIP install "transformers>=4.51.0" accelerate datasets peft hf-transfer \
    "numpy<2.0.0" "pyarrow>=15.0.0" pandas \
    "ray[default]" codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11 \
    pytest pre-commit ruff 2>&1 | tail -5 >> $LOG

$PIP install "nvidia-ml-py>=12.560.30" "fastapi>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1" 2>&1 | tail -3 >> $LOG

# veRL
echo "[$(date)] Installing veRL..." >> $LOG
cd /root/SkillZero
$PIP install -e . 2>&1 | tail -5 >> $LOG

# ALFWorld
echo "[$(date)] Installing ALFWorld..." >> $LOG
$PIP install alfworld 2>&1 | tail -3 >> $LOG

# FlashAttention (best effort)
echo "[$(date)] Installing FlashAttention..." >> $LOG
$PIP install flash-attn --no-build-isolation 2>&1 | tail -5 >> $LOG || echo "FlashAttn failed (non-critical)" >> $LOG

# ALFWorld data
echo "[$(date)] Downloading ALFWorld data..." >> $LOG
/root/skillzero_env/bin/alfworld-download -f 2>&1 | tail -5 >> $LOG || echo "ALFWorld download issue" >> $LOG

# Verify
echo "[$(date)] Verifying..." >> $LOG
$PY -c "
import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')
try:
    import vllm; print(f'vLLM: {vllm.__version__}')
except Exception as e: print(f'vLLM: {e}')
try:
    import verl; print(f'veRL: {verl.__version__}')
except Exception as e: print(f'veRL: {e}')
try:
    import alfworld; print('ALFWorld: OK')
except Exception as e: print(f'ALFWorld: {e}')
try:
    import flash_attn; print(f'FlashAttention: {flash_attn.__version__}')
except: print('FlashAttention: not installed (OK for text mode)')
print('VERIFICATION DONE')
" 2>&1 >> $LOG

echo "[$(date)] Rebuild v6 COMPLETE" >> $LOG
echo "REBUILD6_DONE" > /root/REBUILD_STATUS
"""

sftp = ssh.open_sftp()
with sftp.open('/root/rebuild6.sh', 'w') as f:
    f.write(rebuild_script)
sftp.close()

run("chmod +x /root/rebuild6.sh")
out, _ = run("nohup bash /root/rebuild6.sh > /root/rebuild6_nohup.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"Rebuild v6 launched! PID={pid}")
print("Using miniconda Python 3.13 + venv (absolute paths)")

ssh.close()
