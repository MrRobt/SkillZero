import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30, banner_timeout=30)

def run(cmd, timeout=60):
    _, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# Environment is created! Now install everything using absolute paths
PY = "/root/miniforge/envs/skillzero/bin/python3"
PIP = "/root/miniforge/envs/skillzero/bin/pip3"

# Verify python version
out, _ = run(f"{PY} --version")
print(f"Python: {out}")

# Ensure pip
run(f"{PY} -m ensurepip --upgrade", timeout=30)

install_script = f"""#!/bin/bash
source /etc/network_turbo 2>/dev/null || true

LOG="/root/install_final.log"
echo "[$(date)] Final install started" > $LOG

PY=/root/miniforge/envs/skillzero/bin/python3
PIP=/root/miniforge/envs/skillzero/bin/pip3

echo "[$(date)] Python: $($PY --version)" >> $LOG

# PyTorch + vLLM
echo "[$(date)] Installing PyTorch + vLLM..." >> $LOG
$PIP install --no-cache-dir "vllm==0.8.5.post1" "torch==2.6.0" "torchvision==0.21.0" "torchaudio==2.6.0" 2>&1 | tail -5 >> $LOG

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

# ALFWorld data (should already exist from earlier)
echo "[$(date)] ALFWorld data check..." >> $LOG
if [ ! -d /root/.cache/alfworld/logic ]; then
    /root/miniforge/envs/skillzero/bin/alfworld-download -f 2>&1 | tail -5 >> $LOG || echo "ALFWorld download issue" >> $LOG
fi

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

echo "[$(date)] Install COMPLETE" >> $LOG
echo "INSTALL_DONE" > /root/REBUILD_STATUS
"""

sftp = ssh.open_sftp()
with sftp.open('/root/install_final.sh', 'w') as f:
    f.write(install_script)
sftp.close()

run("chmod +x /root/install_final.sh")
out, _ = run("nohup bash /root/install_final.sh > /root/install_final_nohup.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"Final install launched! PID={pid}")
print("Python 3.10 + vLLM 0.8.5.post1 (should work now)")

ssh.close()
