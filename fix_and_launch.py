import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

def run(cmd, timeout=600):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# Step 1: Force install correct PyTorch
print("=== Fix PyTorch to 2.6.0+cu124 ===")
out, err = run("""bash -c 'source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && \
pip uninstall torch torchvision torchaudio -y 2>/dev/null && \
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -3'""", timeout=600)
print(f"  {out[-200:]}")

# Verify
out, _ = run("""bash -c 'source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && python -c "import torch; print(torch.__version__)"'""")
print(f"  PyTorch version: {out}")

# Step 2: Create data manually (skip HuggingFace download)
print("\n=== Create data locally ===")
out, _ = run("""bash -c 'source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && python -c "
import os, json, pandas as pd
os.makedirs(os.path.expanduser(\"~/data/verl-agent/text\"), exist_ok=True)

# Create minimal ALFWorld-style parquet data
train_data = []
for i in range(16):
    train_data.append({
        \"data_source\": \"text\",
        \"prompt\": [{\"role\": \"user\", \"content\": \"\"}],
        \"ability\": \"agent\",
        \"extra_info\": {\"split\": \"train\", \"index\": i}
    })

val_data = []
for i in range(128):
    val_data.append({
        \"data_source\": \"text\",
        \"prompt\": [{\"role\": \"user\", \"content\": \"\"}],
        \"ability\": \"agent\",
        \"extra_info\": {\"split\": \"test\", \"index\": i}
    })

pd.DataFrame(train_data).to_parquet(os.path.expanduser(\"~/data/verl-agent/text/train.parquet\"))
pd.DataFrame(val_data).to_parquet(os.path.expanduser(\"~/data/verl-agent/text/test.parquet\"))
print(\"Data created: train=16, val=128\")
"'""", timeout=60)
print(f"  {out[-200:]}")

# Step 3: Download ALFWorld (background)
print("\n=== Download ALFWorld (background) ===")
out, _ = run("cd /root/SkillZero && nohup bash -c 'source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && alfworld-download -f' > /root/alfworld_dl.log 2>&1 & echo $!")
print(f"  PID: {out}")

# Step 4: Start training (background, will wait for ALFWorld)
print("\n=== Start training (background) ===")
out, _ = run("""cd /root/SkillZero && nohup bash -c '
source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero

# Wait for ALFWorld download
for i in $(seq 1 60); do
    if [ -d "$HOME/.cache/alfworld/alfworld-pddl" ]; then
        echo "ALFWorld data ready"
        break
    fi
    echo "Waiting for ALFWorld data... ($i/60)"
    sleep 10
done

# Start training
bash scripts/self_evolution_train.sh
' > /root/skillzero_train.log 2>&1 & echo $!""")
pid = out.strip().split('\n')[-1]
print(f"  Training PID: {pid}")

time.sleep(5)
out, _ = run(f"ps -p {pid} --no-headers 2>/dev/null")
if out:
    print(f"  STARTED! PID={pid}")
else:
    out, _ = run("tail -10 /root/skillzero_train.log 2>/dev/null")
    print(f"  Not running. Log: {out[-300:]}")

ssh.close()
