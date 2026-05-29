import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

def run(cmd, timeout=120):
    print(f"  CMD: {cmd[:80]}...")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode().strip()
    err = stderr.read().decode().strip()
    return out, err

# Step 1: Quick verify
print("=== Step 1: Verify ===")
out, _ = run("source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && python -c 'import torch; print(torch.__version__, torch.cuda.is_available()); from verl.trainer.main_ppo import main; print(\"veRL:OK\")' 2>&1")
print(f"  {out[-100:]}")

# Step 2: Prepare data
print("\n=== Step 2: Data ===")
out, _ = run("ls $HOME/data/verl-agent/text/train.parquet 2>/dev/null")
if out:
    print("  Data already exists")
else:
    print("  Preparing data...")
    out, _ = run("source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && cd /root/SkillZero && python -m examples.data_preprocess.prepare --mode text --train_data_size 16 --val_data_size 128 2>&1 | tail -5", timeout=180)
    print(f"  {out[-100:]}")

# Step 3: Download ALFWorld
print("\n=== Step 3: ALFWorld ===")
out, _ = run("ls $HOME/.cache/alfworld/ 2>/dev/null | head -3")
if out:
    print("  ALFWorld data exists")
else:
    print("  Downloading ALFWorld...")
    out, _ = run("source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && alfworld-download -f 2>&1 | tail -3", timeout=120)
    print(f"  {out[-100:]}")

# Step 4: Start training
print("\n=== Step 4: Start Training ===")
out, _ = run("cd /root/SkillZero && nohup bash -c 'source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && bash scripts/self_evolution_train.sh' > /root/skillzero_train.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"  PID: {pid}")

time.sleep(10)

# Verify it's running
out, _ = run(f"ps -p {pid} --no-headers 2>/dev/null")
if out:
    print(f"  TRAINING STARTED! PID={pid}")
else:
    # Check what happened
    out, _ = run("tail -30 /root/skillzero_train.log 2>/dev/null")
    print(f"  Not running. Log:\n{out[-500:]}")
    
    # Maybe the process exited quickly - try direct python
    out, _ = run("tail -5 /root/bg_task.log 2>/dev/null")
    print(f"\n  bg_task.log:\n{out[-200:]}")

ssh.close()
