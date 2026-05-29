import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

def run(cmd, timeout=120):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip(), stderr.read().decode().strip()

# 1. Verify verl
print("=== Verify verl ===")
out, err = run("source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && python -c 'from verl.trainer.main_ppo import main; print(\"veRL_OK\")' 2>&1")
print(out[-200:])

# 2. Prepare data
print("\n=== Prepare data ===")
out, err = run("source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && cd /root/SkillZero && python -m examples.data_preprocess.prepare --mode text --train_data_size 16 --val_data_size 128 2>&1 | tail -5", timeout=180)
print(out[-200:])

# 3. Download ALFWorld data
print("\n=== ALFWorld data ===")
out, err = run("source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && alfworld-download -f 2>&1 | tail -3", timeout=120)
print(out[-200:])

# 4. Start training (background)
print("\n=== Start training ===")
out, err = run("cd /root/SkillZero && nohup bash -c 'source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && bash scripts/self_evolution_train.sh' > /root/skillzero_train.log 2>&1 & echo $!")
pid = out.strip().split('\n')[-1]
print(f"Training PID: {pid}")

time.sleep(5)
out, _ = run(f"ps -p {pid} --no-headers 2>/dev/null")
if out:
    print(f"Training STARTED! PID={pid}")
    print("Monitor: tail -f /root/skillzero_train.log")
else:
    out, _ = run("tail -20 /root/skillzero_train.log 2>/dev/null")
    print(f"Failed to start:\n{out}")

ssh.close()
