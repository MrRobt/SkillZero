import paramiko
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

# Check training process
stdin, stdout, stderr = ssh.exec_command("ps aux | grep -E 'main_ppo|self_evolution' | grep -v grep")
out = stdout.read().decode().strip()
print("=== PROCESSES ===")
print(out if out else "No training process")

# Check training log
stdin, stdout, stderr = ssh.exec_command("tail -10 /root/skillzero_train.log 2>/dev/null")
out = stdout.read().decode().strip()
print("\n=== TRAIN LOG ===")
print(out[-500:] if out else "No log yet")

# Check if start_training.py was successful
stdin, stdout, stderr = ssh.exec_command("wc -l /root/skillzero_train.log 2>/dev/null")
out = stdout.read().decode().strip()
print(f"\nLog lines: {out}")

# Check GPU usage
stdin, stdout, stderr = ssh.exec_command("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null")
out = stdout.read().decode().strip()
print(f"\nGPU: {out}")

ssh.close()
