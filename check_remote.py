import paramiko
import sys

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

# Check install log
stdin, stdout, stderr = ssh.exec_command('tail -10 /root/install_v2.log 2>/dev/null')
print("=== INSTALL LOG ===")
print(stdout.read().decode().strip())

# Check if install process is still running
stdin, stdout, stderr = ssh.exec_command('ps aux | grep install_v2 | grep -v grep')
print("\n=== INSTALL PROCESS ===")
out = stdout.read().decode().strip()
print(out if out else "No install process running")

# Check PyTorch
stdin, stdout, stderr = ssh.exec_command("conda run -n skillzero --no-banner python -c 'import torch; print(f\"PyTorch:{torch.__version__} CUDA:{torch.cuda.is_available()} GPUs:{torch.cuda.device_count()}\")' 2>/dev/null")
print("\n=== PYTORCH ===")
print(stdout.read().decode().strip())

# Check vLLM
stdin, stdout, stderr = ssh.exec_command("conda run -n skillzero --no-banner python -c 'import vllm; print(f\"vLLM:{vllm.__version__}\")' 2>/dev/null")
print("\n=== VLLM ===")
out = stdout.read().decode().strip()
print(out if out else "vLLM not installed yet")

# Check flash-attn
stdin, stdout, stderr = ssh.exec_command("conda run -n skillzero --no-banner python -c 'import flash_attn; print(f\"FlashAttn:{flash_attn.__version__}\")' 2>/dev/null")
print("\n=== FLASH ATTN ===")
out = stdout.read().decode().strip()
print(out if out else "Flash Attention not installed yet")

# Check disk
stdin, stdout, stderr = ssh.exec_command("df -h /root")
print("\n=== DISK ===")
print(stdout.read().decode().strip())

ssh.close()
