import paramiko

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

# Check the actual pip install progress
stdin, stdout, stderr = ssh.exec_command('ps aux | grep pip | grep -v grep')
print("=== PIP PROCESSES ===")
out = stdout.read().decode().strip()
print(out if out else "No pip process")

# Check if conda run is downloading
stdin, stdout, stderr = ssh.exec_command('ps aux | grep conda | grep -v grep')
print("\n=== CONDA PROCESSES ===")
out = stdout.read().decode().strip()
print(out)

# Check pip cache / download dir
stdin, stdout, stderr = ssh.exec_command('ls -lh /root/.cache/pip/ 2>/dev/null | tail -5')
print("\n=== PIP CACHE ===")
print(stdout.read().decode().strip())

# Check if torch is partially installed
stdin, stdout, stderr = ssh.exec_command("conda run -n skillzero --no-banner pip list 2>/dev/null | grep -i 'torch\|vllm\|flash'")
print("\n=== INSTALLED PACKAGES ===")
out = stdout.read().decode().strip()
print(out if out else "No relevant packages yet")

# Check install_v2.sh content to see what step 1 does
stdin, stdout, stderr = ssh.exec_command('head -30 /root/install_v2.sh')
print("\n=== INSTALL SCRIPT HEAD ===")
print(stdout.read().decode().strip())

ssh.close()
