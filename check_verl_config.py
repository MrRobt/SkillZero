import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

def run(cmd, timeout=60):
    _, stdout, _ = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip()

# First, let's check what veRL actually accepts as config keys
print("=== Check veRL config schema ===")
result = run(
    'source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && '
    'cd /root/SkillZero && '
    'python3 -m verl.trainer.main_ppo --cfg job 2>&1 | head -80',
    timeout=60
)
print(result[-3000:])

ssh.close()
