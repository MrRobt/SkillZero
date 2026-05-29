import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

def run(cmd, timeout=120):
    _, stdout, _ = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip()

# Check AutoDL proxy
print("=== Check proxy env ===")
print(run("env | grep -iE 'hf|hugging|proxy|mirror' 2>/dev/null | head -10"))

# Try AutoDL academic proxy
print("\n=== Try network_turbo ===")
print(run("source /etc/network_turbo 2>/dev/null && echo 'OK' || echo 'No network_turbo'"))

# Try with HF mirror
print("\n=== Try HF mirror download ===")
print(run(
    'source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && '
    'export HF_ENDPOINT=https://hf-mirror.com && '
    'timeout 120 python3 -c "'
    'import os; os.environ[\'HF_ENDPOINT\']=\'https://hf-mirror.com\'; '
    'from huggingface_hub import hf_hub_download; '
    'path=hf_hub_download(\'alfworld/alfworld\',\'alfworld_data.zip\',repo_type=\'dataset\'); '
    'print(\'SUCCESS:\',path)" 2>&1 | tail -10',
    timeout=150
))

# Try direct wget with mirror
print("\n=== Try wget from HF mirror ===")
print(run(
    'rm -f /root/alfworld_data.zip && '
    'export HF_ENDPOINT=https://hf-mirror.com && '
    'timeout 120 wget -q "https://hf-mirror.com/datasets/alfworld/alfworld/resolve/main/alfworld_data.zip" '
    '-O /root/alfworld_data.zip 2>&1 && '
    'ls -la /root/alfworld_data.zip 2>/dev/null || echo "wget failed"',
    timeout=150
))

# Check if we got it
size = run("stat -c%s /root/alfworld_data.zip 2>/dev/null || echo 0")
print(f"\nFile size: {size} bytes")

if int(size) > 1000000:
    print("SUCCESS! Unzipping...")
    print(run(
        'mkdir -p /root/.cache/alfworld && '
        'unzip -q /root/alfworld_data.zip -d /root/.cache/alfworld/ 2>&1 | tail -5 && '
        'ls /root/.cache/alfworld/ | head -10'
    ))
else:
    # Try ModelScope as alternative
    print("\n=== Try ModelScope ===")
    print(run(
        'source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && '
        'pip install modelscope -q 2>&1 | tail -3 && '
        'timeout 120 python3 -c "'
        'from modelscope import snapshot_download; '
        'path=snapshot_download(\'alfworld/alfworld_data\'); '
        'print(\'SUCCESS:\',path)" 2>&1 | tail -10',
        timeout=180
    ))

ssh.close()
