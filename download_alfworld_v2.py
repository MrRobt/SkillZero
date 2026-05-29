import paramiko
import time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

def run(cmd, timeout=120):
    _, stdout, _ = ssh.exec_command(cmd, timeout=timeout)
    return stdout.read().decode().strip()

# Enable AutoDL academic proxy
print("=== Enable academic proxy ===")
print(run("source /etc/network_turbo"))

# Try direct download from GitHub with academic proxy
print("\n=== Download from GitHub (with academic proxy) ===")
result = run(
    'source /etc/network_turbo && '
    'cd /root && '
    'rm -f alfworld_data.zip && '
    'timeout 300 curl -L "https://github.com/alfworld/alfworld/releases/download/v0.1/alfworld_data.zip" '
    '-o alfworld_data.zip 2>&1 && '
    'ls -la alfworld_data.zip',
    timeout=360
)
print(result)

size = run("stat -c%s /root/alfworld_data.zip 2>/dev/null || echo 0")
print(f"\nFile size: {size} bytes")

if int(size) > 1000000:
    print("SUCCESS! Unzipping...")
    print(run(
        'rm -rf /root/.cache/alfworld && '
        'mkdir -p /root/.cache/alfworld && '
        'cd /root && '
        'unzip -q alfworld_data.zip -d /root/.cache/alfworld/ 2>&1 | tail -5 && '
        'echo "=== Contents ===" && '
        'ls /root/.cache/alfworld/ | head -10 && '
        'echo "=== Full structure ===" && '
        'find /root/.cache/alfworld -maxdepth 2 -type d | head -20'
    ))
    print("\nALFWorld data ready!")
else:
    print(f"Download failed or too small ({size} bytes)")
    # Try alfworld-download again with proxy
    print("\n=== Retry alfworld-download with proxy ===")
    result = run(
        'source /etc/network_turbo && '
        'source /root/miniconda/etc/profile.d/conda.sh && conda activate skillzero && '
        'rm -rf /root/.cache/alfworld && '
        'timeout 300 alfworld-download -f 2>&1 | tail -10',
        timeout=360
    )
    print(result)
    
    # Check
    print("\n=== Check data ===")
    print(run("find /root/.cache/alfworld -maxdepth 2 -type f 2>/dev/null | head -20"))

ssh.close()
