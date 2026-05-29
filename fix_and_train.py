import paramiko
import time
import sys

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

# 1. 先上传 SkillZero 代码
print("=== 上传 SkillZero 代码 ===")
sftp = ssh.open_sftp()

LOCAL = r"D:\code\SkillZero"
REMOTE = "/root/SkillZero"

import os

def upload_dir(sftp, local, remote, exclude=None):
    if exclude is None:
        exclude = {'.git', '__pycache__', '.pytest_cache', 'node_modules', '.mypy_cache',
                   'dist', 'build', '.eggs', 'checkpoints', 'log', '.venv'}
    try:
        sftp.stat(remote)
    except FileNotFoundError:
        sftp.mkdir(remote)
    
    for item in os.listdir(local):
        if item in exclude:
            continue
        if item.endswith(('.pyc', '.egg-info')):
            continue
        
        lp = os.path.join(local, item)
        rp = remote + "/" + item
        
        if os.path.isfile(lp):
            sz = os.path.getsize(lp)
            if sz > 50*1024*1024:
                print(f"  SKIP {lp} ({sz/1024/1024:.0f}MB)")
                continue
            print(f"  UP {rp}")
            sftp.put(lp, rp)
        elif os.path.isdir(lp):
            upload_dir(sftp, lp, rp, exclude)

# Check if code exists
stdin, stdout, stderr = ssh.exec_command(f"ls {REMOTE}/setup.py 2>/dev/null")
if "setup.py" in stdout.read().decode():
    print("  代码已存在，只上传修复脚本和训练脚本")
    sftp.put(os.path.join(LOCAL, "fix_env.sh"), f"{REMOTE}/fix_env.sh")
    sftp.put(os.path.join(LOCAL, "scripts", "self_evolution_train.sh"), f"{REMOTE}/scripts/self_evolution_train.sh")
else:
    print("  上传全部代码...")
    upload_dir(sftp, LOCAL, REMOTE)
    sftp.put(os.path.join(LOCAL, "fix_env.sh"), f"{REMOTE}/fix_env.sh")

sftp.close()
print("  上传完成!")

# 2. 后台运行修复脚本
print("\n=== 启动修复脚本 (后台) ===")
cmd = f"cd {REMOTE} && nohup bash fix_env.sh > /root/fix_env.log 2>&1 & echo $!"
stdin, stdout, stderr = ssh.exec_command(cmd)
pid = stdout.read().decode().strip().split('\n')[-1]
print(f"  修复进程PID: {pid}")

# 3. 监控
print("\n=== 监控修复进度 ===")
for i in range(120):  # 最多等2小时
    time.sleep(30)
    stdin, stdout, stderr = ssh.exec_command(f"ps -p {pid} --no-headers 2>/dev/null")
    if not stdout.read().decode().strip():
        print("  修复进程已结束")
        break
    if i % 4 == 0:  # 每2分钟打印一次
        stdin, stdout, stderr = ssh.exec_command("tail -3 /root/fix_env.log 2>/dev/null")
        out = stdout.read().decode().strip()
        print(f"  [{i*30}s] {out[-150:]}")

# 4. 检查修复结果
print("\n=== 修复结果 ===")
stdin, stdout, stderr = ssh.exec_command("cat /root/fix_env.log 2>/dev/null | grep -E 'PASSED|FAILED|Error|error' | tail -10")
print(stdout.read().decode().strip())

# 5. 如果修复成功，启动训练
stdin, stdout, stderr = ssh.exec_command("grep 'ALL CHECKS PASSED' /root/fix_env.log 2>/dev/null")
if "PASSED" in stdout.read().decode():
    print("\n=== 环境修复成功! 启动训练! ===")
    cmd = f"cd {REMOTE} && nohup bash scripts/self_evolution_train.sh > /root/skillzero_train.log 2>&1 & echo $!"
    stdin, stdout, stderr = ssh.exec_command(cmd)
    train_pid = stdout.read().decode().strip().split('\n')[-1]
    print(f"  训练进程PID: {train_pid}")
    
    # 等几秒确认
    time.sleep(5)
    stdin, stdout, stderr = ssh.exec_command(f"ps -p {train_pid} --no-headers 2>/dev/null")
    if stdout.read().decode().strip():
        print(f"  训练已启动!")
    else:
        print("  训练启动失败，查看日志:")
        stdin, stdout, stderr = ssh.exec_command("tail -20 /root/skillzero_train.log 2>/dev/null")
        print(stdout.read().decode().strip())
else:
    print("\n=== 环境修复失败! ===")
    stdin, stdout, stderr = ssh.exec_command("tail -30 /root/fix_env.log 2>/dev/null")
    print(stdout.read().decode().strip())

ssh.close()
