import paramiko
import time
import os

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=35569, username='root', password='UBveK3rbMuTB', timeout=30)

LOCAL = r"D:\code\SkillZero"
REMOTE = "/root/SkillZero"

sftp = ssh.open_sftp()

# 先清理远程残留
print("=== 清理远程旧代码 ===")
stdin, stdout, stderr = ssh.exec_command(f"rm -rf {REMOTE} && mkdir -p {REMOTE}")
stdout.read()

# 扩展排除列表 - 跳过大文件和不必要的目录
EXCLUDE_DIRS = {
    '.git', '__pycache__', '.pytest_cache', 'node_modules', '.mypy_cache',
    'dist', 'build', '.eggs', 'checkpoints', 'log', '.venv',
    'gen',  # ALFWorld gen layouts (npy/json, 1000+ files, 运行时自动下载)
}
EXCLUDE_FILES = {'.pyc', '.egg-info', '.npy', '.pkl', '.pt', '.bin', '.safetensors'}

def should_skip(name, full_path):
    if name in EXCLUDE_DIRS:
        return True
    for ext in EXCLUDE_FILES:
        if name.endswith(ext):
            return True
    if name.endswith('.egg-info'):
        return True
    sz = os.path.getsize(full_path) if os.path.isfile(full_path) else 0
    if sz > 20*1024*1024:  # 20MB
        return True
    return False

def upload_dir(sftp, local, remote):
    try:
        sftp.stat(remote)
    except FileNotFoundError:
        sftp.mkdir(remote)
    
    for item in os.listdir(local):
        lp = os.path.join(local, item)
        rp = remote + "/" + item
        
        if should_skip(item, lp):
            continue
        
        if os.path.isfile(lp):
            print(f"  UP {rp}")
            sftp.put(lp, rp)
        elif os.path.isdir(lp):
            upload_dir(sftp, lp, rp)

print("=== 上传 SkillZero 代码 (精简版) ===")
upload_dir(sftp, LOCAL, REMOTE)

# 确保修复脚本也上传
sftp.put(os.path.join(LOCAL, "fix_env.sh"), f"{REMOTE}/fix_env.sh")
sftp.close()
print("\n=== 上传完成! ===")

# 后台运行修复+训练
print("\n=== 启动修复+训练 (后台) ===")
cmd = f"cd {REMOTE} && nohup bash fix_env.sh > /root/fix_env.log 2>&1 && nohup bash scripts/self_evolution_train.sh > /root/skillzero_train.log 2>&1 & echo $!"
stdin, stdout, stderr = ssh.exec_command(cmd)
# 注意: 第一个nohup是前台跑fix_env(修复完才继续)，第二个是后台跑train
# 但这样会等fix_env完成后才启动train，用子shell包装
# 实际用 bash -c "fix && train &"
cmd2 = f"""bash -c 'cd {REMOTE} && bash fix_env.sh > /root/fix_env.log 2>&1 && echo "FIX_DONE" >> /root/fix_env.log && bash scripts/self_evolution_train.sh > /root/skillzero_train.log 2>&1 &' && echo "STARTED" """
stdin, stdout, stderr = ssh.exec_command(cmd2)
out = stdout.read().decode().strip()
print(f"  启动结果: {out}")

# 等待5秒
time.sleep(5)

# 检查进程
stdin, stdout, stderr = ssh.exec_command("ps aux | grep -E 'fix_env|self_evolution|main_ppo' | grep -v grep")
print(f"\n=== 运行中进程 ===")
print(stdout.read().decode().strip() or "无相关进程")

# 检查修复日志开头
stdin, stdout, stderr = ssh.exec_command("head -5 /root/fix_env.log 2>/dev/null")
print(f"\n=== 修复日志 ===")
print(stdout.read().decode().strip())

ssh.close()
